"""Top-K 查询引擎。

每座机房是一个分片（Shard），只暴露两个原语：

* scan_page(version, page) —— 按字节降序返回一页 [(service, bytes), ...]，
  页大小固定；页越界返回空列表。
* point_lookup(version, service) —— 按服务名点查，缺项返回 0。

引擎在两个分片上做带阈值的 Top-K 查询（缺失分片按 0 处理，同分按服务名升序），
一旦能提前定榜就停止读分页，并用点查补齐当前候选服务的缺失分片值。

两种内存模式：

* 普通模式（memory_saving=False）：保留所有见过的候选与去重/点查记录，
  分页扫描到阈值成立后再统一做点查补齐（finalizing）。
* 省内存模式（memory_saving=True，阈值算法 TA）：每见到一个新服务就立刻点查
  其它分片拿到精确总量，每页合并后只保留前 K 个候选；同一轮查询内存里同时
  保留的服务数（候选/去重/点查缓存合计）始终不超过 K + 一页行数。阈值判据、
  严格大于、同分排序、开查版本锁定与普通模式完全一致；出榜或报错后立即释放
  中间数据，执行轨迹只保留最近 LOG_LIMIT_SAVING 条。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# 省内存模式每轮保留的执行轨迹条数上限
LOG_LIMIT_SAVING = 50


class ShardReadError(RuntimeError):
    """分片读取失败（坏版本、注入故障、越界点查等）。"""


class Shard:
    """单个机房分片的只读封装，仅提供分页扫描与服务名点查。"""

    def __init__(
        self,
        shard_id: str,
        label: str,
        versions: Dict[str, object],
        page_size: int,
    ) -> None:
        self.shard_id = shard_id
        self.label = label
        self.page_size = page_size
        self._versions = versions
        # 每个版本一份（服务 -> 字节）索引，点查用；数据在加载时已按字节降序
        self._index: Dict[str, Dict[str, int]] = {}
        self._ordered: Dict[str, List[Tuple[str, int]]] = {}
        for version, payload in versions.items():
            if isinstance(payload, dict) and "error" in payload:
                continue  # 故障版本：任何读取都会抛错
            rows = [(row["service"], int(row["bytes"])) for row in payload]
            self._ordered[version] = rows
            self._index[version] = {service: value for service, value in rows}

    @property
    def versions(self) -> List[str]:
        return sorted(self._versions.keys())

    def _check_version(self, version: str) -> None:
        payload = self._versions.get(version)
        if payload is None:
            raise ShardReadError(
                f"分片 {self.shard_id} 不存在版本 {version!r}"
            )
        if isinstance(payload, dict) and "error" in payload:
            raise ShardReadError(str(payload["error"]))

    def scan_page(self, version: str, page: int) -> List[Tuple[str, int]]:
        """按字节降序取第 page 页（page 从 0 开始），越界返回空列表。"""
        self._check_version(version)
        if page < 0:
            raise ShardReadError(f"分片 {self.shard_id} 页号非法: {page}")
        start = page * self.page_size
        return self._ordered[version][start : start + self.page_size]

    def point_lookup(self, version: str, service: str) -> int:
        """按服务名点查；该分片无此服务时按缺失处理，返回 0。"""
        self._check_version(version)
        return self._index[version].get(service, 0)


@dataclass
class Candidate:
    """引擎内部候选服务：两个分片上的部分值与总量。"""

    service: str
    parts: Dict[str, Optional[int]]
    total: int = 0
    # 是否在任一分片上被真实分页读到过（省内存模式出榜过滤用）
    has_real: bool = False

    def add(self, shard_id: str, value: int) -> None:
        if self.parts.get(shard_id) is None:
            self.parts[shard_id] = value
            self.total += value


@dataclass
class TopKSession:
    """一轮 Top-K 查询的完整状态，可暂停/单步/继续。"""

    k: int
    shards: List[Shard]
    versions: Dict[str, str]  # shard_id -> 本轮开查时锁定的版本
    memory_saving: bool = False
    candidates: Dict[str, Candidate] = field(default_factory=dict)
    # 每个分片已经读到的最大字节值（下一页之前的阈值上界）
    last_read: Dict[str, int] = field(init=False)
    next_page: Dict[str, int] = field(init=False)
    exhausted: Dict[str, bool] = field(init=False)
    rows_read: Dict[str, int] = field(init=False)
    point_lookups: Dict[str, int] = field(init=False)
    seen_services: Dict[str, set] = field(init=False)
    looked_up: Dict[str, set] = field(init=False)
    # 点查确认"该分片无此服务"的集合（缺项按 0，但零流量不进榜）
    zero_lookups: Dict[str, set] = field(init=False)
    # 同一轮里内存中同时保留过的服务数峰值（候选+去重+点查缓存合计）
    resident_peak: int = field(init=False, default=0)
    turn: int = 0
    phase: str = "scanning"  # scanning -> finalizing -> done / error（省内存无 finalizing）
    status: str = "running"  # running / paused / done / error
    error: Optional[str] = None
    topk: List[Tuple[str, int, Dict[str, int]]] = field(default_factory=list)
    logs: List[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        ids = [s.shard_id for s in self.shards]
        self.last_read = {sid: float("inf") for sid in ids}  # type: ignore[dict-item]
        self.next_page = {sid: 0 for sid in ids}
        self.exhausted = {sid: False for sid in ids}
        self.rows_read = {sid: 0 for sid in ids}
        self.point_lookups = {sid: 0 for sid in ids}
        self.seen_services = {sid: set() for sid in ids}
        self.looked_up = {sid: set() for sid in ids}
        self.zero_lookups = {sid: set() for sid in ids}
        mode = "省内存（TA，常驻上限 %d 个服务）" % self._resident_limit() if self.memory_saving else "普通"
        self._log(
            "开查：K=%d，模式=%s，锁定版本 %s"
            % (
                self.k,
                mode,
                ", ".join(f"{sid}={v}" for sid, v in self.versions.items()),
            )
        )

    # ------------------------------------------------------------------ #
    # 内存记账
    # ------------------------------------------------------------------ #
    def _resident_limit(self) -> int:
        """同一轮内存里允许同时保留的服务数上限：K + 一页行数。"""
        page_size = self.shards[0].page_size if self.shards else 0
        return self.k + page_size

    def _resident_count(self) -> int:
        """当前内存中同时保留的服务数：候选、去重记录、点查缓存都计入。

        省内存模式不建 seen/looked_up/zero 集合，点查结果只存于候选自身，
        因此计数就是候选数；普通模式额外计入三个集合里的服务名。
        """
        total = len(self.candidates)
        if not self.memory_saving:
            for sid in self.seen_services:
                total += len(self.seen_services[sid])
                total += len(self.looked_up[sid])
                total += len(self.zero_lookups[sid])
        return total

    def _touch_peak(self) -> None:
        current = self._resident_count()
        if current > self.resident_peak:
            self.resident_peak = current

    def _log(self, message: str) -> None:
        self.logs.append(message)
        if self.memory_saving and len(self.logs) > LOG_LIMIT_SAVING:
            # 只留最近 LOG_LIMIT_SAVING 条
            del self.logs[: len(self.logs) - LOG_LIMIT_SAVING]

    def _release_intermediate(self, reason: str) -> None:
        """释放本轮中间数据（候选/去重记录/点查缓存），只留榜单与统计。"""
        self.candidates.clear()
        for sid in self.seen_services:
            self.seen_services[sid].clear()
            self.looked_up[sid].clear()
            self.zero_lookups[sid].clear()
        self._log(f"{reason}：已释放中间数据（候选/去重/点查缓存），常驻服务数归零")

    # ------------------------------------------------------------------ #
    # 对外快照
    # ------------------------------------------------------------------ #
    def snapshot(self) -> dict:
        with self._lock:
            ordered = sorted(
                self.candidates.values(),
                key=lambda c: (-c.total, c.service),
            )
            threshold = sum(
                0 if self.exhausted[sid] else self.last_read[sid]
                for sid in self.last_read
            )
            return {
                "k": self.k,
                "memory_saving": self.memory_saving,
                "phase": self.phase,
                "status": self.status,
                "error": self.error,
                "versions": dict(self.versions),
                "turn": self.turn,
                "threshold": None if threshold == float("inf") else threshold,
                "resident": self._resident_count(),
                "resident_peak": self.resident_peak,
                "resident_limit": self._resident_limit(),
                "stats": {
                    sid: {
                        "rows_read": self.rows_read[sid],
                        "point_lookups": self.point_lookups[sid],
                        "next_page": self.next_page[sid],
                        "exhausted": self.exhausted[sid],
                        "last_read": (
                            None
                            if self.last_read[sid] == float("inf")
                            else self.last_read[sid]
                        ),
                    }
                    for sid in self.last_read
                },
                "candidates": [
                    {
                        "service": c.service,
                        "total": c.total,
                        "parts": {
                            sid: 0 if c.parts.get(sid) is None else c.parts[sid]
                            for sid in self.last_read
                        },
                        "complete": all(
                            c.parts.get(sid) is not None for sid in self.last_read
                        ),
                    }
                    for c in ordered
                ],
                "topk": [
                    {"service": s, "total": t, "parts": parts}
                    for s, t, parts in self.topk
                ],
                "logs": list(self.logs),
            }

    # ------------------------------------------------------------------ #
    # 推进
    # ------------------------------------------------------------------ #
    def step(self) -> dict:
        """执行一个最小动作并返回该动作的日志条目；已结束则空转。"""
        with self._lock:
            if self.status in ("done", "error"):
                return {"turn": self.turn, "log": self.logs[-1] if self.logs else ""}
            try:
                if self.memory_saving:
                    entry = self._bounded_scan_step()
                elif self.phase == "scanning":
                    entry = self._scan_step()
                else:
                    entry = self._finalize_step()
            except ShardReadError as exc:
                self.status = "error"
                self.phase = "error"
                self.error = str(exc)
                self._log(f"读取失败，本轮报错终止：{exc}")
                if self.memory_saving:
                    # 中途读失败：报告该轮错误并立即释放中间数据
                    self._release_intermediate("本轮读取失败")
                entry = self.logs[-1]
            return {"turn": self.turn, "log": entry}

    # ------------------------------------------------------------------ #
    # 普通模式：先分页扫描，阈值成立后统一做点查补齐
    # ------------------------------------------------------------------ #
    def _scan_step(self) -> str:
        shard = self.shards[self.turn % len(self.shards)]
        sid = shard.shard_id
        version = self.versions[sid]
        page = self.next_page[sid]
        rows = shard.scan_page(version, page)
        self.turn += 1
        if not rows:
            self.exhausted[sid] = True
            self.last_read[sid] = 0
            self._log(
                f"[{sid}] 第 {page} 页为空，分片读完（累计实读 {self.rows_read[sid]} 行）"
            )
        else:
            for service, value in rows:
                self.seen_services[sid].add(service)
                cand = self.candidates.setdefault(
                    service, Candidate(service, {s.shard_id: None for s in self.shards})
                )
                cand.add(sid, value)
                cand.has_real = True
                self.rows_read[sid] += 1
                self.last_read[sid] = value
            services = ", ".join(f"{s}={v}" for s, v in rows)
            self._log(
                f"[{sid}] 读第 {page} 页（{len(rows)} 行）：{services}；"
                f"累计实读 {self.rows_read[sid]} 行"
            )
            self.next_page[sid] = page + 1

        # 提前定榜判定：第 K 名候选总量严格大于"任何未见服务可能达到的最大总量"。
        ordered = sorted(
            self.candidates.values(), key=lambda c: (-c.total, c.service)
        )
        threshold = sum(
            0 if self.exhausted[s] else self.last_read[s] for s in self.last_read
        )
        if len(ordered) >= self.k and ordered[self.k - 1].total > threshold:
            self.phase = "finalizing"
            self._log(
                f"阈值检查：第 {self.k} 名候选 {ordered[self.k - 1].service}"
                f"={ordered[self.k - 1].total} > 未见服务上界 {threshold}，"
                "成员已定，停止分页，转点查补齐"
            )
        elif all(self.exhausted.values()):
            self.phase = "finalizing"
            self._log("两个分片均已读完，转点查补齐候选缺失项")
        self._touch_peak()
        return self.logs[-1]

    def _finalize_step(self) -> str:
        # 找一个还缺另一个分片值、且尚未点查过的候选
        target: Optional[Tuple[str, str]] = None
        for cand in sorted(self.candidates.values(), key=lambda c: (-c.total, c.service)):
            for shard in self.shards:
                sid = shard.shard_id
                if cand.parts.get(sid) is None and cand.service not in self.looked_up[sid]:
                    target = (cand.service, sid)
                    break
            if target is not None:
                break

        if target is None:
            return self._finish()

        service, sid = target
        shard = next(s for s in self.shards if s.shard_id == sid)
        value = shard.point_lookup(self.versions[sid], service)
        self.point_lookups[sid] += 1
        self.looked_up[sid].add(service)
        self.candidates[service].add(sid, value)
        self.turn += 1
        if value:
            note = "命中"
        else:
            note = "缺项按 0"
            self.zero_lookups[sid].add(service)
        self._touch_peak()
        self._log(
            f"[{sid}] 点查 {service} -> {value}（{note}），"
            f"分片点查累计 {self.point_lookups[sid]} 次"
        )
        return self.logs[-1]

    def _finish(self) -> str:
        # 总量降序、同分服务名升序。
        # 若某候选在每个分片上都只是"点查缺项按 0"（没有任何真实读到的行），
        # 说明它没有任何出口流量，不进榜；真实数据里的 0 字节服务仍保留。
        def has_real_row(c: Candidate) -> bool:
            return any(
                c.service not in self.zero_lookups[sid]
                and c.parts.get(sid) is not None
                for sid in self.last_read
            )

        ranked = [c for c in self.candidates.values() if has_real_row(c)]
        ranked.sort(key=lambda c: (-c.total, c.service))
        top = ranked[: self.k]
        self.topk = [
            (
                c.service,
                c.total,
                {
                    sid: 0 if c.parts.get(sid) is None else c.parts[sid]
                    for sid in self.last_read
                },
            )
            for c in top
        ]
        self.phase = "done"
        self.status = "done"
        self.turn += 1
        totals = ", ".join(
            f"{sid} 实读 {self.rows_read[sid]} 行/点查 {self.point_lookups[sid]} 次"
            for sid in self.last_read
        )
        self._log(f"出榜：{totals}")
        return self.logs[-1]

    # ------------------------------------------------------------------ #
    # 省内存模式（TA）：新服务即点查补齐精确总量，每页后裁剪到前 K
    # ------------------------------------------------------------------ #
    def _bounded_scan_step(self) -> str:
        shard = self.shards[self.turn % len(self.shards)]
        sid = shard.shard_id
        version = self.versions[sid]
        page = self.next_page[sid]
        rows = shard.scan_page(version, page)
        self.turn += 1

        if not rows:
            self.exhausted[sid] = True
            self.last_read[sid] = 0
            self._log(
                f"[{sid}] 第 {page} 页为空，分片读完（累计实读 {self.rows_read[sid]} 行）"
            )
        else:
            page_lookups: List[str] = []
            dropped: List[str] = []
            for service, value in rows:
                cand = self.candidates.get(service)
                if cand is None:
                    # 新服务：先点查其它分片拿到精确总量，点查结果直接并入候选，
                    # 不另建缓存/去重集合（省内存模式下计数只来自候选本身）。
                    cand = Candidate(
                        service, {s.shard_id: None for s in self.shards}
                    )
                    cand.add(sid, value)
                    cand.has_real = True
                    for other in self.shards:
                        oid = other.shard_id
                        if oid == sid:
                            continue
                        other_value = other.point_lookup(self.versions[oid], service)
                        self.point_lookups[oid] += 1
                        cand.add(oid, other_value)
                        page_lookups.append(
                            f"点查 {oid}:{service}->{other_value}"
                            + ("" if other_value else "（缺项按0）")
                        )
                    self.candidates[service] = cand
                else:
                    # 旧服务在分页里再次出现：合并真实读数，总量只增不减
                    cand.add(sid, value)
                    cand.has_real = True
                self.rows_read[sid] += 1
                self.last_read[sid] = value
            self.next_page[sid] = page + 1

            services = ", ".join(f"{s}={v}" for s, v in rows)
            lookup_note = ("；" + "，".join(page_lookups)) if page_lookups else ""
            self._log(
                f"[{sid}] 读第 {page} 页（{len(rows)} 行）：{services}；"
                f"累计实读 {self.rows_read[sid]} 行{lookup_note}"
            )

            # TA 裁剪（每页合并完做一次，所有候选的总量此刻都精确）：
            # 按 (-总量, 服务名) 排序，只保留前 K 个；第 K 名之后的精确候选
            # 分数已固定（分页只会再以旧服务身份重复出现），而任何尚未见过
            # 的服务要入榜也必须先超过当前第 K 名，故被裁者不可能进前 K。
            # 注意：不能用"全局阈值"裁剪——阈值是定榜判据，会误杀总量高于
            # 阈值但暂居 K 名之外的候选（如 v1 的 s3=30）。
            if len(self.candidates) > self.k:
                ordered = sorted(
                    self.candidates.values(), key=lambda c: (-c.total, c.service)
                )
                for victim in ordered[self.k :]:
                    self.candidates.pop(victim.service)
                    dropped.append(f"{victim.service}={victim.total}")
            # 每页裁剪之后再记峰值：合并一页最多新增"一页行数"个候选，
            # 故记账口径下常驻服务数始终 ≤ K + 一页行数。
            self._touch_peak()
            if dropped:
                self._log(
                    f"省内存裁剪：保留前 {self.k} 名，释放 {len(dropped)} 个"
                    f"（{ '、'.join(dropped) }）；当前常驻 {self._resident_count()}"
                    f" 个服务（上限 {self._resident_limit()}）"
                )

        # 定榜阈值判据与普通模式完全一致：第 K 名精确总量严格大于
        # "任何未见服务可能达到的最大总量"（各未读光分片 last_read 之和）。
        threshold = sum(
            0 if self.exhausted[s] else self.last_read[s] for s in self.last_read
        )
        ordered = sorted(
            self.candidates.values(), key=lambda c: (-c.total, c.service)
        )
        self._touch_peak()
        if ordered and (
            all(self.exhausted.values())
            or (len(ordered) >= self.k and ordered[self.k - 1].total > threshold)
        ):
            kth = ordered[min(self.k, len(ordered)) - 1]
            self._log(
                f"阈值检查：第 {min(self.k, len(ordered))} 名候选 {kth.service}"
                f"={kth.total} > 未见服务上界 {threshold}，"
                "名次与字节数已确认，停止读取"
            )
            return self._bounded_finish()
        self._log(
            f"当前常驻 {self._resident_count()} 个服务"
            f"（本轮峰值 {self.resident_peak}，上限 {self._resident_limit()}）"
        )
        return self.logs[-1]

    def _bounded_finish(self) -> str:
        # 省内存模式下所有候选都由真实分页行创建（has_real=True），
        # 且各分片值在入候选时已点查补齐，直接排序取前 K。
        ranked = sorted(
            self.candidates.values(), key=lambda c: (-c.total, c.service)
        )
        top = ranked[: self.k]
        self.topk = [
            (
                c.service,
                c.total,
                {
                    sid: 0 if c.parts.get(sid) is None else c.parts[sid]
                    for sid in self.last_read
                },
            )
            for c in top
        ]
        self.phase = "done"
        self.status = "done"
        self.turn += 1
        totals = ", ".join(
            f"{sid} 实读 {self.rows_read[sid]} 行/点查 {self.point_lookups[sid]} 次"
            for sid in self.last_read
        )
        peak_note = (
            f"常驻服务数峰值 {self.resident_peak}（上限 {self._resident_limit()}）"
        )
        self._log(f"出榜：{totals}；{peak_note}")
        # 查询结束即释放中间数据，只留榜单与各片统计
        self._release_intermediate("查询结束")
        return self.logs[-1]
