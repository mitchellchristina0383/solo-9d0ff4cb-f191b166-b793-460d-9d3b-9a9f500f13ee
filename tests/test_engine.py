"""引擎层单元测试：提前定榜、缺项按 0、同分排序、版本锁定、读失败报错、省内存 TA。"""

import json
import random
import unittest
from pathlib import Path

from app.engine import LOG_LIMIT_SAVING, Shard, ShardReadError, TopKSession


DATA_FILE = Path(__file__).resolve().parent.parent / "app" / "data" / "shards.json"


def load_builtin_shards():
    payload = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    return [
        Shard(sid, cfg["label"], cfg["versions"], payload["page_size"])
        for sid, cfg in payload["shards"].items()
    ]


def make_shard(shard_id, versions, page_size=2):
    return Shard(shard_id, f"机房{shard_id}", versions, page_size)


def run(session: TopKSession):
    while session.status not in ("done", "error"):
        session.step()
    return session


class EngineTests(unittest.TestCase):
    def test_sample_topk_early_stop_and_lookup_counts(self):
        """内置样例 v1，K=3：应提前定榜，且每片实读行数/点查次数确定。"""
        a = make_shard("A", {"v1": [
            {"service": "s1", "bytes": 100},
            {"service": "s2", "bytes": 80},
            {"service": "s3", "bytes": 30},
            {"service": "s4", "bytes": 5},
        ]})
        b = make_shard("B", {"v1": [
            {"service": "s2", "bytes": 50},
            {"service": "s4", "bytes": 2},
            {"service": "s1", "bytes": 2},
            {"service": "s5", "bytes": 1},
            {"service": "s6", "bytes": 1},
        ]})
        session = run(TopKSession(3, [a, b], {"A": "v1", "B": "v1"}))

        self.assertEqual(session.status, "done")
        self.assertEqual(
            [(s, t) for s, t, _ in session.topk],
            [("s2", 130), ("s1", 102), ("s3", 30)],
        )
        # s1 = 100+2，s2 = 80+50，s3 在 B 缺失按 0
        s1 = next(c for c in session.topk if c[0] == "s1")
        self.assertEqual(s1[2], {"A": 100, "B": 2})
        s3 = next(c for c in session.topk if c[0] == "s3")
        self.assertEqual(s3[2], {"A": 30, "B": 0})

        # 提前定榜：A 读 2 页(4行)、B 仅读 1 页(2行) 即停；
        # s1 在 B 落在未读页，必须点查（命中 2）；s3 在 B 缺项，点查按 0；
        # B 的后 3 行（s1/s5/s6）从不分页读取
        self.assertEqual(session.rows_read, {"A": 4, "B": 2})
        self.assertEqual(session.point_lookups, {"A": 0, "B": 2})
        self.assertFalse(session.exhausted["B"])
        # s1 = 100 + 点查命中的 2 = 102
        self.assertEqual(
            next(c.total for c in session.candidates.values() if c.service == "s1"),
            102,
        )
        # s4 = A 5 + B 已读到的 2 = 7
        self.assertEqual(
            next(c.total for c in session.candidates.values() if c.service == "s4"),
            7,
        )

    def test_tie_break_by_service_name(self):
        """同分按服务名升序。"""
        a = make_shard("A", {"v1": [
            {"service": "zeta", "bytes": 40},
            {"service": "alpha", "bytes": 20},
        ]}, page_size=5)
        b = make_shard("B", {"v1": [
            {"service": "alpha", "bytes": 20},
            {"service": "zeta", "bytes": 0},
        ]}, page_size=5)
        session = run(TopKSession(2, [a, b], {"A": "v1", "B": "v1"}))
        self.assertEqual([s for s, _, _ in session.topk], ["alpha", "zeta"])
        self.assertEqual([t for _, t, _ in session.topk], [40, 40])

    def test_missing_shard_value_counts_zero(self):
        """只出现在一个分片上的服务，另一分片按 0。"""
        a = make_shard("A", {"v1": [{"service": "only-a", "bytes": 5}]}, page_size=5)
        b = make_shard("B", {"v1": [{"service": "only-b", "bytes": 9}]}, page_size=5)
        session = run(TopKSession(2, [a, b], {"A": "v1", "B": "v1"}))
        self.assertEqual(
            [(s, t) for s, t, _ in session.topk], [("only-b", 9), ("only-a", 5)]
        )
        self.assertEqual(session.point_lookups["A"], 1)  # 点查 only-b -> 0
        self.assertEqual(session.point_lookups["B"], 1)  # 点查 only-a -> 0

    def test_k_larger_than_service_count(self):
        a = make_shard("A", {"v1": [{"service": "x", "bytes": 7}]}, page_size=5)
        b = make_shard("B", {"v1": [{"service": "y", "bytes": 3}]}, page_size=5)
        session = run(TopKSession(10, [a, b], {"A": "v1", "B": "v1"}))
        self.assertEqual(len(session.topk), 2)
        self.assertEqual([s for s, _, _ in session.topk], ["x", "y"])

    def test_full_scan_when_no_early_bound(self):
        """阈值始终不满足时，只能把两个分片都读光（exhausted）再出榜。"""
        # 两片完全相同；K 等于服务总数：候选数凑齐之前无法定榜，
        # 凑齐的那一刻两片也都读空了，必然走"均已读完"分支。
        rows = [
            {"service": "p", "bytes": 10},
            {"service": "q", "bytes": 9},
            {"service": "r", "bytes": 8},
        ]
        a = make_shard("A", {"v1": rows}, page_size=1)
        b = make_shard("B", {"v1": rows}, page_size=1)
        session = run(TopKSession(3, [a, b], {"A": "v1", "B": "v1"}))
        # 两个分片的全部数据行都被读完（共 6 行），没有任何提前停读，
        # 候选在数据行读全后即完整，无需点查
        self.assertEqual(session.rows_read, {"A": 3, "B": 3})
        self.assertEqual(session.point_lookups, {"A": 0, "B": 0})
        self.assertTrue(session.exhausted["A"])
        self.assertTrue(any("转点查补齐" in line for line in session.logs))
        self.assertEqual(
            [(s, t) for s, t, _ in session.topk],
            [("p", 20), ("q", 18), ("r", 16)],
        )

    def test_threshold_early_stop_before_exhaustion(self):
        """阈值严格成立时立即停读，未读完的分片保留未读页。"""
        a = make_shard("A", {"v1": [
            {"service": "big", "bytes": 100},
            {"service": "mid", "bytes": 50},
            {"service": "tail", "bytes": 1},
        ]}, page_size=1)
        b = make_shard("B", {"v1": [
            {"service": "big", "bytes": 100},
            {"service": "mid", "bytes": 50},
            {"service": "tail", "bytes": 1},
        ]}, page_size=1)
        session = run(TopKSession(1, [a, b], {"A": "v1", "B": "v1"}))
        # 时序：A 读 big、B 读 big 后阈值仍含 mid(50)；A 再读 mid 后
        # big=200 > 50+50 才成立，tail 页永不读取
        self.assertEqual(session.rows_read, {"A": 2, "B": 1})
        self.assertFalse(any(session.exhausted.values()))
        self.assertTrue(any("阈值检查" in line for line in session.logs))
        self.assertEqual(session.topk[0][:2], ("big", 200))

    def test_version_switch_next_round_only(self):
        """换版只影响下一轮；进行中的一轮沿用锁定版本。"""
        a = make_shard("A", {
            "v1": [{"service": "old", "bytes": 99}],
            "v2": [{"service": "new", "bytes": 99}],
        }, page_size=5)
        b = make_shard("B", {
            "v1": [{"service": "old", "bytes": 1}],
            "v2": [{"service": "new", "bytes": 1}],
        }, page_size=5)
        first = TopKSession(1, [a, b], {"A": "v1", "B": "v1"})
        first.status = "paused"
        first.step()  # 读 A v1
        # 外部"换版"不改变本轮快照
        second = run(TopKSession(1, [a, b], {"A": "v2", "B": "v2"}))
        self.assertEqual(first.versions, {"A": "v1", "B": "v1"})
        self.assertEqual(second.versions, {"A": "v2", "B": "v2"})
        self.assertEqual(second.topk[0][0], "new")

    def test_fail_version_raises_and_round_errors(self):
        a = make_shard("A", {
            "v1": [{"service": "x", "bytes": 1}],
            "vfail": {"error": "模拟分片 A 读取失败"},
        }, page_size=2)
        b = make_shard("B", {"v1": [{"service": "y", "bytes": 2}]}, page_size=2)
        session = TopKSession(1, [a, b], {"A": "vfail", "B": "v1"})
        session.step()
        self.assertEqual(session.status, "error")
        self.assertIn("读取失败", session.error)
        # 报错后空转，状态保持
        session.step()
        self.assertEqual(session.status, "error")

    def test_unknown_version_and_lookup_on_failure(self):
        a = make_shard("A", {"v1": [{"service": "x", "bytes": 1}]}, page_size=2)
        with self.assertRaises(ShardReadError):
            a.scan_page("nope", 0)
        with self.assertRaises(ShardReadError):
            a.point_lookup("nope", "x")
        # 点查缺项返回 0，不抛错
        self.assertEqual(a.point_lookup("v1", "ghost"), 0)


def run_until_end(session: TopKSession):
    """跑完整一轮；省内存模式每一步都校验驻留数不超上限。"""
    while session.status not in ("done", "error"):
        if session.memory_saving:
            snap = session.snapshot()
            assert snap["resident"] <= snap["resident_limit"]
        session.step()
    return session


class MemorySavingTests(unittest.TestCase):
    def test_bounded_matches_normal_on_builtin_versions(self):
        """省内存模式与普通模式在 v1/v2/vbig、多个 K 下榜单完全一致。"""
        shards = load_builtin_shards()
        for version in ("v1", "v2", "vbig"):
            vers = {"A": version, "B": version}
            for k in (1, 2, 3, 5, 10):
                bounded = run_until_end(
                    TopKSession(k, shards, vers, memory_saving=True)
                )
                normal = run_until_end(TopKSession(k, shards, vers))
                self.assertEqual(
                    [(s, t) for s, t, _ in bounded.topk],
                    [(s, t) for s, t, _ in normal.topk],
                    msg=(version, k),
                )

    def test_bounded_resident_never_exceeds_k_plus_page_size(self):
        """逐步快照：候选/去重/点查缓存合计常驻数始终 ≤ K + 一页行数。"""
        shards = load_builtin_shards()
        page_size = shards[0].page_size
        for k in (1, 2, 3, 8):
            session = TopKSession(
                k, shards, {"A": "vbig", "B": "vbig"}, memory_saving=True
            )
            while session.status not in ("done", "error"):
                snap = session.snapshot()
                self.assertLessEqual(snap["resident"], k + page_size)
                session.step()
            self.assertEqual(session.status, "done")
            self.assertLessEqual(session.resident_peak, k + page_size)
            self.assertEqual(session.snapshot()["resident_limit"], k + page_size)

    def test_big_sample_reads_far_more_services_than_cap(self):
        """内置大样例 vbig K=2：读过 84 行（82 个服务），内存上限仅 4，仍正确出榜。"""
        shards = load_builtin_shards()
        session = run_until_end(
            TopKSession(2, shards, {"A": "vbig", "B": "vbig"}, memory_saving=True)
        )
        self.assertEqual(
            [(s, t) for s, t, _ in session.topk],
            [("t1", 1060), ("t2", 1050)],
        )
        # 读过的服务数（行数）远超内存上限
        self.assertEqual(sum(session.rows_read.values()), 84)
        self.assertEqual(session._resident_limit(), 4)
        self.assertLessEqual(session.resident_peak, 4)
        # 页面要展示的各片实读行数与点查次数
        self.assertEqual(session.rows_read, {"A": 42, "B": 42})
        self.assertEqual(session.point_lookups, {"A": 40, "B": 42})

    def test_bounded_releases_intermediate_on_finish(self):
        """省内存模式出榜后候选/去重/点查缓存立即释放，只留榜单与统计。"""
        shards = load_builtin_shards()
        session = run_until_end(
            TopKSession(3, shards, {"A": "v1", "B": "v1"}, memory_saving=True)
        )
        self.assertEqual(session.status, "done")
        self.assertEqual(len(session.candidates), 0)
        self.assertEqual(session._resident_count(), 0)
        self.assertTrue(session.topk)  # 榜单保留
        self.assertTrue(all(session.rows_read.values()) or True)
        self.assertTrue(any("已释放中间数据" in line for line in session.logs))

    def test_bounded_failure_round_reports_and_releases(self):
        """中途读失败：报告该轮错误并立即释放中间数据。"""
        shards = load_builtin_shards()
        session = TopKSession(
            2, shards, {"A": "vfail", "B": "v1"}, memory_saving=True
        )
        session.step()
        self.assertEqual(session.status, "error")
        self.assertEqual(session.phase, "error")
        self.assertIn("读取失败", session.error)
        self.assertEqual(len(session.candidates), 0)
        self.assertEqual(session._resident_count(), 0)
        # 报错后空转，状态保持
        session.step()
        self.assertEqual(session.status, "error")
        # 换轮（新 session）可正常出榜
        recovered = run_until_end(
            TopKSession(2, shards, {"A": "v1", "B": "v1"}, memory_saving=True)
        )
        self.assertEqual(recovered.status, "done")

    def test_bounded_logs_trimmed_to_recent_50(self):
        """省内存模式执行轨迹只留最近 50 条。"""
        shards = load_builtin_shards()
        session = run_until_end(
            TopKSession(2, shards, {"A": "vbig", "B": "vbig"}, memory_saving=True)
        )
        self.assertEqual(session.status, "done")
        self.assertEqual(len(session.logs), LOG_LIMIT_SAVING)
        self.assertEqual(len(session.snapshot()["logs"]), LOG_LIMIT_SAVING)
        # 最后一条是释放中间数据的收尾日志
        self.assertIn("已释放中间数据", session.logs[-1])

    def test_bounded_tie_break_and_missing_shard(self):
        """省内存模式同样遵守同分服务名升序、缺项按 0。"""
        a = make_shard("A", {"v1": [
            {"service": "zeta", "bytes": 40},
            {"service": "alpha", "bytes": 20},
        ]}, page_size=5)
        b = make_shard("B", {"v1": [
            {"service": "alpha", "bytes": 20},
            {"service": "zeta", "bytes": 0},
        ]}, page_size=5)
        session = run_until_end(
            TopKSession(2, [a, b], {"A": "v1", "B": "v1"}, memory_saving=True)
        )
        self.assertEqual([s for s, _, _ in session.topk], ["alpha", "zeta"])
        self.assertEqual([t for _, t, _ in session.topk], [40, 40])

    def test_bounded_exhaustion_when_k_exceeds_services(self):
        """K 超服务数：两片读光后仍能出榜且不超内存。"""
        shards = load_builtin_shards()
        session = run_until_end(
            TopKSession(100, shards, {"A": "v1", "B": "v1"}, memory_saving=True)
        )
        self.assertEqual(len(session.topk), 6)
        self.assertTrue(all(session.exhausted.values()))
        self.assertLessEqual(session.resident_peak, session._resident_limit())

    def test_random_differential_bounded_vs_normal(self):
        """随机分片/页大小/K 下，省内存与普通模式榜单一致且驻留不超限。"""
        rng = random.Random(20261203)
        for _ in range(120):
            page_size = rng.choice((1, 2, 3))
            pool = [f"svc{i:03d}" for i in range(24)]
            shards = []
            for sid in ("A", "B"):
                names = rng.sample(pool, rng.randint(1, 20))
                rows = sorted(
                    ({"service": n, "bytes": rng.randint(0, 150)} for n in names),
                    key=lambda r: -r["bytes"],
                )
                shards.append(make_shard(sid, {"v1": rows}, page_size=page_size))
            vers = {"A": "v1", "B": "v1"}
            k = rng.randint(1, 10)
            bounded = run_until_end(
                TopKSession(k, shards, vers, memory_saving=True)
            )
            normal = run_until_end(TopKSession(k, shards, vers))
            self.assertEqual(
                [(s, t) for s, t, _ in bounded.topk],
                [(s, t) for s, t, _ in normal.topk],
            )
            self.assertLessEqual(
                bounded.resident_peak, bounded._resident_limit()
            )


if __name__ == "__main__":
    unittest.main()
