"""生成内置大样例版本 vbig 并写入 app/data/shards.json。

设计目标（页大小仍为 2）：省内存模式 K=2 时，内存上限只有 K+页大小=4 个服务，
但引擎为了等阈值降下来，必须扫过 80+ 个服务后才能定榜，用于演示
"读过的服务数远超内存上限时仍能正确出榜"。

分片 A（62 行）：
  t1=1000、t2=990 两个排头，随后 a01..a60 从 980 每隔 2 递减到 862。
分片 B（42 行）：
  b01..b40 从 500 每隔 1 递减到 461 的长尾巴，队尾才是 t1=60、t2=60。

全局前 2 名恒为 t1=1000+60=1060、t2=990+60=1050（任何 a*/b* 单分片服务
都超不过 1050），但阈值 last_read(A)+last_read(B) 要读到 B 的 t1/t2 页
之后才会跌破 1050，因此 TA 必须把两片的大部分页面读完。
"""

from __future__ import annotations

import json
from pathlib import Path

DATA_FILE = Path(__file__).resolve().parent.parent / "app" / "data" / "shards.json"


def build_vbig() -> dict:
    shard_a = [
        {"service": "t1", "bytes": 1000},
        {"service": "t2", "bytes": 990},
    ]
    shard_a.extend(
        {"service": f"a{i:02d}", "bytes": 980 - 2 * (i - 1)} for i in range(1, 61)
    )

    shard_b = [
        {"service": f"b{i:02d}", "bytes": 500 - (i - 1)} for i in range(1, 41)
    ]
    shard_b.extend(
        [
            {"service": "t1", "bytes": 60},
            {"service": "t2", "bytes": 60},
        ]
    )
    return {"A": shard_a, "B": shard_b}


def main() -> None:
    payload = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    vbig = build_vbig()
    for sid, rows in vbig.items():
        values = [row["bytes"] for row in rows]
        assert values == sorted(values, reverse=True), f"{sid} 未按字节降序"
        names = [row["service"] for row in rows]
        assert len(names) == len(set(names)), f"{sid} 服务名重复"
        payload["shards"][sid]["versions"]["vbig"] = rows
    DATA_FILE.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("vbig written:", {sid: len(rows) for sid, rows in vbig.items()})


if __name__ == "__main__":
    main()
