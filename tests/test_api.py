"""Web API 层测试：在随机端口起真实 HTTP 服务，用 urllib 打接口。"""

import json
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

from app.server import AppState, Handler


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.state = AppState()
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", _free_port()), Handler)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.state.shutdown()
        cls.httpd.shutdown()

    def setUp(self) -> None:
        # 每个用例前把版本选择复位为 v1，避免大样例 vbig 污染后续用例的等待时长
        meta = self.get("/api/meta")
        for shard in meta["shards"]:
            self.call(
                "/api/version",
                {"shard_id": shard["id"], "version": "v1"},
            )

    def call(self, path, body=None, expect=200):
        data = json.dumps(body if body is not None else {}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        req = urllib.request.Request(self.base + path, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, expect)
                return payload
        except urllib.error.HTTPError as exc:
            payload = json.loads(exc.read().decode("utf-8"))
            self.assertEqual(exc.code, expect)
            return payload

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode("utf-8"))

    def wait_status(self, wanted, timeout=10.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            sess = self.get("/api/state")["session"]
            if sess and sess["status"] == wanted:
                return sess
            time.sleep(0.1)
        self.fail(f"等待状态 {wanted} 超时")

    def test_meta_and_full_run_with_sample(self):
        meta = self.get("/api/meta")
        self.assertEqual(meta["page_size"], 2)
        self.assertEqual([s["id"] for s in meta["shards"]], ["A", "B"])

        snap = self.call("/api/start", {"k": 3})
        self.assertEqual(snap["session"]["status"], "running")
        sess = self.wait_status("done")
        self.assertEqual(
            [r["service"] for r in sess["topk"]], ["s2", "s1", "s3"]
        )
        self.assertEqual(sess["stats"]["A"]["rows_read"], 4)
        self.assertEqual(sess["stats"]["B"]["rows_read"], 2)
        self.assertEqual(sess["stats"]["B"]["point_lookups"], 2)

    def test_invalid_k_and_bad_json(self):
        bad = self.call("/api/start", {"k": 0}, expect=400)
        self.assertIn("正整数", bad["error"])
        bad = self.call("/api/start", {"k": "3"}, expect=400)
        self.assertIn("正整数", bad["error"])
        req = urllib.request.Request(
            self.base + "/api/start",
            data=b"{not-json",
            headers={"Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(req, timeout=5)
            self.fail("应返回 400")
        except urllib.error.HTTPError as exc:
            self.assertEqual(exc.code, 400)

    def test_pause_step_resume_and_version_switch(self):
        self.call("/api/start", {"k": 3})
        self.call("/api/pause")
        s0 = self.get("/api/state")["session"]
        self.assertEqual(s0["status"], "paused")
        locked = dict(s0["versions"])

        # 暂停中单步：轮次恰好 +1
        self.call("/api/step")
        s1 = self.get("/api/state")["session"]
        self.assertEqual(s1["turn"], s0["turn"] + 1)
        self.assertEqual(s1["versions"], locked)  # 本轮版本不变

        # 暂停时换版：只改下一轮选择，本轮快照不动
        r = self.call("/api/version", {"shard_id": "A", "version": "v2"})
        self.assertEqual(r["selected_versions"]["A"], "v2")
        self.assertEqual(r["session"]["versions"], locked)
        self.call("/api/version", {"shard_id": "B", "version": "v2"})

        self.call("/api/resume")
        self.wait_status("done")

        # 下一轮读取新版，榜单变化（s4 超过 s3）
        snap = self.call("/api/start", {"k": 3})
        self.assertEqual(
            snap["session"]["versions"], {"A": "v2", "B": "v2"}
        )
        sess = self.wait_status("done")
        # v2：s1=90+20=110，s2=70+40=110 同分，按服务名升序 s1 在 s2 前
        self.assertEqual(
            [r["service"] for r in sess["topk"]], ["s1", "s2", "s4"]
        )

    def test_failure_version_round_errors(self):
        self.call("/api/version", {"shard_id": "A", "version": "vfail"})
        self.call("/api/version", {"shard_id": "B", "version": "vfail"})
        self.call("/api/start", {"k": 2})
        sess = self.wait_status("error")
        self.assertIn("读取失败", sess["error"])
        # 恢复正常版本，新一轮可成功
        self.call("/api/version", {"shard_id": "A", "version": "v1"})
        self.call("/api/version", {"shard_id": "B", "version": "v1"})
        self.call("/api/start", {"k": 1})
        self.wait_status("done")

    def test_memory_saving_big_sample(self):
        """省内存模式大样例：读过的服务数远超 K+页大小，仍正确出榜并暴露内存指标。"""
        meta_page_size = self.get("/api/meta")["page_size"]
        self.call("/api/version", {"shard_id": "A", "version": "vbig"})
        self.call("/api/version", {"shard_id": "B", "version": "vbig"})
        snap = self.call("/api/start", {"k": 2, "memory_saving": True})
        sess0 = snap["session"]
        self.assertTrue(sess0["memory_saving"])
        self.assertEqual(sess0["resident_limit"], 2 + meta_page_size)
        # 运行过程中常驻数不超过上限（大样例动作多，给足后台推进时间）
        deadline = time.time() + 90
        last = sess0
        while time.time() < deadline:
            last = self.get("/api/state")["session"]
            self.assertLessEqual(last["resident"], last["resident_limit"])
            if last["status"] in ("done", "error"):
                break
            time.sleep(0.1)
        self.assertEqual(last["status"], "done")
        self.assertEqual(
            [r["service"] for r in last["topk"]], ["t1", "t2"]
        )
        # 页面指标：常驻峰值、各片实读行数、点查次数
        self.assertLessEqual(last["resident_peak"], last["resident_limit"])
        self.assertEqual(last["stats"]["A"]["rows_read"], 42)
        self.assertEqual(last["stats"]["B"]["rows_read"], 42)
        self.assertEqual(last["stats"]["A"]["point_lookups"], 40)
        self.assertEqual(last["stats"]["B"]["point_lookups"], 42)
        # 出榜后中间数据已释放
        self.assertEqual(last["resident"], 0)
        self.assertEqual(last["candidates"], [])
        self.assertEqual(len(last["logs"]), 50)
        # 恢复版本，避免影响其它用例
        self.call("/api/version", {"shard_id": "A", "version": "v1"})
        self.call("/api/version", {"shard_id": "B", "version": "v1"})

    def test_memory_saving_matches_normal_and_bad_flag(self):
        """省内存开关默认关；非法布尔值 400；省内存与普通模式榜单一致。"""
        snap = self.call("/api/start", {"k": 3})
        self.assertFalse(snap["session"]["memory_saving"])
        normal = self.wait_status("done")
        normal_top = [r["service"] for r in normal["topk"]]

        bad = self.call(
            "/api/start", {"k": 3, "memory_saving": "yes"}, expect=400
        )
        self.assertIn("memory_saving", bad["error"])

        self.call("/api/start", {"k": 3, "memory_saving": True})
        bounded = self.wait_status("done")
        self.assertTrue(bounded["memory_saving"])
        self.assertEqual(
            [r["service"] for r in bounded["topk"]], normal_top
        )
        self.assertLessEqual(
            bounded["resident_peak"], bounded["resident_limit"]
        )

    def test_memory_saving_failure_round(self):
        """省内存模式下读失败：error 轮释放中间数据，换轮恢复。"""
        self.call("/api/version", {"shard_id": "A", "version": "vfail"})
        self.call("/api/start", {"k": 2, "memory_saving": True})
        sess = self.wait_status("error")
        self.assertIn("读取失败", sess["error"])
        self.assertEqual(sess["resident"], 0)
        self.assertEqual(sess["candidates"], [])
        self.call("/api/version", {"shard_id": "A", "version": "v1"})
        self.call("/api/start", {"k": 2, "memory_saving": True})
        self.wait_status("done")

    def test_static_index(self):
        with urllib.request.urlopen(self.base + "/", timeout=5) as resp:
            body = resp.read().decode("utf-8")
        self.assertIn("分片 Top-K", body)


if __name__ == "__main__":
    unittest.main()
