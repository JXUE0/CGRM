"""End-to-end integration test for the Rust CGRM Backpack Proxy (`cgrm proxy`)."""
from __future__ import annotations

import json
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

CGRM_EXE = Path(__file__).resolve().parent.parent / "cgrm-rs" / "target" / "release" / "cgrm.exe"


@pytest.mark.skipif(not CGRM_EXE.exists(), reason="Release binary cgrm.exe not built")
def test_cgrm_proxy_passive_and_active_backpack_e2e() -> None:
    seen_requests: list[dict] = []

    class MockLLM(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            seen_requests.append(body)
            last = body["messages"][-1]["content"]
            if "<res>" in last:
                reply = "Verified period T = 2.41614 +/- 0.00333 s (exact SI)."
            elif "Pendulum" in last:
                cmds = json.dumps([
                    {"op": "assert", "s": "L", "r": "v", "o": 145, "err": 0.4, "unit": "cm"},
                    {"op": "eval", "code": "2*pi*sqrt(L/g_0)"},
                ])
                reply = f"<cgrm>{cmds}</cgrm>"
            else:
                reply = "Hi! I am doing great."
            out = json.dumps({
                "id": "mock-1",
                "model": "mock",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = HTTPServer(("127.0.0.1", 0), MockLLM)
    upstream_port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    proxy_port = 18765
    proc = subprocess.Popen(
        [
            str(CGRM_EXE),
            "proxy",
            "--upstream",
            f"http://127.0.0.1:{upstream_port}/v1",
            "--port",
            str(proxy_port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        # Wait for proxy health endpoint
        for _ in range(30):
            try:
                h = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{proxy_port}/health", timeout=1).read())
                if h.get("ok"):
                    break
            except Exception:
                time.sleep(0.1)
        else:
            raise AssertionError("CGRM backpack proxy did not become healthy in time")

        # 0. Embedded Workbench UI served at GET /
        ui_html = urllib.request.urlopen(f"http://127.0.0.1:{proxy_port}/", timeout=2).read().decode("utf-8")
        assert "CGRM Scientific Workbench" in ui_html

        # 1. Passive fast-path: normal chat bypasses backpack with 0 extra system tokens
        req1 = urllib.request.Request(
            f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
            data=json.dumps({
                "model": "mock",
                "messages": [{"role": "user", "content": "Hello, how are you?"}],
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        r1 = json.loads(urllib.request.urlopen(req1, timeout=5).read())
        assert "x_cgrm_backpack" not in r1
        assert len(seen_requests[0]["messages"]) == 1
        assert r1["choices"][0]["message"]["content"] == "Hi! I am doing great."

        # 2. Active scientific backpack: intercepts <cgrm>, computes SI + dual error in Rust, injects <res>
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
            data=json.dumps({
                "model": "mock",
                "messages": [{"role": "user", "content": "Pendulum L = 145 +/- 0.4 cm, find period T"}],
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        r2 = json.loads(urllib.request.urlopen(req2, timeout=5).read())
        meta = r2["x_cgrm_backpack"]
        assert meta["active"] is True
        assert meta["rounds"] == 2
        assert meta["cgrm_calls"] == 2
        assert meta["cgrm_ms"] >= 0.0

        res_msg = seen_requests[2]["messages"][-1]["content"]
        assert '"unit":"s"' in res_msg
        assert "2.4160367" in res_msg
        assert r2["choices"][0]["message"]["content"].startswith("Verified period T =")
    finally:
        proc.terminate()
        proc.wait(timeout=3)
        srv.shutdown()
