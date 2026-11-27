# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""server.py --engine board without a board: BoardEngine.open replaced by a stand-in (the emulated engine with a
pool size, a longest context and a close()), everything else as the launcher runs it: the engine built, driven and
closed in the MAIN thread, HTTP in its own thread, SIGTERM ending the process cleanly. CPU only, no ttnn.

    cd <tree> && PYTHONPATH=$PWD python -m pytest -q --noconftest -p no:cacheprovider -c /dev/null \
        models/experimental/hy4_preview/fused/serve/tests/test_engine_server.py
"""

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

MODEL_DIR = os.environ.get("HY4_HF_MODEL", "/mnt/data/zni/models/Hy4-preview")

DRIVER = """
import sys, threading
from models.experimental.hy4_preview.fused.serve import board_engine, server
from models.experimental.hy4_preview.fused.serve.config import ServeConfig
from models.experimental.hy4_preview.fused.serve.engine import EmulatedEngine

class StandIn(EmulatedEngine):
    pool_frames, bench_frames, max_context = 6, 4, 32768
    def close(self):
        assert threading.current_thread() is threading.main_thread()
        print("STANDIN closed in the main thread", flush=True)

def open_(**kw):
    assert threading.current_thread() is threading.main_thread()
    print("STANDIN open", kw, flush=True)
    return StandIn(ServeConfig.load(time_scale=0.0), filler_ids=list(range(1000, 1100)))

board_engine.BoardEngine.open = staticmethod(open_)
server.main(sys.argv[1:])
print("STANDIN main returned", flush=True)
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.skipif(not os.path.isdir(MODEL_DIR), reason="the tokenizer's directory is not here")
def test_board_path_with_a_stand_in(tmp_path):
    port = free_port()
    proc = subprocess.Popen(
        [sys.executable, "-c", DRIVER, "--port", str(port), "--engine", "board", "--engine-arg", "layers=6",
         "--set", "time_scale=0.0", "--out", str(tmp_path), "--model-dir", MODEL_DIR],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )  # fmt: skip
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(200):
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except OSError:
                assert proc.poll() is None, proc.stdout.read()
                time.sleep(0.1)
        else:
            raise AssertionError("the server did not come up")
        with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as r:
            assert json.load(r)["data"][0]["max_model_len"] == 32768  # the engine's, not the configuration's
        body = json.dumps({"messages": [{"role": "user", "content": "hello " * 50}], "max_tokens": 7}).encode()
        req = urllib.request.Request(f"{base}/v1/chat/completions", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            answer = json.load(r)
        assert answer["usage"]["completion_tokens"] == 7
        # a prompt + max_tokens beyond the context: served with what is left of it
        body = json.dumps({"messages": [{"role": "user", "content": "hello " * 50}], "max_tokens": 10**6}).encode()
        req = urllib.request.Request(f"{base}/v1/chat/completions", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            answer = json.load(r)
        assert answer["usage"]["total_tokens"] == 32768, answer["usage"]
        with urllib.request.urlopen(f"{base}/stats", timeout=5) as r:
            stats = json.load(r)
        assert stats["kv_capacity_tokens"] == 6 * 8192 and stats["done"] == 2
        # POST /admin/model?prefill_grid=: asked, in force once the store is cleared; a bad grid is refused
        assert stats["prefill_grid"] == 4096
        with urllib.request.urlopen(urllib.request.Request(f"{base}/admin/model?prefill_grid=512", b""), timeout=5) as r:
            assert json.load(r)["prefill_grid_asked"] == 512
        for _ in range(100):
            with urllib.request.urlopen(f"{base}/stats", timeout=5) as r:
                stats = json.load(r)
            if stats["prefill_grid"] == 512:
                break
            time.sleep(0.05)
        assert stats["prefill_grid"] == 512 and stats["kv_conversations"] == 0 and stats["store_clears"] == 1, stats
        try:
            urllib.request.urlopen(urllib.request.Request(f"{base}/admin/model?prefill_grid=1000", b""), timeout=5)
            raise AssertionError("a grid of 1000 was taken")
        except urllib.error.HTTPError as error:
            assert error.code == 400
        proc.send_signal(signal.SIGTERM)
        out, _ = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 0, out
    assert "STANDIN closed in the main thread" in out and "STANDIN main returned" in out, out
    assert (tmp_path / "stats_final.json").exists()
