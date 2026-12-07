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

MODEL_DIR = os.environ.get("HY4_HF_MODEL", "/path/to/Hy4-preview")
# the finder of the serving loop (the plugin): a test that starts a server in a process of its own is skipped where
# the finder does not find it, exactly when that server could not import the loop
PLUGIN = "models.experimental.hy4_preview.fused.serve._plugin"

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
    pytest.importorskip(PLUGIN, exc_type=ImportError)  # (the server this test starts imports the serving loop)
    port = free_port()
    # (SAST: the command is this test's own (a helper it built or the tree's launcher); no outside input reaches it)
    # bearer:disable python_lang_os_command_injection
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
        with urllib.request.urlopen(
            urllib.request.Request(f"{base}/admin/model?prefill_grid=512", b""), timeout=5
        ) as r:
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
        # POST /admin/model?park_rows=: the scheduler's rule from its next pass on (/stats "park"); off by default
        assert stats["park"] == {"rows": 0, "short": 256, "max_s": 2.0} and (stats["parks"], stats["parked_now"]) == (
            0,
            0,
        )
        with urllib.request.urlopen(
            urllib.request.Request(f"{base}/admin/model?park_rows=5&park_max_s=1.5", b""), timeout=5
        ) as r:
            assert json.load(r) == {"park_asked": {"rows": 5, "short": 256, "max_s": 1.5}}
        for _ in range(100):
            with urllib.request.urlopen(f"{base}/stats", timeout=5) as r:
                stats = json.load(r)
            if stats["park"]["rows"] == 5:
                break
            time.sleep(0.05)
        assert stats["park"] == {"rows": 5, "short": 256, "max_s": 1.5}, stats["park"]
        try:
            urllib.request.urlopen(urllib.request.Request(f"{base}/admin/model?park_rows=many", b""), timeout=5)
            raise AssertionError("park_rows=many was taken")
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


SPLIT_DRIVER = """
import json, os, sys, threading
from models.experimental.hy4_preview.fused.serve import board_engine, server
from models.experimental.hy4_preview.fused.serve.config import ServeConfig
from models.experimental.hy4_preview.fused.serve.engine import EmulatedEngine

class StandIn(EmulatedEngine):
    pool_frames, bench_frames, max_context = 6, 4, 32768
    def write_tables(self, tables):  # (a new binding: every answer starts at the filler's first id)
        self._cursor = [0] * len(self._cursor)
        super().write_tables(tables)
    def close(self):
        pass

def open_(**kw):
    return StandIn(ServeConfig.load(time_scale=0.0), filler_ids=json.loads(os.environ["HY4_TEST_FILLER"]))

board_engine.BoardEngine.open = staticmethod(open_)
server.main(sys.argv[1:])
"""


@pytest.mark.skipif(not os.path.isdir(MODEL_DIR), reason="the tokenizer's directory is not here")
def test_reasoning_split(tmp_path):
    pytest.importorskip(PLUGIN, exc_type=ImportError)  # (the server this test starts imports the serving loop)
    """ServeConfig.reasoning_split / POST /admin/model?reasoning_split=1 / a request's "reasoning_split": the text up
    to the think-end token is the message's ``reasoning`` (and ``reasoning_content``), the rest its ``content``; an
    answer cut inside its thinking has no content and finish_reason "length"; streaming gives reasoning deltas, then
    content deltas; usage counts every generated token and names the reasoning tokens. Off (the default): one
    ``content`` string with the marker's text in it, token for token what it was."""
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
    end = tk.token_to_id("</think:opensource>")
    assert end is not None
    think = tk.encode("We need to weigh the four options one by one before we answer.", add_special_tokens=False).ids
    answer = tk.encode("The third option holds.\n\nAnswer: C", add_special_tokens=False).ids
    filler = think + [end] + answer
    T, A, N = len(think), len(answer), len(think) + 1 + len(answer)
    port = free_port()
    # bearer:disable python_lang_os_command_injection
    proc = subprocess.Popen(
        [sys.executable, "-c", SPLIT_DRIVER, "--port", str(port), "--engine", "board", "--engine-arg", "layers=6",
         "--set", "time_scale=0.0", "--set", "block_max=1", "--out", str(tmp_path), "--model-dir", MODEL_DIR],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ, HY4_TEST_FILLER=json.dumps(filler)),
    )  # fmt: skip
    base = f"http://127.0.0.1:{port}"

    def ask(max_tokens, **more):
        body = json.dumps(
            {"messages": [{"role": "user", "content": "which one?"}], "max_tokens": max_tokens, **more}
        ).encode()
        req = urllib.request.Request(f"{base}/v1/chat/completions", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            if not more.get("stream"):
                return json.load(r)
            return [json.loads(l[6:]) for l in r.read().decode().splitlines() if l.startswith("data: {")]

    try:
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
        # off (the default): one content string, the marker's text in it
        whole = ask(N)
        m = whole["choices"][0]["message"]
        assert (
            "</think:opensource>" in m["content"]
            and "reasoning" not in m
            and m["content"].rstrip().endswith("Answer: C")
        )
        assert whole["usage"]["completion_tokens"] == N and "completion_tokens_details" not in whole["usage"]
        plain_stream = ask(N, stream=True, stream_options={"include_usage": True})
        assert (
            "".join(c["choices"][0]["delta"].get("content", "") for c in plain_stream if c["choices"]) == m["content"]
        )
        assert not any("reasoning" in c["choices"][0]["delta"] for c in plain_stream if c["choices"])
        # a request's own switch
        one = ask(N, reasoning_split=True)["choices"][0]["message"]
        assert (
            one["reasoning"].strip() == tk.decode(think).strip() and one["content"].strip() == tk.decode(answer).strip()
        )
        # the server's switch
        with urllib.request.urlopen(
            urllib.request.Request(f"{base}/admin/model?reasoning_split=1", b""), timeout=5
        ) as r:
            assert json.load(r) == {"reasoning_split": True}
        got = ask(N)
        m2 = got["choices"][0]["message"]
        assert m2["reasoning"].strip() == tk.decode(think).strip() and m2["reasoning_content"] == m2["reasoning"]
        assert m2["content"].strip() == tk.decode(answer).strip() and got["choices"][0]["finish_reason"] == "length"
        assert "think" not in m2["reasoning"] + m2["content"]
        assert got["usage"]["completion_tokens"] == N and got["usage"]["completion_tokens_details"] == {
            "reasoning_tokens": T
        }
        # the split text is the unsplit text without the marker
        assert m2["reasoning"] + "</think:opensource>" + m2["content"] == m["content"]
        # cut inside the thinking: no content, finish "length"
        cut = ask(T - 3)
        assert cut["choices"][0]["message"]["content"] is None and cut["choices"][0]["finish_reason"] == "length"
        assert cut["choices"][0]["message"]["reasoning"] and cut["usage"]["completion_tokens_details"] == {
            "reasoning_tokens": T - 3
        }
        # streaming: reasoning deltas, then content deltas; the same texts; the usage chunk as without streaming
        chunks = ask(N, stream=True, stream_options={"include_usage": True})
        deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
        kinds = ["r" if "reasoning" in d else "c" for d in deltas if d.get("reasoning") or d.get("content")]
        assert kinds == sorted(kinds, reverse=True) and "r" in kinds and "c" in kinds, kinds
        assert "".join(d.get("reasoning", "") for d in deltas) == m2["reasoning"]
        assert "".join(d.get("content", "") or "" for d in deltas) == m2["content"]
        assert all(d.get("reasoning_content") == d["reasoning"] for d in deltas if "reasoning" in d)
        assert chunks[-1]["usage"] == got["usage"] | {
            "prompt_tokens_details": chunks[-1]["usage"]["prompt_tokens_details"]
        }
        # a request that does not think: everything is content, the think token gives no text
        flat = ask(N, reasoning_effort="no_think")["choices"][0]["message"]
        assert (
            flat["reasoning"] == ""
            and "think" not in flat["content"]
            and flat["content"].rstrip().endswith("Answer: C")
        )
        # a request may turn the split off for itself
        off = ask(N, reasoning_split=False)["choices"][0]["message"]
        assert off["content"] == m["content"] and "reasoning" not in off
        with urllib.request.urlopen(f"{base}/stats", timeout=5) as r:
            assert json.load(r)["reasoning_split"] is True
        proc.send_signal(signal.SIGTERM)
        proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            print(proc.communicate()[0][-3000:])
