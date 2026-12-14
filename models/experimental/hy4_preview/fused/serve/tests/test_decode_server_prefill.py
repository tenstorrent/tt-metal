# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The decode server over HTTP on the scripted chat model WITH a prefill entry (PLAN.md 18): a chat whose prompt is
several prefill chunks long returns the scripted answer with the right usage, its next turn restarts at the grid point
below the shared prefix (``cached_tokens``), a short request still goes by steps and takes the empty row, ``/stats`` shows the prefill
counters, and the two command-line parameters reach the loop. CPU only."""

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from models.experimental.hy4_preview.fused.serve.prompt import PromptEncoder
from models.experimental.hy4_preview.fused.serve.scripted_model import ScriptedChatModel, ScriptedModel
from models.experimental.hy4_preview.fused.serve.tests.serving import MODEL_DIR, Running
from models.experimental.hy4_preview.fused.serve.tests.test_decode_server import END, USER, expected

CHUNK = 4096  # the scripted model's defaults are the device's: chunk and grid of 4,096 tokens


def long_text(seed: int, items: int) -> str:
    return "Here is a table.\n" + "\n".join(f"row {seed}-{i}: value {i * 7 + seed}" for i in range(items)) + "\nWhich?"


@pytest.fixture(scope="module")
def enc():
    return PromptEncoder(MODEL_DIR)


def test_a_long_chat_is_prefilled_and_its_next_turn_restarts_on_the_grid(enc):
    factory = lambda: ScriptedChatModel(
        MODEL_DIR, rows=2, max_positions=40_000, prefill=True, record=True
    )  # noqa: E731
    with Running(factory) as s:
        st = s.client.get("/stats").json()
        assert st["prefill"] == {"chunk": CHUNK, "grid": CHUNK, "min_tokens": 64, "decode_between": 4}

        # ---- turn 1: a prompt of more than two chunks
        turn1 = [{"role": "user", "content": long_text(1, 1000)}]
        ids, reasoning, content, reply_ids = expected(enc, turn1)
        n = len(ids)
        assert 2 * CHUNK < n < 3 * CHUNK, n
        r = s.chat(turn1, return_token_ids=True)
        assert r.status_code == 200, r.text
        d = r.json()
        c = d["choices"][0]
        assert c["finish_reason"] == "stop" and c["message"]["content"] == content
        assert c["message"]["reasoning"] == reasoning and reasoning.startswith("Scripted")
        assert d["prompt_token_ids"] == ids and c["token_ids"] == reply_ids
        n_reasoning = reply_ids.index(enc.tokenizer.token_to_id(END))
        assert d["usage"] == {
            "prompt_tokens": n, "completion_tokens": len(reply_ids) + 1, "total_tokens": n + len(reply_ids) + 1,
            "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": n_reasoning},
        }  # fmt: skip
        steps1 = len(reply_ids) + 1  # the last prompt token's step gives the first reply token; EOS takes a step
        events = s.model.events
        assert events[:4] == [
            ("reset", 0, 0), ("prefill", 0, 0, CHUNK), ("prefill", 0, CHUNK, 2 * CHUNK),
            ("prefill", 0, 2 * CHUNK, n - 1),
        ]  # fmt: skip
        assert events[4:] == [("step", k) for k in range(steps1)]
        assert s.model.calls[0] == ((ids[-1], None), (n - 1, None))
        st = s.client.get("/stats").json()
        assert (st["prefill_passes"], st["prefill_tokens"], st["prompt_tokens_fed"], st["passes"]) == (
            3,
            n - 1,
            1,
            steps1,
        )
        assert st["prefill_s"] > 0 and st["step_s"] > 0 and st["first_tokens"] == 1 and st["admit_to_first_s_max"] > 0
        last = st["recent_requests"][-1]
        assert (last["prompt_tokens"], last["reused_tokens"], last["prefill_tokens"], last["step_tokens"]) == (
            n,
            0,
            n - 1,
            1,
        )
        assert last["prefill_passes"] == 3 and last["admit_to_first_s"] == st["admit_to_first_s_sum"]

        # ---- turn 2, streamed: the row holds turn 1's prompt and reply; the new prompt shares the whole first
        # prompt with it (K = n) and is prefilled from the grid point below, 8,192
        turn2 = turn1 + [{"role": "assistant", "content": content}, {"role": "user", "content": long_text(2, 300)}]
        ids2, reasoning2, content2, reply_ids2 = expected(enc, turn2)
        n2 = len(ids2)
        assert ids2[:n] == ids and 3 * CHUNK + 1 < n2 <= 4 * CHUNK, (n, n2)
        n_events = len(events)
        body = {"messages": turn2, "stream_options": {"include_usage": True}, "return_token_ids": True}
        chunks, done, _ = s.stream("/v1/chat/completions", body)
        assert done and chunks[0]["prompt_token_ids"] == ids2
        *middle, last_chunk, usage = chunks[1:]
        assert last_chunk["choices"][0]["finish_reason"] == "stop"
        assert "".join(c["choices"][0]["delta"].get("content", "") for c in middle) == content2
        assert "".join(c["choices"][0]["delta"].get("reasoning", "") for c in middle) == reasoning2
        assert [t for c in middle for t in c["choices"][0].get("token_ids", [])] == reply_ids2
        assert usage["usage"]["prompt_tokens"] == n2 and usage["usage"]["completion_tokens"] == len(reply_ids2) + 1
        assert usage["usage"]["prompt_tokens_details"] == {"cached_tokens": 2 * CHUNK}
        assert events[n_events : n_events + 4] == [
            ("reset", 0, 2 * CHUNK), ("prefill", 0, 2 * CHUNK, 3 * CHUNK), ("prefill", 0, 3 * CHUNK, n2 - 1),
            ("step", steps1),
        ]  # fmt: skip
        st = s.client.get("/stats").json()
        assert (st["prefill_passes"], st["prefill_tokens"]) == (5, n - 1 + n2 - 1 - 2 * CHUNK)
        assert (st["reused_tokens"], st["resets"], st["rewinds"], st["prompt_tokens_fed"]) == (2 * CHUNK, 1, 1, 2)

        # ---- a short chat on the same server: 41 tokens to go, fed by steps. It shares the template's opening (the
        # system turn and the user header, 15 tokens) with row 0, which holds the conversation of more than 12,288
        # tokens. Fewer than 64 kept tokens do not decide the row: it takes the empty row 1, row 0 is left as it is
        ids3, _, content3, reply_ids3 = expected(enc, USER)
        shared = next(i for i, (a, b) in enumerate(zip(ids3, ids2)) if a != b)
        assert len(ids3) == 42 and shared == 15 and len(s.server.loop_._rows[0].kept) > 3 * CHUNK
        n_events = len(events)
        d = s.chat(USER).json()
        assert d["choices"][0]["message"]["content"] == content3
        assert d["usage"]["prompt_tokens"] == len(ids3)
        assert d["usage"]["prompt_tokens_details"] == {"cached_tokens": 0}
        assert events[n_events] == ("reset", 1, 0) and all(e[0] == "step" for e in events[n_events + 1 :])
        assert s.model.calls[-1][1][0] is None and s.server.loop_._rows[0].kept[:n2] == ids2
        st = s.client.get("/stats").json()
        assert (st["prefill_passes"], st["prefilled_requests"], st["done"], st["resets"]) == (5, 2, 3, 2)
        assert st["prompt_tokens_fed"] == 2 + len(ids3) and st["rows_prefilling"] == 0


def test_the_loop_parameters_reach_the_loop(enc):
    """DecodeServer(prefill_min_tokens=, decode_between=): a prompt the default would feed by steps is prefilled."""
    factory = lambda: ScriptedChatModel(
        MODEL_DIR, rows=1, max_positions=2048, prefill=True, prefill_chunk=16, prefill_grid=16
    )  # noqa: E731
    with Running(factory, prefill_min_tokens=8, decode_between=1) as s:
        assert s.client.get("/stats").json()["prefill"] == {"chunk": 16, "grid": 16, "min_tokens": 8, "decode_between": 1}  # fmt: skip
        ids, _, content, reply_ids = expected(enc, USER)
        d = s.chat(USER, return_token_ids=True).json()
        assert d["choices"][0]["message"]["content"] == content and d["choices"][0]["token_ids"] == reply_ids
        st = s.client.get("/stats").json()
        assert st["prefill_tokens"] == len(ids) - 1 and st["prefill_passes"] == -(-(len(ids) - 1) // 16)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_command_line_parameters(tmp_path):
    """``--prefill-min-tokens`` / ``--decode-between`` of the real process (scripted model, no lock, no device)."""
    port = free_port()
    tree = Path(__file__).resolve().parents[6]
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false", HY4_HF_MODEL=MODEL_DIR)
    env["PYTHONPATH"] = f"{tree}:{env.get('PYTHONPATH', '')}"
    args = [
        sys.executable, "-m", "models.experimental.hy4_preview.fused.serve.decode_server", "--port", str(port),
        "--model", "scripted", "--model-arg", "prefill=true", "--model-arg", "prefill_chunk=16",
        "--model-arg", "prefill_grid=16", "--model-arg", "rows=2", "--prefill-min-tokens", "12",
        "--decode-between", "2", "--out", str(tmp_path / "out"),
    ]  # fmt: skip
    log = open(tmp_path / "server.log", "w")
    # (SAST: the command is this test's own (a helper it built or the tree's launcher); no outside input reaches it)
    # bearer:disable python_lang_os_command_injection
    proc = subprocess.Popen(args, cwd=tree, env=env, stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + 60
        while True:
            assert proc.poll() is None and time.time() < deadline, (tmp_path / "server.log").read_text()
            try:
                if httpx.get(url + "/health", timeout=2).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            time.sleep(0.2)
        st = httpx.get(url + "/stats", timeout=5).json()
        assert st["prefill"] == {"chunk": 16, "grid": 16, "min_tokens": 12, "decode_between": 2}
        script = ScriptedModel()  # a raw completion's tokens are the plain hash of what the row holds
        # 99 tokens to go in 7 passes (14 per pass: prefilled); 11 to go in one pass (under 12: steps)
        long_ids, short_ids = list(range(100, 200)), list(range(300, 312))
        for ids in (long_ids, short_ids):
            body = {"prompt": ids, "max_tokens": 3, "return_token_ids": True}
            d = httpx.post(url + "/v1/completions", json=body, timeout=30).json()
            assert d["choices"][0]["token_ids"] == script.expected(ids, 3)[0]
            assert d["usage"]["prompt_tokens"] == len(ids) and d["usage"]["completion_tokens"] == 3
        st = httpx.get(url + "/stats", timeout=5).json()
        assert (st["prefill_passes"], st["prefill_tokens"], st["prompt_tokens_fed"]) == (7, 99, 1 + 12)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(60) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        log.close()
    final = (tmp_path / "out" / "stats_final.json").read_text()
    assert '"prefill_passes": 7' in final
    records = (tmp_path / "out" / "requests.jsonl").read_text().splitlines()
    assert len(records) == 2 and '"prefill_tokens": 99' in records[0] and '"step_tokens": 12' in records[1]
