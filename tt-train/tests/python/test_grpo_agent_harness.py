# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the HTTP agent harness, multi-turn orchestrator, and HttpRolloutClient integration."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import List

from ttml.trainers.grpo_trainer import GRPOConfig, GRPOTrainer, HttpRolloutConfig, grpo_ttml_model
from ttml.trainers.grpo_trainer.remote_rollout import disaggregated_weight_bridge, http_client
from ttml.trainers.grpo_trainer.remote_rollout.async_http_rollout_client import AsyncHttpRolloutClient
from ttml.trainers.grpo_trainer.remote_rollout.http_rollout_client import HttpRolloutClient
from ttml.trainers.grpo_trainer.remote_rollout.sync_remote_rollout_batch_source import SyncRemoteRolloutBatchSource

_AGENT_HARNESS_DIR = pathlib.Path(__file__).resolve().parents[2] / "sources" / "examples" / "grpo" / "agent_harness"


def _load_example_module(module_name: str):
    if str(_AGENT_HARNESS_DIR) not in sys.path:
        sys.path.insert(0, str(_AGENT_HARNESS_DIR))
    spec = importlib.util.spec_from_file_location(module_name, _AGENT_HARNESS_DIR / f"{module_name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


agent_harness = _load_example_module("agent_harness")
agent_orchestrator = _load_example_module("agent_orchestrator")


def test_agent_harness_calculator_http_lifecycle(expect_error):
    assert agent_harness.safe_eval_calc("15 * 27 + 4") == "409"
    assert agent_harness.safe_eval_calc("(10 - 3) * 6 / 2") == "21"
    with expect_error(ValueError, "unsupported expression element"):
        agent_harness.safe_eval_calc("__import__('os').system('id')")
    with expect_error(ValueError, "exceeds limit"):
        agent_harness.safe_eval_calc("2 ** 1000")
    with expect_error(ValueError, "magnitude limit"):
        agent_harness.safe_eval_calc("(10 ** 9) ** 100")
    with expect_error(ValueError, "complex"):
        agent_harness.safe_eval_calc("(-1) ** 0.5")
    with expect_error(ValueError, "complex"):
        agent_harness.safe_eval_calc("(-1e308) ** 0.5 * 1e308")

    srv, rt = agent_harness.start_harness_server("127.0.0.1", 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = agent_harness.AgentHarnessClient(f"http://127.0.0.1:{srv.server_address[1]}")
        assert client.health()["envs"] == ["calc"]

        sess = client.create_session(env_id="calc", metadata={"task": "gsm8k"})
        sid = sess["session_id"]
        assert rt.active_sessions == 1
        assert sess["tools"][0]["name"] == "calculator"

        step1 = client.step(sid, tool_name="calculator", arguments={"expression": "18 * 12"})
        assert step1["observation"] == "216"
        assert step1["error"] is None
        assert step1["step_index"] == 1

        step_bad = client.step(sid, tool_name="shell", arguments={"cmd": "ls"})
        assert "unknown tool" in step_bad["error"]

        closed = client.close_session(sid)
        assert closed["status"] == "closed"
        assert rt.active_sessions == 0
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5.0)


def test_agent_orchestrator_multiturn_token_prefix_and_loss_mask():
    # Character-level deterministic tokenizer for exact token-ID prefix testing
    encode_fn = lambda s: [ord(ch) for ch in s]
    decode_fn = lambda ids: "".join(chr(i) for i in ids)

    harness_srv, harness_rt = agent_harness.start_harness_server("127.0.0.1", 0)
    h_thr = threading.Thread(target=harness_srv.serve_forever, daemon=True)
    h_thr.start()
    harness_url = f"http://127.0.0.1:{harness_srv.server_address[1]}"

    seen_requests: List[List[int]] = []

    class _FakeWorkerHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            inp = body["input_ids"]
            seen_requests.append(list(inp))
            if len(seen_requests) == 1:
                text = 'Let us compute: <tool_call>{"name":"calculator","arguments":{"expression":"15 * 27"}}</tool_call> IGNORED'
            else:
                text = " Answer is 405."
            out_ids = encode_fn(text)
            resp = {
                "output_ids": out_ids,
                "meta_info": {
                    "output_token_logprobs": [[-0.25, tid] for tid in out_ids],
                    "weight_version": 2,
                },
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    w_srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeWorkerHandler)
    w_thr = threading.Thread(target=w_srv.serve_forever, daemon=True)
    w_thr.start()
    worker_url = f"http://127.0.0.1:{w_srv.server_address[1]}"

    orch_srv, orch_rt = agent_orchestrator.start_orchestrator_server(
        inference_url=worker_url,
        harness_url=harness_url,
        encode_fn=encode_fn,
        decode_fn=decode_fn,
        host="127.0.0.1",
        port=0,
    )
    o_thr = threading.Thread(target=orch_srv.serve_forever, daemon=True)
    o_thr.start()
    orch_url = f"http://127.0.0.1:{orch_srv.server_address[1]}"

    try:
        prompt_ids = encode_fn("What is 15 * 27?")
        res = http_client.http_json(
            f"{orch_url}/v1/rollout/episode",
            {
                "input_ids": prompt_ids,
                "sampling_params": {"temperature": 1.0, "top_k": 32, "top_p": 1.0},
                "env_id": "calc",
                "max_turns": 4,
                "max_completion_length": 256,
            },
            method="POST",
        )
        assert res["turns"] == 2
        assert res["weight_version"] == 2
        assert len(res["tool_calls"]) == 1
        assert res["tool_calls"][0]["observation"] == "405"
        assert harness_rt.active_sessions == 0
        assert orch_rt.active_episodes == 0

        full_text = decode_fn(res["output_ids"])
        assert "IGNORED" not in full_text
        assert "<tool_response>405</tool_response>" in full_text
        assert full_text.endswith(" Answer is 405.")

        # Verify strict token-ID prefix invariance on turn 2 (zero retokenization drift)
        assert len(seen_requests) == 2
        assert seen_requests[0] == prompt_ids
        env_text = "\n<tool_response>405</tool_response>\n"
        turn1_kept_text = (
            'Let us compute: <tool_call>{"name":"calculator","arguments":{"expression":"15 * 27"}}</tool_call>'
        )
        assert seen_requests[1] == prompt_ids + encode_fn(turn1_kept_text) + encode_fn(env_text)

        # Verify exact loss_mask: 1.0 for assistant tokens, 0.0 for tool_response tokens
        n_t1 = len(encode_fn(turn1_kept_text))
        n_env = len(encode_fn(env_text))
        n_t2 = len(encode_fn(" Answer is 405."))
        assert res["loss_mask"][:n_t1] == [1.0] * n_t1
        assert res["loss_mask"][n_t1 : n_t1 + n_env] == [0.0] * n_env
        assert res["loss_mask"][n_t1 + n_env : n_t1 + n_env + n_t2] == [1.0] * n_t2
        assert res["logprobs"][n_t1 : n_t1 + n_env] == [0.0] * n_env
    finally:
        for srv, thr in ((orch_srv, o_thr), (w_srv, w_thr), (harness_srv, h_thr)):
            srv.shutdown()
            srv.server_close()
            thr.join(timeout=5.0)


def test_http_rollout_client_with_agent_orchestrator_and_episode_pause(monkeypatch):
    events: List[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _reply(self, obj):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length:
                self.rfile.read(length)
            events.append(self.path)
            if self.path == "/v1/rollout/episode":
                self._reply(
                    {
                        "output_ids": [10, 11, 90, 91, 12],
                        "logprobs": [-0.2, -0.3, 0.0, 0.0, -0.1],
                        "loss_mask": [1.0, 1.0, 0.0, 0.0, 1.0],
                        "weight_version": 0,
                        "turns": 2,
                    }
                )
            elif self.path == "/pause_generation":
                self._reply({"status": "ok", "landing_slot": 1})
            else:
                self._reply({"status": "ok"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    class _FakeSender:
        def send_weights(self, weights, *, dst_slot, report_timings=True):
            events.append(f"migrate:{dst_slot}")
            return disaggregated_weight_bridge.WeightTransferStats(
                migration_id=1,
                dst_slot=dst_slot,
                total_bytes=1024,
                num_chunks=1,
                pad_copy_s=0.01,
                migrate_rpc_s=0.02,
                total_s=0.03,
                rpc_gbps=1.0,
                effective_gbps=1.0,
                response={"status": "SUCCESSFUL"},
            )

        def close(self):
            pass

    monkeypatch.setattr(grpo_ttml_model, "weights_ref_hf_dict", lambda m: {"w": m})
    fake_tok = types.SimpleNamespace(decode=lambda ids, **kw: "ok")
    client = HttpRolloutClient(
        worker_url=base,
        control_url=base,
        agent_orchestrator_url=base,
        env_id="calc",
        max_turns=3,
        weight_sender=_FakeSender(),
        num_generations=2,
        max_completion_length=8,
    )
    src = SyncRemoteRolloutBatchSource(
        client=client,
        prompts=[[1, 2]],
        extra_columns={},
        batch_prompts=1,
        tokenizer=fake_tok,
        reward_funcs=[lambda completions, **kw: [1.0] * len(completions)],
        num_generations=2,
        max_completion_length=8,
        weight_sync_every=1,
    )
    try:
        src.update_weights(object(), step=0)
        assert events == [
            "/pause_episodes",
            "/pause_generation",
            "migrate:1",
            "/commit_weights",
            "/flush_cache",
            "/resume_generation",
            "/resume_episodes",
        ]
        batches = list(src)
        assert len(batches) == 1
        rb = batches[0].rollout
        assert rb.loss_mask is not None
        assert rb.loss_mask.shape == (2, 8)
        assert rb.loss_mask[0, :5].tolist() == [1.0, 1.0, 0.0, 0.0, 1.0]
        assert rb.loss_mask[0, 5:].tolist() == [0.0, 0.0, 0.0]
    finally:
        src.close()
        srv.shutdown()
        srv.server_close()
        thr.join(timeout=5.0)


def test_http_rollout_client_turn_weight_versions_sync_vs_async(expect_error):
    mode = {"turn_versions": [1, 2], "weight_version": 1, "pause_gen_fail": False}
    events: List[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _reply(self, code: int, obj):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length:
                self.rfile.read(length)
            events.append(self.path)
            if self.path == "/v1/rollout/episode":
                self._reply(
                    200,
                    {
                        "output_ids": [10, 11],
                        "logprobs": [-0.2, -0.3],
                        "loss_mask": [1.0, 1.0],
                        "weight_version": mode["weight_version"],
                        "turn_weight_versions": mode["turn_versions"],
                    },
                )
            elif self.path == "/pause_generation" and mode["pause_gen_fail"]:
                self._reply(500, {"error": "pause failed"})
            else:
                self._reply(200, {"status": "ok", "landing_slot": 0})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    base_url = f"http://127.0.0.1:{srv.server_address[1]}"
    client = HttpRolloutClient(
        worker_url=base_url,
        agent_orchestrator_url=base_url,
        weight_sender=types.SimpleNamespace(send_weights=lambda *a, **k: None, close=lambda: None),
        num_generations=1,
        max_completion_length=8,
    )
    try:
        # Sync mode rejects mixed per-turn versions; async mode accepts them using min(turn_versions).
        with expect_error(RuntimeError, "mixed policy versions across turns"):
            client.remote_generate([[1, 2]], check_version_match=True)

        comps, lps, ver, masks = client.remote_generate([[1, 2]], check_version_match=False)
        assert ver == 1
        assert comps == [[10, 11]]
        assert masks == [[1.0, 1.0]]

        # Failing /pause_generation after /pause_episodes still resumes episodes.
        events.clear()
        mode["pause_gen_fail"] = True
        with expect_error(RuntimeError, "pause failed"):
            client.send_weights({}, version=0)
        assert events == ["/pause_episodes", "/pause_generation", "/resume_episodes"]
    finally:
        srv.shutdown()
        srv.server_close()
        thr.join(timeout=5.0)


def test_agent_harness_session_reaping_and_non_object_json(expect_error, monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr(agent_harness.time, "monotonic", lambda: clock["now"])

    srv, rt = agent_harness.start_harness_server("127.0.0.1", 0, session_ttl_s=10.0, max_sessions=2)
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        client = agent_harness.AgentHarnessClient(base)
        s1 = client.create_session(env_id="calc")["session_id"]
        clock["now"] += 1.0
        s2 = client.create_session(env_id="calc")["session_id"]
        assert rt.active_sessions == 2
        # Exceeding max_sessions evicts the oldest session.
        clock["now"] += 1.0
        s3 = client.create_session(env_id="calc")["session_id"]
        assert rt.active_sessions == 2
        with expect_error(RuntimeError, "404"):
            client.close_session(s1)
        # Idle sessions older than session_ttl_s are reaped on next create_session.
        clock["now"] += 20.0
        s4 = client.create_session(env_id="calc")["session_id"]
        assert rt.active_sessions == 1
        with expect_error(RuntimeError, "404"):
            client.close_session(s2)
        with expect_error(RuntimeError, "404"):
            client.close_session(s3)
        assert client.close_session(s4)["status"] == "closed"

        # Non-object JSON body returns HTTP 400 rather than 500.
        req = urllib.request.Request(
            f"{base}/v1/sessions",
            data=b"[1, 2, 3]",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with expect_error(urllib.error.HTTPError, "400"):
            opener.open(req, timeout=5.0)
    finally:
        srv.shutdown()
        srv.server_close()
        thr.join(timeout=5.0)


def test_orchestrator_pause_drains_active_episode():
    """Verify per-turn pause drains turn 1 generation while harness tool step is blocked, and gates turn 2."""
    encode_fn = lambda s: [ord(ch) for ch in s]
    decode_fn = lambda ids: "".join(chr(i) for i in ids)

    entered_step = threading.Event()
    release_step = threading.Event()

    class _BlockingHarnessHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _reply(self, code: int, obj):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length:
                self.rfile.read(length)
            if self.path == "/v1/sessions":
                self._reply(201, {"session_id": "s1", "env_id": "calc", "tools": []})
                return
            if self.path.endswith("/step"):
                entered_step.set()
                release_step.wait(timeout=5.0)
                self._reply(200, {"session_id": "s1", "step_index": 1, "observation": "5", "done": False, "reward": None})
                return
            self._reply(404, {"error": self.path})

        def do_DELETE(self):
            self._reply(200, {"status": "closed", "session_id": "s1", "steps": 1, "reward": None})

    h_srv = ThreadingHTTPServer(("127.0.0.1", 0), _BlockingHarnessHandler)
    h_thr = threading.Thread(target=h_srv.serve_forever, daemon=True)
    h_thr.start()
    harness_url = f"http://127.0.0.1:{h_srv.server_address[1]}"

    entered_turn1 = threading.Event()
    release_turn1 = threading.Event()
    entered_turn2 = threading.Event()
    turn_counter = {"n": 0}

    class _MultiTurnWorkerHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length:
                self.rfile.read(length)
            turn_counter["n"] += 1
            if turn_counter["n"] == 1:
                entered_turn1.set()
                release_turn1.wait(timeout=5.0)
                text = "<calc>2 + 3</calc>"
            else:
                entered_turn2.set()
                text = " Answer is 5."
            out_ids = encode_fn(text)
            resp = {
                "output_ids": out_ids,
                "meta_info": {
                    "output_token_logprobs": [[-0.1, tid] for tid in out_ids],
                    "weight_version": 0,
                },
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    w_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MultiTurnWorkerHandler)
    w_thr = threading.Thread(target=w_srv.serve_forever, daemon=True)
    w_thr.start()
    worker_url = f"http://127.0.0.1:{w_srv.server_address[1]}"

    orch_srv, orch_rt = agent_orchestrator.start_orchestrator_server(
        inference_url=worker_url,
        harness_url=harness_url,
        encode_fn=encode_fn,
        decode_fn=decode_fn,
    )
    o_thr = threading.Thread(target=orch_srv.serve_forever, daemon=True)
    o_thr.start()

    ep_thr = None
    p_thr = None
    try:
        ep_done = threading.Event()
        ep_result = {}

        def _run_ep():
            ep_result["out"] = orch_rt.run_episode(
                prompt_ids=encode_fn("hi"),
                sampling_params={"temperature": 1.0},
                env_id="calc",
                max_turns=3,
                max_completion_length=128,
            )
            ep_done.set()

        ep_thr = threading.Thread(target=_run_ep, daemon=True)
        ep_thr.start()
        assert entered_turn1.wait(timeout=5.0)
        assert orch_rt.active_episodes == 1
        assert orch_rt.active_generations == 1

        pause_done = threading.Event()
        pause_res = {}

        def _pause():
            pause_res["out"] = orch_rt.pause_episodes(timeout_s=5.0)
            pause_done.set()

        p_thr = threading.Thread(target=_pause, daemon=True)
        p_thr.start()
        time.sleep(0.05)
        # Turn 1 generation is still running, so pause must wait.
        assert not pause_done.is_set()

        # Releasing turn 1 moves the episode into the blocked harness tool step.
        # pause_episodes() must return NOW even though the episode itself is still active!
        release_turn1.set()
        assert entered_step.wait(timeout=5.0)
        assert pause_done.wait(timeout=5.0)
        assert pause_res["out"]["status"] == "ok"
        assert pause_res["out"]["active_generations"] == 0
        assert pause_res["out"]["active_episodes"] == 1
        assert orch_rt.active_episodes == 1
        assert orch_rt.active_generations == 0
        assert orch_rt.paused is True

        # Release the harness step: turn 2 must remain blocked while paused.
        release_step.set()
        assert not entered_turn2.wait(timeout=0.1)
        assert not ep_done.is_set()

        # Resuming unblocks turn 2 and finishes the 2-turn episode.
        orch_rt.resume_episodes()
        assert orch_rt.paused is False
        assert entered_turn2.wait(timeout=5.0)
        assert ep_done.wait(timeout=5.0)
        assert ep_result["out"]["turns"] == 2
        assert orch_rt.active_episodes == 0
    finally:
        release_turn1.set()
        release_step.set()
        orch_rt.resume_episodes()
        if ep_thr is not None:
            ep_thr.join(timeout=5.0)
        if p_thr is not None:
            p_thr.join(timeout=5.0)
        for srv, thr in ((orch_srv, o_thr), (w_srv, w_thr), (h_srv, h_thr)):
            srv.shutdown()
            srv.server_close()
            thr.join(timeout=5.0)


def test_async_http_rollout_client_forwards_agent_loss_mask():
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length:
                self.rfile.read(length)
            if self.path == "/v1/rollout/episode":
                obj = {
                    "output_ids": [10, 11, 90, 91, 12],
                    "logprobs": [-0.2, -0.3, 0.0, 0.0, -0.1],
                    "loss_mask": [1.0, 1.0, 0.0, 0.0, 1.0],
                    "weight_version": 0,
                    "turn_weight_versions": [0, 0],
                }
            else:
                obj = {"status": "ok", "landing_slot": 0}
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def _fake_send_weights(*_a, dst_slot=0, **_k):
        return disaggregated_weight_bridge.WeightTransferStats(
            migration_id=1,
            dst_slot=dst_slot,
            total_bytes=1024,
            num_chunks=1,
            pad_copy_s=0.01,
            migrate_rpc_s=0.02,
            total_s=0.03,
            rpc_gbps=1.0,
            effective_gbps=1.0,
            response={"status": "SUCCESSFUL"},
        )

    http_rollout = HttpRolloutClient(
        worker_url=base,
        agent_orchestrator_url=base,
        weight_sender=types.SimpleNamespace(send_weights=_fake_send_weights, close=lambda: None),
        num_generations=2,
        max_completion_length=8,
    )
    async_client = AsyncHttpRolloutClient(
        http_client=http_rollout,
        prompts=[[1, 2]],
        extra_columns={},
        batch_prompts=1,
        tokenizer=types.SimpleNamespace(decode=lambda ids, **kw: "ok"),
        reward_funcs=[lambda completions, **kw: [1.0] * len(completions)],
        num_generations=2,
        max_completion_length=8,
        rollout_queue_capacity=1,
    )
    try:
        async_client.send_weights({}, version=0)
        scored = async_client.pop()
        assert scored is not None
        rb = scored.rollout
        assert rb.loss_mask is not None
        assert rb.loss_mask.shape == (2, 8)
        assert rb.loss_mask[0, :5].tolist() == [1.0, 1.0, 0.0, 0.0, 1.0]
        assert rb.loss_mask[0, 5:].tolist() == [0.0, 0.0, 0.0]
    finally:
        async_client.shutdown()
        srv.shutdown()
        srv.server_close()
        thr.join(timeout=5.0)


def test_http_rollout_config_agent_fields_and_trainer_wiring(tmp_path, expect_error, monkeypatch):
    from ttml.trainers.grpo_trainer.remote_rollout import http_rollout_factory

    wt_path = str(tmp_path / "wt.pb")
    ws_cfg = {"type": "disaggregated", "transfer_url": "http://127.0.0.1:9000", "weight_table_path": wt_path}
    cfg = HttpRolloutConfig(
        worker_url="http://127.0.0.1:8000",
        weight_sync=ws_cfg,
        agent_orchestrator_url="http://127.0.0.1:30500",
    )
    assert cfg.env_id is None
    assert cfg.max_turns == 4

    with expect_error(ValueError, "max_turns"):
        HttpRolloutConfig(
            worker_url="http://127.0.0.1:8000",
            weight_sync=ws_cfg,
            max_turns=0,
        )

    captured = {}
    ready_urls = []

    class _FakeSender:
        def __init__(self, *, pb_path=None, **_kwargs):
            if pb_path:
                with open(pb_path, "wb") as f:
                    f.write(b"fake-pb")

        def wait_ready(self, **_kwargs):
            return {"status": "ok"}

        def close(self):
            pass

    class _FakeTrainer(GRPOTrainer):
        def __init__(self):
            self.config = GRPOConfig(
                epsilon=0.2,
                per_device_train_batch_size=1,
                num_generations=2,
                max_completion_length=16,
                num_iterations=1,
                gradient_accumulation_steps=1,
                logging_steps=1,
                output_dir=str(tmp_path),
                checkpointing=False,
                checkpoint_interval=10,
                prompts_to_train=1,
                temperature=1.0,
                warmup_steps=0,
                rollout_backend="http_remote_sync",
                http_rollout=HttpRolloutConfig(
                    worker_url="http://127.0.0.1:8000",
                    weight_sync=ws_cfg,
                    agent_orchestrator_url="http://127.0.0.1:30500",
                    env_id="my-env",
                    max_turns=6,
                ),
            )
            self.model = object()
            self.model_source = "dummy/model"
            self.tokenizer = None
            self.transformer_config = None

    monkeypatch.setattr(http_rollout_factory, "weights_ref_hf_dict", lambda m: {"w": m})
    monkeypatch.setattr(http_rollout_factory, "DisaggregatedWeightSender", _FakeSender)
    monkeypatch.setattr(http_rollout_factory, "wait_for_worker_ready", lambda url, **_k: ready_urls.append(url))
    monkeypatch.setattr(http_rollout_factory, "validate_http_worker_info", lambda *_a, **_k: "dummy/model")

    def _capture_client(**kwargs):
        captured.update(kwargs)
        return types.SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(http_rollout_factory, "HttpRolloutClient", _capture_client)
    trainer = _FakeTrainer()
    trainer._build_rollout_client(None)
    assert ready_urls == ["http://127.0.0.1:8000", "http://127.0.0.1:30500"]
    assert captured["agent_orchestrator_url"] == "http://127.0.0.1:30500"
    assert captured["weight_sync"].agent_orchestrator_url == "http://127.0.0.1:30500"
    assert captured["env_id"] == "my-env"
    assert captured["max_turns"] == 6


def test_pause_episodes_failure_still_resumes_and_env_reward_and_chat_template(expect_error):
    """Covers /pause_episodes timeout recovery, env_reward/assistant_completions, standalone imports, and chat template."""
    import ast

    # 1. Verify agent_orchestrator.py has zero ttml / ttnn imports.
    orch_src = (_AGENT_HARNESS_DIR / "agent_orchestrator.py").read_text(encoding="utf-8")
    tree = ast.parse(orch_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("ttml", "ttnn")), f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(("ttml", "ttnn")), f"Forbidden import: {node.module}"

    # 2. Verify format_tool_observation_text uses tokenizer.chat_template (tool role) when present.
    class _ChatTok:
        chat_template = "dummy-template"

        def apply_chat_template(self, msgs, add_generation_prompt=False, tokenize=False):
            out = "".join(f"<|{m['role']}|>{m.get('content', '')}<|end|>" for m in msgs)
            if add_generation_prompt:
                out += "<|assistant|>"
            return out

    formatted = agent_orchestrator.format_tool_observation_text("405", tool_name="calculator", tokenizer=_ChatTok())
    assert formatted == "<|tool|>405<|end|><|assistant|>"
    assert (
        agent_orchestrator.format_tool_observation_text("405", tokenizer=None)
        == "\n<tool_response>405</tool_response>\n"
    )

    # 3. Verify /pause_episodes failure STILL triggers idempotent /resume_episodes, AND env_reward bypasses host reward_funcs.
    events: List[str] = []
    mode = {"fail_pause_ep": True}

    class _H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _reply(self, code: int, obj):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length:
                self.rfile.read(length)
            events.append(self.path)
            if self.path == "/pause_episodes" and mode["fail_pause_ep"]:
                self._reply(504, {"error": "pause_episodes timed out"})
                return
            if self.path == "/v1/rollout/episode":
                self._reply(
                    200,
                    {
                        "output_ids": [65, 66, 48, 49, 67],  # "AB" (asst), "01" (tool), "C" (asst)
                        "logprobs": [-0.1, -0.2, 0.0, 0.0, -0.1],
                        "loss_mask": [1.0, 1.0, 0.0, 0.0, 1.0],
                        "weight_version": 0,
                        "env_reward": 0.75,
                    },
                )
                return
            self._reply(200, {"status": "ok", "landing_slot": 0})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        client = HttpRolloutClient(
            worker_url=base,
            agent_orchestrator_url=base,
            weight_sender=types.SimpleNamespace(send_weights=lambda *a, **k: None, close=lambda: None),
            num_generations=2,
            max_completion_length=8,
        )
        with expect_error(RuntimeError, "504"):
            client.send_weights({}, version=0)
        # Must call idempotent /resume_episodes even though /pause_episodes failed!
        assert events == ["/pause_episodes", "/resume_episodes"]

        # Verify env_reward flows through RolloutBatch.rewards -> ScoredRolloutBatch without calling host reward_funcs.
        host_reward_called = {"val": False}

        def _should_not_run(completions, **_k):
            host_reward_called["val"] = True
            return [999.0] * len(completions)

        src = SyncRemoteRolloutBatchSource(
            client=client,
            prompts=[[1, 2]],
            extra_columns={},
            batch_prompts=1,
            tokenizer=types.SimpleNamespace(decode=lambda ids, **kw: "".join(chr(i) for i in ids)),
            reward_funcs=[_should_not_run],
            num_generations=2,
            max_completion_length=8,
            weight_sync_every=1,
        )
        src._pushed_version = 0
        batches = list(src)
        assert len(batches) == 1
        assert host_reward_called["val"] is False
        assert batches[0].rewards.tolist() == [0.75, 0.75]
        assert "env_reward" in batches[0].reward_components

        # Also verify assistant_completions excludes loss_mask==0 tokens when host reward_funcs DO run.
        from ttml.trainers.grpo_trainer.grpo_trainer import RolloutBatch
        from ttml.trainers.grpo_trainer.rollout_batch_source import score_rollout
        import numpy as np

        seen_asst = []

        def _check_asst(completions, assistant_completions, **_k):
            seen_asst.extend(assistant_completions)
            return [1.0] * len(completions)

        rb = RolloutBatch(
            weight_version=0,
            prompts=[[1, 2]],
            completions=[[65, 66, 48, 49, 67]],
            logprobs=np.zeros((1, 8), dtype=np.float32),
            loss_mask=np.array([[1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        )
        score_rollout(
            rb,
            [[1, 2]],
            {},
            tokenizer=types.SimpleNamespace(decode=lambda ids, **kw: "".join(chr(i) for i in ids)),
            reward_funcs=[_check_asst],
            num_generations=1,
            generation_time_s=0.0,
        )
        assert seen_asst == ["ABC"]
    finally:
        srv.shutdown()
        srv.server_close()
        thr.join(timeout=5.0)


def test_chat_template_edge_cases_and_think_parsing():
    # 1. Template that rejects role="tool" on every call must fall back cleanly instead of raising.
    class _RejectToolTok:
        chat_template = "strict"

        def apply_chat_template(self, msgs, add_generation_prompt=False, tokenize=False):
            if any(m.get("role") == "tool" for m in msgs):
                raise ValueError("tool role unsupported")
            return "".join(m.get("content", "") for m in msgs)

    assert (
        agent_orchestrator.format_tool_observation_text("405", tool_name="calculator", tokenizer=_RejectToolTok())
        == "\n<tool_response>405</tool_response>\n"
    )

    # 2. TinyLlama-like template that ignores role="tool" and omits obs must fall back cleanly.
    class _TinyLlamaTok:
        chat_template = "tinyllama"

        def apply_chat_template(self, msgs, add_generation_prompt=False, tokenize=False):
            out = "".join(f"<|{m['role']}|>\n{m.get('content', '')}</s>\n" for m in msgs if m["role"] != "tool")
            if add_generation_prompt:
                out += "<|assistant|>\n"
            return out

    assert (
        agent_orchestrator.format_tool_observation_text("405", tool_name="calculator", tokenizer=_TinyLlamaTok())
        == "\n<tool_response>405</tool_response>\n"
    )
    assert (
        agent_orchestrator.format_tool_observation_text("", tool_name="calculator", tokenizer=_TinyLlamaTok())
        == "\n<tool_response></tool_response>\n"
    )

    # 3. Qwen3-like template: empty assistant content diverges between prefix and full, while
    #    non-empty <think> content aligns and preserves/injects <|im_end|>\n cleanly.
    class _Qwen3LikeTok:
        chat_template = "qwen3"
        eos_token = "<|im_end|>"

        def apply_chat_template(self, msgs, add_generation_prompt=False, tokenize=False):
            parts = []
            for idx, m in enumerate(msgs):
                role = m["role"]
                if role == "assistant":
                    content = m.get("content", "")
                    if not content and idx == len(msgs) - 1:
                        content = "<think>\n\n</think>\n\n"
                    tc = ""
                    if m.get("tool_calls"):
                        tc = '<tool_call>\n{"name": "calculator", "arguments": {}}\n</tool_call>'
                    parts.append(f"<|im_start|>assistant\n{content}{tc}<|im_end|>\n")
                elif role == "tool":
                    parts.append(f"<|im_start|>user\n<tool_response>\n{m['content']}\n</tool_response><|im_end|>\n")
                else:
                    parts.append(f"<|im_start|>{role}\n{m['content']}<|im_end|>\n")
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n")
            return "".join(parts)

    q_tok = _Qwen3LikeTok()
    q_after_eot = agent_orchestrator.format_tool_observation_text(
        "405", tool_name="calculator", tokenizer=q_tok, include_assistant_eot=False
    )
    assert q_after_eot == "\n<|im_start|>user\n<tool_response>\n405\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
    q_with_eot = agent_orchestrator.format_tool_observation_text(
        "405", tool_name="calculator", tokenizer=q_tok, include_assistant_eot=True
    )
    assert (
        q_with_eot
        == "<|im_end|>\n<|im_start|>user\n<tool_response>\n405\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
    )

    # 4. Llama-3.1-like template: <|eot_id|> closing token + JSON-quoted observation.
    class _Llama3LikeTok:
        chat_template = "llama3"
        eos_token = "<|eot_id|>"

        def apply_chat_template(self, msgs, add_generation_prompt=False, tokenize=False):
            parts = []
            for m in msgs:
                role = m["role"]
                if role == "tool":
                    parts.append(f"<|start_header_id|>ipython<|end_header_id|>\n\n{json.dumps(m['content'])}<|eot_id|>")
                elif role == "assistant" and m.get("tool_calls"):
                    parts.append('<|start_header_id|>assistant<|end_header_id|>\n\n{"name": "calculator"}<|eot_id|>')
                else:
                    parts.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{m.get('content', '')}<|eot_id|>")
            if add_generation_prompt:
                parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
            return "".join(parts)

    l_tok = _Llama3LikeTok()
    l_after_eot = agent_orchestrator.format_tool_observation_text(
        "405", tool_name="calculator", tokenizer=l_tok, include_assistant_eot=False
    )
    assert l_after_eot == '<|start_header_id|>ipython<|end_header_id|>\n\n"405"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'
    l_with_eot = agent_orchestrator.format_tool_observation_text(
        "405", tool_name="calculator", tokenizer=l_tok, include_assistant_eot=True
    )
    assert l_with_eot == '<|eot_id|><|start_header_id|>ipython<|end_header_id|>\n\n"405"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'

    # 5. parse_first_tool_call skips <think>...</think>, unclosed <think>, and prompt-opened ...</think>.
    s = "<think>maybe <calc>1+1</calc></think>\nLet's compute <calc>2+3</calc> extra"
    parsed = agent_orchestrator.parse_first_tool_call(s)
    assert parsed is not None
    assert parsed[0] == "calculator"
    assert parsed[1] == {"expression": "2+3"}
    assert s[: parsed[3]] == "<think>maybe <calc>1+1</calc></think>\nLet's compute <calc>2+3</calc>"

    assert agent_orchestrator.parse_first_tool_call("<think>thinking <calc>1+1</calc>") is None

    s_prompt_think = "reasoning <calc>1+1</calc></think>\n<calc>4*5</calc>"
    parsed2 = agent_orchestrator.parse_first_tool_call(s_prompt_think)
    assert parsed2 is not None
    assert parsed2[1] == {"expression": "4*5"}
    assert s_prompt_think[: parsed2[3]] == s_prompt_think

    # 6. End-to-end run_episode with Qwen3-like tokenizer: both emitted EOT (preserved, mask=1.0)
    #    and missing EOT (injected, mask=0.0) produce identical valid chat-template prefixes on turn 2.
    encode_fn = lambda text: [ord(c) for c in text]
    decode_fn = lambda ids: "".join(chr(i) for i in ids)
    harness_srv, _ = agent_harness.start_harness_server("127.0.0.1", 0)
    h_thr = threading.Thread(target=harness_srv.serve_forever, daemon=True)
    h_thr.start()
    harness_url = f"http://127.0.0.1:{harness_srv.server_address[1]}"

    mode = {"turn1_text": "<calc>2+3</calc><|im_end|>", "calls": 0}
    seen_turn2: List[str] = []

    class _W(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            mode["calls"] += 1
            if mode["calls"] % 2 == 1:
                text = mode["turn1_text"]
            else:
                seen_turn2.append(decode_fn(body["input_ids"]))
                text = "5<|im_end|>"
            out_ids = encode_fn(text)
            raw = json.dumps(
                {
                    "output_ids": out_ids,
                    "meta_info": {"output_token_logprobs": [[-0.1, tid] for tid in out_ids], "weight_version": 1},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    w_srv = ThreadingHTTPServer(("127.0.0.1", 0), _W)
    w_thr = threading.Thread(target=w_srv.serve_forever, daemon=True)
    w_thr.start()
    rt = agent_orchestrator.AgentOrchestratorRuntime(
        inference_url=f"http://127.0.0.1:{w_srv.server_address[1]}",
        harness_url=harness_url,
        encode_fn=encode_fn,
        decode_fn=decode_fn,
        tokenizer=q_tok,
    )
    try:
        # Case A: model emitted <|im_end|> right after </calc> -> preserved with loss_mask=1.0
        res_a = rt.run_episode(prompt_ids=encode_fn("P"), sampling_params={}, max_turns=3, max_completion_length=512)
        eot_end_a = len(encode_fn("<calc>2+3</calc><|im_end|>"))
        assert res_a["loss_mask"][:eot_end_a] == [1.0] * eot_end_a
        assert seen_turn2[-1] == (
            "P<calc>2+3</calc><|im_end|>\n"
            "<|im_start|>user\n<tool_response>\n5\n</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n"
        )

        # Case B: model emitted trailing text without EOT -> EOT injected with loss_mask=0.0
        mode["turn1_text"] = "<calc>2+3</calc> trailing"
        res_b = rt.run_episode(prompt_ids=encode_fn("P"), sampling_params={}, max_turns=3, max_completion_length=512)
        calc_end_b = len(encode_fn("<calc>2+3</calc>"))
        eot_len = len(encode_fn("<|im_end|>"))
        assert res_b["loss_mask"][:calc_end_b] == [1.0] * calc_end_b
        assert res_b["loss_mask"][calc_end_b : calc_end_b + eot_len] == [0.0] * eot_len
        assert seen_turn2[-1] == seen_turn2[-2]
    finally:
        for srv, thr in ((w_srv, w_thr), (harness_srv, h_thr)):
            srv.shutdown()
            srv.server_close()
            thr.join(timeout=5.0)


def test_pause_episodes_timeout_interruption_and_client_status_check(expect_error):
    encode_fn = lambda s: [ord(ch) for ch in s]
    decode_fn = lambda ids: "".join(chr(i) for i in ids)

    harness_srv, _ = agent_harness.start_harness_server("127.0.0.1", 0)
    h_thr = threading.Thread(target=harness_srv.serve_forever, daemon=True)
    h_thr.start()
    harness_url = f"http://127.0.0.1:{harness_srv.server_address[1]}"

    entered_gen = threading.Event()
    release_gen = threading.Event()

    class _SlowW(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length:
                self.rfile.read(length)
            entered_gen.set()
            release_gen.wait(timeout=5.0)
            out_ids = encode_fn("ok")
            raw = json.dumps(
                {
                    "output_ids": out_ids,
                    "meta_info": {"output_token_logprobs": [[-0.1, tid] for tid in out_ids], "weight_version": 0},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    w_srv = ThreadingHTTPServer(("127.0.0.1", 0), _SlowW)
    w_thr = threading.Thread(target=w_srv.serve_forever, daemon=True)
    w_thr.start()
    orch_srv, orch_rt = agent_orchestrator.start_orchestrator_server(
        inference_url=f"http://127.0.0.1:{w_srv.server_address[1]}",
        harness_url=harness_url,
        encode_fn=encode_fn,
        decode_fn=decode_fn,
    )
    o_thr = threading.Thread(target=orch_srv.serve_forever, daemon=True)
    o_thr.start()
    orch_url = f"http://127.0.0.1:{orch_srv.server_address[1]}"

    ep_thr = None
    p_thr = None
    try:
        ep_thr = threading.Thread(
            target=lambda: orch_rt.run_episode(
                prompt_ids=encode_fn("hi"), sampling_params={}, max_turns=1, max_completion_length=16
            ),
            daemon=True,
        )
        ep_thr.start()
        assert entered_gen.wait(timeout=5.0)

        # 1. Timeout returns HTTP 504 with status="timeout".
        with expect_error(RuntimeError, "504"):
            http_client.http_json(f"{orch_url}/pause_episodes", {"timeout_s": 0.05}, method="POST", timeout_s=5.0)

        # 2. Concurrent /resume_episodes interrupts /pause_episodes -> HTTP 409 with status="interrupted".
        pause_exc = {}

        def _call_pause():
            try:
                http_client.http_json(f"{orch_url}/pause_episodes", {"timeout_s": 5.0}, method="POST", timeout_s=5.0)
            except BaseException as exc:  # noqa: BLE001
                pause_exc["err"] = exc

        p_thr = threading.Thread(target=_call_pause, daemon=True)
        p_thr.start()
        time.sleep(0.05)
        http_client.http_json(f"{orch_url}/resume_episodes", {}, method="POST", timeout_s=5.0)
        p_thr.join(timeout=5.0)
        assert "err" in pause_exc and "409" in str(pause_exc["err"])

        release_gen.set()
        ep_thr.join(timeout=5.0)
    finally:
        release_gen.set()
        orch_rt.resume_episodes()
        if ep_thr is not None:
            ep_thr.join(timeout=5.0)
        if p_thr is not None:
            p_thr.join(timeout=5.0)
        for srv, thr in ((orch_srv, o_thr), (w_srv, w_thr), (harness_srv, h_thr)):
            srv.shutdown()
            srv.server_close()
            thr.join(timeout=5.0)

    # 3. HttpRolloutClient checks status == "ok" on HTTP 200 /pause_episodes and still sends /resume_episodes.
    events: List[str] = []

    class _BadStatusH(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length:
                self.rfile.read(length)
            events.append(self.path)
            obj = {"status": "interrupted", "active_generations": 1} if self.path == "/pause_episodes" else {"status": "ok"}
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    bad_srv = ThreadingHTTPServer(("127.0.0.1", 0), _BadStatusH)
    bad_thr = threading.Thread(target=bad_srv.serve_forever, daemon=True)
    bad_thr.start()
    bad_base = f"http://127.0.0.1:{bad_srv.server_address[1]}"
    try:
        client = HttpRolloutClient(
            worker_url=bad_base,
            agent_orchestrator_url=bad_base,
            weight_sender=types.SimpleNamespace(send_weights=lambda *a, **k: None, close=lambda: None),
            num_generations=1,
            max_completion_length=8,
        )
        with expect_error(RuntimeError, "/pause_episodes did not succeed"):
            client.send_weights({}, version=0)
        assert events == ["/pause_episodes", "/resume_episodes"]
    finally:
        bad_srv.shutdown()
        bad_srv.server_close()
        bad_thr.join(timeout=5.0)


def test_orchestrator_vendored_codec_null_logprobs_cli_wiring_and_bounds(expect_error):
    encode_fn = lambda s: [ord(ch) for ch in s]
    decode_fn = lambda ids: "".join(chr(i) for i in ids)

    harness_srv, _ = agent_harness.start_harness_server("127.0.0.1", 0)
    h_thr = threading.Thread(target=harness_srv.serve_forever, daemon=True)
    h_thr.start()
    harness_url = f"http://127.0.0.1:{harness_srv.server_address[1]}"

    seen_payloads: List[dict] = []
    mode = {"lps": [-0.2, None, -0.3]}

    class _OpenAIWorker(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_payloads.append(body)
            if self.path == "/generate":
                resp = {
                    "output_ids": [65, 66, 67],
                    "meta_info": {
                        "output_token_logprobs": [[lp, tid] for lp, tid in zip(mode["lps"], [65, 66, 67])],
                        "weight_version": 3,
                    },
                }
            else:
                resp = {
                    "choices": [
                        {
                            "token_ids": [65, 66, 67],
                            "logprobs": {"token_logprobs": list(mode["lps"])},
                        }
                    ],
                    "nvext": {"engine_data": {"rl": {"weight_version": 3}}},
                }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    w_srv = ThreadingHTTPServer(("127.0.0.1", 0), _OpenAIWorker)
    w_thr = threading.Thread(target=w_srv.serve_forever, daemon=True)
    w_thr.start()
    worker_url = f"http://127.0.0.1:{w_srv.server_address[1]}"

    orch_srv, orch_rt = agent_orchestrator.start_orchestrator_server(
        inference_url=worker_url,
        harness_url=harness_url,
        encode_fn=encode_fn,
        decode_fn=decode_fn,
        protocol="openai",
        model_name="Qwen/Qwen3-0.6B",
    )
    o_thr = threading.Thread(target=orch_srv.serve_forever, daemon=True)
    o_thr.start()
    orch_url = f"http://127.0.0.1:{orch_srv.server_address[1]}"

    try:
        # 1. OpenAI protocol wiring: model_name, stop, stop_token_ids, forced n=1, and null logprob -> (0.0, mask=0.0).
        res = http_client.http_json(
            f"{orch_url}/v1/rollout/episode",
            {
                "input_ids": [65],
                "sampling_params": {"n": 4, "stop": ["END"], "stop_token_ids": [151645]},
                "max_turns": 2,
                "max_completion_length": 16,
            },
            method="POST",
        )
        assert seen_payloads[-1]["model"] == "Qwen/Qwen3-0.6B"
        assert seen_payloads[-1]["n"] == 1
        assert seen_payloads[-1]["stop"] == ["END"]
        assert seen_payloads[-1]["stop_token_ids"] == [151645]
        assert res["logprobs"] == [-0.2, 0.0, -0.3]
        assert res["loss_mask"] == [1.0, 0.0, 1.0]
        assert res["weight_version"] == 3

        # 2. SGLang /generate null logprob -> (0.0, mask=0.0) and bool logprob rejected.
        ids, lps, ver, mask = agent_orchestrator._generate_tokens(
            worker_url, [65], {"max_new_tokens": 8}, protocol="sglang"
        )
        assert (ids, lps, ver, mask) == ([65, 66, 67], [-0.2, 0.0, -0.3], 3, [1.0, 0.0, 1.0])

        mode["lps"] = [-0.2, True, -0.3]
        with expect_error(RuntimeError, "invalid logprob"):
            agent_orchestrator._generate_tokens(worker_url, [65], {"max_new_tokens": 8}, protocol="openai")
        with expect_error(RuntimeError, "invalid logprob"):
            agent_orchestrator._generate_tokens(worker_url, [65], {"max_new_tokens": 8}, protocol="sglang")

        # 3. Direct HTTP bounds checks: max_turns=0 and max_completion_length=0 return HTTP 400.
        with expect_error(RuntimeError, "400"):
            http_client.http_json(
                f"{orch_url}/v1/rollout/episode",
                {"input_ids": [65], "max_turns": 0, "max_completion_length": 16},
                method="POST",
            )
        with expect_error(RuntimeError, "400"):
            http_client.http_json(
                f"{orch_url}/v1/rollout/episode",
                {"input_ids": [65], "max_turns": 2, "max_completion_length": 0},
                method="POST",
            )
    finally:
        for srv, thr in ((orch_srv, o_thr), (w_srv, w_thr), (harness_srv, h_thr)):
            srv.shutdown()
            srv.server_close()
            thr.join(timeout=5.0)


def test_env_reward_close_session_custom_weight_sync_and_optional_reward_funcs(tmp_path, expect_error):
    """Covers session-termination reward scoring, last_batch_rewards hygiene, custom WeightSyncClient, and empty reward_funcs."""
    import numpy as np
    from ttml.trainers.grpo_trainer.grpo_trainer import RolloutBatch
    from ttml.trainers.grpo_trainer.rollout_batch_source import score_rollout

    encode_fn = lambda s: [ord(ch) for ch in s]
    decode_fn = lambda ids: "".join(chr(i) for i in ids)

    # 1. Reward-producing harness that scores every episode at DELETE /v1/sessions/{sid}
    #    (1.0 if calculator tool was called, 0.0 if 0 tool calls).
    session_steps: dict[str, int] = {}

    class _ScoringHarness(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _reply(self, code: int, obj):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length:
                self.rfile.read(length)
            if self.path == "/v1/sessions":
                sid = f"s{len(session_steps) + 1}"
                session_steps[sid] = 0
                self._reply(201, {"session_id": sid, "env_id": "calc", "produces_reward": True, "tools": []})
                return
            parts = [p for p in self.path.split("/") if p]
            if len(parts) == 4 and parts[3] == "step":
                sid = parts[2]
                session_steps[sid] = session_steps.get(sid, 0) + 1
                self._reply(200, {"session_id": sid, "step_index": 1, "observation": "4", "done": True, "reward": None})
                return
            self._reply(404, {"error": self.path})

        def do_DELETE(self):
            sid = self.path.rsplit("/", 1)[-1]
            steps = session_steps.pop(sid, 0)
            self._reply(200, {"status": "closed", "session_id": sid, "steps": steps, "reward": 1.0 if steps > 0 else 0.0})

    h_srv = ThreadingHTTPServer(("127.0.0.1", 0), _ScoringHarness)
    h_thr = threading.Thread(target=h_srv.serve_forever, daemon=True)
    h_thr.start()

    call_idx = {"n": 0}
    lock = threading.Lock()

    class _MixedToolWorker(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length:
                self.rfile.read(length)
            with lock:
                call_idx["n"] += 1
                cur = call_idx["n"]
            text = "<calc>2+2</calc>" if cur == 1 else "direct answer"
            out_ids = encode_fn(text)
            raw = json.dumps(
                {
                    "output_ids": out_ids,
                    "meta_info": {"output_token_logprobs": [[-0.1, tid] for tid in out_ids], "weight_version": 0},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    w_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MixedToolWorker)
    w_thr = threading.Thread(target=w_srv.serve_forever, daemon=True)
    w_thr.start()

    orch_srv, _ = agent_orchestrator.start_orchestrator_server(
        inference_url=f"http://127.0.0.1:{w_srv.server_address[1]}",
        harness_url=f"http://127.0.0.1:{h_srv.server_address[1]}",
        encode_fn=encode_fn,
        decode_fn=decode_fn,
    )
    o_thr = threading.Thread(target=orch_srv.serve_forever, daemon=True)
    o_thr.start()
    orch_url = f"http://127.0.0.1:{orch_srv.server_address[1]}"

    try:
        client = HttpRolloutClient(
            worker_url=f"http://127.0.0.1:{w_srv.server_address[1]}",
            agent_orchestrator_url=orch_url,
            num_generations=2,
            max_completion_length=64,
            max_workers=1,
        )
        client.remote_generate([encode_fn("2+2?")], check_version_match=True)
        assert client.last_batch_rewards is not None
        assert sorted(client.last_batch_rewards.tolist()) == [0.0, 1.0]
    finally:
        for srv, thr in ((orch_srv, o_thr), (w_srv, w_thr), (h_srv, h_thr)):
            srv.shutdown()
            srv.server_close()
            thr.join(timeout=5.0)

    # 2. Custom WeightSyncClient still brackets send_weights with /pause_episodes & /resume_episodes,
    #    and last_batch_rewards is cleared on entry / failure + rejects non-finite env_reward.
    events: List[str] = []
    ep_mode = {"reward": 1.0, "ver": 0}

    class _OrchMock(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length:
                self.rfile.read(length)
            events.append(self.path)
            if self.path == "/v1/rollout/episode":
                if ep_mode["reward"] == "nan":
                    raw = (
                        b'{"output_ids": [1], "logprobs": [-0.1], "loss_mask": [1.0], '
                        b'"weight_version": 0, "env_reward": NaN}'
                    )
                else:
                    raw = json.dumps(
                        {
                            "output_ids": [1],
                            "logprobs": [-0.1],
                            "loss_mask": [1.0],
                            "weight_version": ep_mode["ver"],
                            "env_reward": ep_mode["reward"],
                        }
                    ).encode("utf-8")
            else:
                raw = json.dumps({"status": "ok"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    m_srv = ThreadingHTTPServer(("127.0.0.1", 0), _OrchMock)
    m_thr = threading.Thread(target=m_srv.serve_forever, daemon=True)
    m_thr.start()
    m_base = f"http://127.0.0.1:{m_srv.server_address[1]}"
    try:
        class _CustomWeightSync:
            def send_weights(self, hf_dict, *, version):
                events.append(f"custom_send:{version}")
                return version

            def close(self):
                pass

        c = HttpRolloutClient(
            worker_url=m_base,
            agent_orchestrator_url=m_base,
            weight_sync=_CustomWeightSync(),
            num_generations=1,
            max_completion_length=8,
        )
        c.send_weights({}, version=0)
        assert events == ["/pause_episodes", "custom_send:0", "/resume_episodes"]

        # Populate last_batch_rewards, then verify a subsequent failing call clears stale rewards.
        c.remote_generate([[1]])
        assert c.last_batch_rewards is not None and c.last_batch_rewards.tolist() == [1.0]

        ep_mode["ver"] = 99  # mismatches committed version 0
        with expect_error(RuntimeError, "expected 0"):
            c.remote_generate([[1]])
        assert c.last_batch_rewards is None

        ep_mode["ver"] = 0
        ep_mode["reward"] = "nan"
        with expect_error(RuntimeError, "non-finite env_reward"):
            c.remote_generate([[1]])
        assert c.last_batch_rewards is None
    finally:
        m_srv.shutdown()
        m_srv.server_close()
        m_thr.join(timeout=5.0)

    # 3. GRPOTrainer._init_rewards allows empty/omitted reward_funcs when agent_orchestrator_url is configured,
    #    while still rejecting empty reward_funcs otherwise; score_rollout guards rewards=None + reward_funcs=[].
    ws_cfg = {"type": "disaggregated", "transfer_url": "http://127.0.0.1:9000", "weight_table_path": str(tmp_path / "wt.pb")}

    class _MinTrainer(GRPOTrainer):
        def __init__(self, orch_url):
            self.config = GRPOConfig(
                epsilon=0.2,
                per_device_train_batch_size=1,
                num_generations=2,
                max_completion_length=8,
                num_iterations=1,
                gradient_accumulation_steps=1,
                logging_steps=1,
                output_dir=str(tmp_path),
                checkpointing=False,
                checkpoint_interval=10,
                prompts_to_train=1,
                temperature=1.0,
                warmup_steps=0,
                rollout_backend="http_remote_sync",
                http_rollout=HttpRolloutConfig(
                    worker_url="http://127.0.0.1:8000",
                    weight_sync=ws_cfg,
                    agent_orchestrator_url=orch_url,
                ),
            )

    t_with_orch = _MinTrainer("http://127.0.0.1:30500")
    t_with_orch._init_rewards(None, None)
    assert t_with_orch.reward_funcs == []
    t_with_orch._init_rewards(None, [])
    assert t_with_orch.reward_funcs == []

    t_no_orch = _MinTrainer(None)
    with expect_error(ValueError, "pass exactly one"):
        t_no_orch._init_rewards(None, None)
    with expect_error(ValueError, "non-empty list"):
        t_no_orch._init_rewards(None, [])

    rb_no_rw = RolloutBatch(
        weight_version=0,
        prompts=[[1]],
        completions=[[2]],
        logprobs=np.zeros((1, 4), dtype=np.float32),
    )
    with expect_error(RuntimeError, "no host reward_funcs configured"):
        score_rollout(
            rb_no_rw,
            [[1]],
            {},
            tokenizer=types.SimpleNamespace(decode=lambda ids, **kw: "x"),
            reward_funcs=[],
            num_generations=1,
            generation_time_s=0.0,
        )
