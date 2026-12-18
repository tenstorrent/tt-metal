# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 decode via the real TT-DGen prefill scheduler, on a single 8x4 Galaxy.

Set DGEN_PYTHON to a Python 3.12+ interpreter with TT-DGen's device tt_engine binding
installed, or also set DGEN_ROOT to its source checkout with the binding built in place.
Run this item through scripts/run_safe_pytest.sh under mpirun -np 1.
"""

import json
import os
import socket
import subprocess
from contextlib import contextmanager
from pathlib import Path

import pytest

import ttnn
from models.demos.deepseek_v3_d_p.tests.glm54.generation import GreedyChat
from models.demos.deepseek_v3_d_p.tests.glm54.test_glm54_migration import _mesh, _model, _taps
from models.demos.deepseek_v3_d_p.tests.glm54.test_glm54_stage_device import CHUNK, SEQ

BLOCK = 64


@contextmanager
def _scheduler(config):
    # TT-DGen and tt-metal have different Python ABIs. Only admissions and engine events
    # cross this socket. Tokens go to the runner over H2D and layer completions over D2H.
    env = dict(os.environ)
    root = env.get("DGEN_ROOT")
    env["PYTHONPATH"] = str(Path(root) / "bindings/python") if root else ""
    parent, child = socket.socketpair()
    parent.settimeout(130)
    with parent, child, parent.makefile("r") as events:
        cmd = [
            env["DGEN_PYTHON"],
            str(Path(__file__).with_name("dgen_prefill.py")),
            str(child.fileno()),
            json.dumps(config),
        ]
        with subprocess.Popen(cmd, env=env, pass_fds=(child.fileno(),)) as proc:
            child.close()
            try:
                yield parent, events
            finally:
                parent.shutdown(socket.SHUT_WR)
                proc.wait(timeout=30)
        assert proc.returncode == 0


@_mesh
@pytest.mark.timeout(0)
@pytest.mark.skipif(not os.getenv("DGEN_PYTHON"), reason="requires TT-DGen device bindings")
def test_glm54_serving(mesh_device, device_params, monkeypatch) -> None:
    _run(mesh_device, monkeypatch, _questions, BLOCK)


@_mesh
@pytest.mark.timeout(0)
@pytest.mark.skipif(not os.getenv("GLM54_SERVER_DIR"), reason="opt-in resident chat worker")
def test_glm54_chat_server(mesh_device, device_params, monkeypatch) -> None:
    from models.demos.deepseek_v3_d_p.tests.glm54.chat_worker import requests

    # A longer conversation can rewind past the 128 rows retained in the window.
    # Disable prefix indexing for arbitrary prompts and replay the complete input.
    _run(mesh_device, monkeypatch, requests, 0)


def _questions(chat):
    # A 64-token match and a growing tail all fit in 128 rows. Rewinding after the
    # window wraps would require a snapshot at the matched boundary.
    background = (
        "The workshop opens at nine each morning. A wooden shelf by the door holds spare brushes, "
        "folded cloths, and a roll of masking tape. After each session, everyone rinses the brushes "
        "and leaves them to dry on a clean rack.\n\n"
    )
    questions = [
        (country, answer, chat.prompt(country, context))
        for context in ("", background)
        for country, answer in (("France", "Paris"), ("Italy", "Rome"))
    ]
    assert [len(ids) for _, _, ids in questions] == [20, 20, 68, 68]
    assert questions[2][2][BLOCK:] == questions[3][2][BLOCK:]
    assert questions[2][2][BLOCK - 1] != questions[3][2][BLOCK - 1]

    for country, answer, prompt in questions:
        generated = []
        while len(generated) < 16:
            expected = BLOCK if generated and len(prompt) > BLOCK else 0
            token = yield prompt + generated, expected
            generated.append(token)
            if chat.complete(generated):
                break
        text = chat.tokenizer.decode(generated)
        print(f"TT-DGen {country} prompt={len(prompt)} answer={text!r}", flush=True)
        assert [name for name in ("Paris", "Rome") if name in text] == [answer], text


def _run(mesh_device, monkeypatch, requests, block):
    service = f"glm54_serve_{os.getpid()}"
    adapter, config, params = _model(mesh_device, monkeypatch)
    for key, value in {
        "PREFILL_MODEL": adapter.name,
        "PREFILL_USE_TRACE": 1,
        "PREFILL_LAYER_ACK_D2H": 1,
        "PREFILL_CHUNK_SIZE": CHUNK,
        "PREFILL_NUM_USERS": params.num_users,
        "PREFILL_H2D_SERVICE_ID": service,
        "PREFILL_LAYER_COMPLETION_RING": f"/{service}_layers",
        "PREFILL_ENABLE_MIGRATION": 0,
    }.items():
        monkeypatch.setenv(key, str(value))
    from models.demos.common.prefill.runners import prefill_runner as runner

    assert runner.ADAPTER.name == adapter.name and runner.USE_TRACE and runner.CHUNK_SIZE == CHUNK
    assert runner.MAX_SEQ_LEN == SEQ and runner.NUM_USERS == params.num_users
    if not ttnn.distributed_context_is_initialized():
        ttnn.init_distributed_context()
    assert int(ttnn.distributed_context_get_size()) == 1
    chat = GreedyChat(config.rms_norm_eps)
    mesh_device.enable_program_cache()
    rt = adapter.build_runtime(mesh_device=mesh_device, hf_config=config, params=params)
    caches = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=config, params=params)
    outputs = _taps(rt, caches, monkeypatch)
    rt.compile(caches)
    loop = runner.run_request_loop
    forward = rt.prefill_chunk
    engine = dict(
        service=service,
        acks=runner.scheduler_shm_name(service),
        sp=mesh_device.shape[0],
        chunk=CHUNK,
        block=block,
        slots=params.num_users,
        max_seq=SEQ,
    )

    def serve(*args, **kwargs):
        with _scheduler(engine) as (channel, events):
            prompts = requests(chat)

            def admit(ids, expected):
                # Submit all tokens. TT-DGen chooses both slot and start.
                channel.sendall((json.dumps(ids) + "\n").encode())
                kind, rid, slot, resident, reused = json.loads(events.readline())
                assert kind == "ADMITTED" and resident == reused == expected, (kind, rid, slot, resident, reused)
                return rid, slot, resident, len(ids)

            pending = admit(*next(prompts))

            def step(*a, **kw):
                nonlocal pending
                out = forward(*a, **kw)
                rid, slot, resident, length = pending
                observed = (kw["slot_id"], kw["actual_start"], kw["actual_end"])
                assert observed == (slot, resident, length), (pending, observed)
                token = chat.next_token(mesh_device, outputs["hidden"], resident, length)
                done = json.loads(events.readline())
                assert done[:4] == ["PREFILL_DONE", rid, slot, length], done
                if block:
                    print(
                        f"TT-DGen request={rid} slot={slot} prompt={length} reused={resident} runner=[{resident},{length}) next={token}",
                        flush=True,
                    )
                try:
                    pending = admit(*prompts.send(token))
                except StopIteration:
                    pending = None
                    runner._shutdown = True
                return out

            monkeypatch.setattr(rt, "prefill_chunk", step)
            try:
                result = loop(*args, **kwargs)
                assert pending is None
                return result
            finally:
                prompts.close()

    monkeypatch.setattr(runner, "run_request_loop", serve)
    monkeypatch.setattr(runner, "_shutdown", False)
    try:
        runner._serve_then_release(rt, caches, mesh_device, config, runner.StageLayout.single_host(1), 0, True)
    finally:
        rt.model.release_sub_device_managers()
