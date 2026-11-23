# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""`vllm serve` end to end on the host with the Hy4 plugin class (serve_vllm_host.sh: the plugin's worker opens the
MOCK Galaxy with the Hy4 kernel build's ttnn, the class runs a stand-in model; the device nodes are hidden from the
whole process tree), held against decode_server.py on the same stand-in: the same prompts must give the same token
ids. The real vLLM engine, scheduler, tokenizer, chat template and hy_v4 reasoning parser are in the loop; no device.
Runs only with HY4_VLLM_SERVE=1 (it needs the MiMo tree's environment for vLLM; about a minute).
HY4_VLLM_SERVE_HOST=1 adds the torch reference on 2 layers of the checkpoint behind vllm serve (minutes, 8 threads)."""

import json
import os
import signal
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from models.experimental.hy4_preview.fused.serve.scripted_model import ScriptedChatModel
from models.experimental.hy4_preview.fused.serve.tests.serving import MODEL_DIR, Running

pytestmark = pytest.mark.skipif(
    os.environ.get("HY4_VLLM_SERVE") != "1", reason="set HY4_VLLM_SERVE=1 (starts vllm serve on the mock)"
)
LAUNCH = Path(__file__).resolve().parents[1] / "serve_vllm_host.sh"
EOS = 120025
Q = "Which planet is the largest?\n\nA) Mars\nB) Jupiter\nC) Venus\nD) Mercury"
USER = [{"role": "user", "content": Q}]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Vllm:
    def __init__(self, kind, tmp, ready_s=600, **env):
        self.port, self.log_path = free_port(), Path(tmp) / f"vllm_{kind}.log"
        e = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON") and k != "HY4_DEVICE_HIDDEN"}
        e.update(
            HTTPS_PROXY="http://127.0.0.1:9", HTTP_PROXY="http://127.0.0.1:9", NO_PROXY="127.0.0.1,localhost", **env
        )
        self.proc = subprocess.Popen(
            [str(LAUNCH), kind, str(self.port)], stdout=open(self.log_path, "w"), stderr=subprocess.STDOUT, env=e
        )
        self.client = httpx.Client(base_url=f"http://127.0.0.1:{self.port}", timeout=1800.0, trust_env=False)
        deadline = time.time() + ready_s
        while True:
            assert self.proc.poll() is None, "vllm serve ended:\n" + self.log()[-4000:]
            assert time.time() < deadline, "vllm serve not healthy in time:\n" + self.log()[-4000:]
            try:
                if self.client.get("/health", timeout=2).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            time.sleep(1)

    def log(self):
        return self.log_path.read_text(errors="replace")

    def stop(self):
        """SIGTERM to the API server (the pid a user has); returns the log written from then on."""
        before = len(self.log())
        self.client.close()
        self.proc.send_signal(signal.SIGTERM)
        self.proc.wait(300)
        return self.log()[before:]

    def chat(self, messages, **kw):
        r = self.client.post("/v1/chat/completions", json={"model": "tencent/Hy4-preview", "messages": messages, **kw})
        assert r.status_code == 200, r.text
        return r.json()

    def stream(self, body):
        chunks = []
        with self.client.stream(
            "POST", "/v1/chat/completions", json={"model": "tencent/Hy4-preview", **body, "stream": True}
        ) as r:
            assert r.status_code == 200, r.read()
            for line in r.iter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    chunks.append(json.loads(line[6:]))
        return chunks


@pytest.fixture(scope="module")
def vllm(tmp_path_factory):
    v = Vllm("scripted", tmp_path_factory.mktemp("vllm"))
    yield v
    if v.proc.poll() is None:
        v.stop()


@pytest.fixture(scope="module")
def ours():
    with Running(lambda: ScriptedChatModel(MODEL_DIR, rows=8, max_positions=16384)) as s:
        yield s


def ids_of(d):
    """(prompt ids, generated ids without a closing EOS) of a response with return_token_ids."""
    ids = d["choices"][0]["token_ids"]
    return d["prompt_token_ids"], ids[:-1] if ids and ids[-1] == EOS else ids


def same_answer(vllm, ours, messages, **kw):
    a = vllm.chat(messages, temperature=0, return_token_ids=True, **kw)
    b = ours.chat(messages, temperature=0, return_token_ids=True, **kw).json()
    assert ids_of(a) == ids_of(b)  # the template's ids in, the model's ids out
    ma, mb = a["choices"][0]["message"], b["choices"][0]["message"]
    assert (ma["content"], ma.get("reasoning") or "") == (mb["content"], mb.get("reasoning") or "")
    assert a["choices"][0]["finish_reason"] == b["choices"][0]["finish_reason"]
    ua, ub = a["usage"], b["usage"]
    assert (ua["prompt_tokens"], ua["completion_tokens"]) == (ub["prompt_tokens"], ub["completion_tokens"])
    assert (ua.get("completion_tokens_details") or {}).get("reasoning_tokens") == ub["completion_tokens_details"][
        "reasoning_tokens"
    ]
    return a


def test_engine_started_on_the_mock_with_the_models_mesh(vllm):
    log = vllm.log()
    assert "Currently using mock cluster descriptor" in log
    assert (
        "Attempting to open mesh device with grid shape (8, 4)" in log
        and "multidevice with 32 devices and grid (8, 4) is created" in log
    )
    assert (
        "Setting fabric config: {'config': FabricConfig.FABRIC_2D_TORUS_XY, 'reliability_mode': FabricReliabilityMode.RELAXED_INIT, 'router_config'"
        in log
    )
    assert "TTModelRunner: trace_mode=decode_only, sample_on_device_mode=decode_only" in log
    assert "Using TTLaneCoordinator with 1 in-process TT lanes" in log
    built = [line for line in log.splitlines() if "HYV4ForCausalLM built in" in line]
    assert len(built) == 1 and "thread MainThread (the main thread)" in built[0] and built[0].startswith("(EngineCore")
    m = vllm.client.get("/v1/models").json()["data"][0]
    assert m["id"] == "tencent/Hy4-preview" and m["max_model_len"] == 16384


def test_chat_greedy_is_decode_servers_answer(vllm, ours):
    a = same_answer(vllm, ours, USER)
    c = a["choices"][0]
    assert c["finish_reason"] == "stop" and c["token_ids"][-1] == EOS  # stopped at EOS (vLLM lists it, ours counts it)
    assert c["message"]["content"].startswith("The scripted model picks") and c["message"]["reasoning"].startswith(
        "Scripted reasoning"
    )
    assert (
        "</think" not in c["message"]["content"] + c["message"]["reasoning"]
    )  # the hy_v4 parser split at the think end
    # thinking off, by either spelling the template accepts
    b = same_answer(vllm, ours, USER, chat_template_kwargs={"reasoning_effort": "no_think"})
    assert (
        not b["choices"][0]["message"].get("reasoning")
        and b["choices"][0]["message"]["content"] == c["message"]["content"]
    )
    # a system message and an earlier turn
    turns = [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "First?"},
             {"role": "assistant", "content": "First answer."}, {"role": "user", "content": Q}]  # fmt: skip
    same_answer(vllm, ours, turns)


def test_max_tokens(vllm, ours):
    a = same_answer(vllm, ours, USER, max_tokens=5)
    c = a["choices"][0]
    assert c["finish_reason"] == "length" and len(c["token_ids"]) == 5 and c["message"]["content"] is None
    full = ids_of(vllm.chat(USER, temperature=0, return_token_ids=True))[1]
    assert c["token_ids"] == full[:5]
    b = same_answer(vllm, ours, USER, max_completion_tokens=len(full) - 2)
    assert b["choices"][0]["finish_reason"] == "length" and b["choices"][0]["token_ids"] == full[:-2]


def test_streamed(vllm, ours):
    whole = vllm.chat(USER, temperature=0)["choices"][0]["message"]
    chunks = vllm.stream({"messages": USER, "temperature": 0, "stream_options": {"include_usage": True}})
    deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
    reasoning = "".join(d.get("reasoning") or "" for d in deltas)
    content = "".join(d.get("content") or "" for d in deltas)
    assert (reasoning, content) == (whole["reasoning"], whole["content"])
    assert [c["choices"][0]["finish_reason"] for c in chunks if c["choices"]][-1] == "stop"
    usage = [c["usage"] for c in chunks if c.get("usage")][-1]
    theirs = ours.chat(USER, temperature=0).json()["usage"]
    assert (usage["prompt_tokens"], usage["completion_tokens"]) == (
        theirs["prompt_tokens"],
        theirs["completion_tokens"],
    )
    # and it is what decode_server.py streams
    mine, done, _ = ours.stream("/v1/chat/completions", {"messages": USER})
    assert done and "".join(c["choices"][0]["delta"].get("content", "") for c in mine if c["choices"]) == content


def test_requests_at_once_more_than_rows(vllm, ours):
    """20 different questions at once on 8 rows (the plugin's scheduler queues the rest; a queued request's prefill
    runs between the others' decode steps): each answer is decode_server's for that question."""
    questions = [f"Question {i}: which option?\n\nA) a{i}\nB) b{i}\nC) c{i}\nD) d{i}" for i in range(20)]

    def ask(server, i):
        messages = [{"role": "user", "content": questions[i]}]
        if server is vllm:
            return ids_of(vllm.chat(messages, temperature=0, return_token_ids=True))
        return ids_of(ours.chat(messages, temperature=0, return_token_ids=True).json())

    with ThreadPoolExecutor(20) as pool:
        got = list(pool.map(lambda i: ask(vllm, i), range(20)))
        want = list(pool.map(lambda i: ask(ours, i), range(20)))
    assert got == want
    assert len({tuple(g[1]) for g in got}) > 3  # not one answer for all
    log = vllm.log()
    assert "first decode pass in" in log and "(the main thread)" in log.split("first decode pass in")[1].splitlines()[0]


def test_a_sampled_request_goes_through_host_logits(vllm, ours):
    """temperature 0.5 (what the GPQA task sends): the plugin samples on the host from the class's logits. The
    scripted logits are 10 for the reply's token, 9 for the id after it, 0 elsewhere: at T = 0.5 a token is the
    reply's with p = 0.88 and its neighbour with p = 0.12, so sampled ids differ from the greedy ones by 0 or 1."""
    greedy = ids_of(vllm.chat(USER, temperature=0, return_token_ids=True))[1]
    off = 0
    for seed in range(6):
        d = vllm.chat(USER, temperature=0.5, seed=seed, max_tokens=len(greedy), return_token_ids=True)
        got = d["choices"][0]["token_ids"]
        assert len(got) == len(greedy) and all(g - w in (0, 1) for g, w in zip(got, greedy)), (got, greedy)
        off += sum(g != w for g, w in zip(got, greedy))
    n = 6 * len(greedy)
    assert 0.04 * n < off < 0.25 * n, (off, n)  # 0.119 expected
    assert "first pass with logits for the host sampler" in vllm.log()
    # the same seed draws the same text; no temperature in the request = the checkpoint's generation_config (0.9)
    a = vllm.chat(USER, temperature=0.5, seed=3, max_tokens=20, return_token_ids=True)["choices"][0]["token_ids"]
    assert (
        a == vllm.chat(USER, temperature=0.5, seed=3, max_tokens=20, return_token_ids=True)["choices"][0]["token_ids"]
    )
    print(f"\n  sampled at 0.5: {off} of {n} ids are the runner-up (expected {0.119 * n:.0f})")


def test_completions_and_logprobs(vllm, ours):
    body = {
        "model": "tencent/Hy4-preview",
        "prompt": "The capital of France is",
        "max_tokens": 9,
        "temperature": 0,
        "return_token_ids": True,
    }
    a = vllm.client.post("/v1/completions", json=body).json()
    b = ours.client.post("/v1/completions", json=body).json()
    assert (
        a["choices"][0]["token_ids"] == b["choices"][0]["token_ids"]
        and a["choices"][0]["prompt_token_ids"] == b["prompt_token_ids"]
    )
    assert a["choices"][0]["text"] == b["choices"][0]["text"]
    # what decode_server.py refuses, vLLM serves from the class's logits: logprobs
    d = vllm.chat(USER, temperature=0, max_tokens=4, logprobs=True, top_logprobs=2)
    lp = d["choices"][0]["logprobs"]["content"]
    assert len(lp) == 4 and all(len(t["top_logprobs"]) == 2 for t in lp)
    assert all(
        abs(t["top_logprobs"][0]["logprob"] - t["top_logprobs"][1]["logprob"] - 1.0) < 1e-3 for t in lp
    )  # 10 against 9


def test_stop_is_clean(vllm):
    """Last in the file: SIGTERM to the API server. With --shutdown-timeout > 0 the engine process is not
    force-killed: it leaves its loop, the class releases the model, the worker closes the mesh, in the engine's
    main thread."""
    tail = vllm.stop()
    assert vllm.proc.returncode == 0
    assert "force killing" not in tail and "mode=drain" in tail
    assert "EngineCore: exiting busy loop" in tail and "HYV4ForCausalLM released in" in tail
    released = tail.split("HYV4ForCausalLM released in")[1].splitlines()[0]
    assert "thread MainThread (the main thread)" in released
    assert (
        tail.index("HYV4ForCausalLM released in")
        < tail.index("Closing user mode device drivers")
        < tail.index("Cluster destructor completed")
    )


@pytest.mark.skipif(
    os.environ.get("HY4_VLLM_SERVE_HOST") != "1",
    reason="set HY4_VLLM_SERVE_HOST=1 (the torch reference behind vllm serve: minutes)",
)
def test_vllm_serve_on_the_torch_reference(tmp_path):
    """vllm serve with the class over HostDecodeModel (2 layers of the real checkpoint, 8 threads): three requests
    at once (chat with reasoning, chat no_think, a raw completion), greedy. After the server is stopped the same
    process-independent check as for decode_server.py: the ids are the reference's own greedy generation
    (reference_generate: the whole sequence run again for every token) for the prompt ids vLLM reports."""
    new = 8
    v = Vllm("host", tmp_path, ready_s=900)
    try:
        bodies = {
            "chat": ("/v1/chat/completions", {"messages": [{"role": "user", "content": "What is the capital of France?"}]}),
            "no_think": ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Name one noble gas."}],
                                                    "chat_template_kwargs": {"reasoning_effort": "no_think"}}),
            "completion": ("/v1/completions", {"prompt": "The three primary colours are red,"}),
        }  # fmt: skip

        def ask(name):
            path, body = bodies[name]
            r = v.client.post(
                path,
                json={
                    "model": "tencent/Hy4-preview",
                    **body,
                    "temperature": 0,
                    "max_tokens": new,
                    "return_token_ids": True,
                },
            )
            assert r.status_code == 200, r.text
            d = r.json()
            c = d["choices"][0]
            return d.get("prompt_token_ids") or c["prompt_token_ids"], c["token_ids"], c["finish_reason"]

        t0 = time.time()
        with ThreadPoolExecutor(3) as pool:
            got = dict(zip(bodies, pool.map(ask, bodies)))
        served_s = time.time() - t0
        log = v.log()
        assert "model=host" in log and "HYV4ForCausalLM built in" in log
    finally:
        tail = v.stop()
    assert "force killing" not in tail and "Cluster destructor completed" in tail
    from models.experimental.hy4_preview.fused.serve.host_model import HostDecodeModel

    ref = HostDecodeModel(layers=int(os.environ.get("HY4_HOST_LAYERS", "2")), rows=1, threads=8)
    for name, (prompt_ids, ids, finish) in got.items():
        want = ref.reference_generate(prompt_ids, new, eos_id=EOS)
        assert ids == want, name
        assert finish == ("stop" if want[-1] == EOS else "length")
        print(
            f"\n  {name}: prompt {len(prompt_ids)} tokens, {len(ids)} ids from vllm serve equal the reference's greedy generation"
        )
    print(f"  (served in {served_s:.0f} s)")


def test_device_sampling_for_the_prefill_too(tmp_path, ours):
    """sample_on_device_mode "all" instead of MiMo's "decode_only": a greedy request then never asks the class for
    logits (the prefill's token is the model's id as well), which on the device saves the logits read per request;
    a sampled request still goes to the host sampler."""
    config = '{"tt": {"trace_mode": "decode_only", "sample_on_device_mode": "all", "trace_region_size": 67108864, "l1_small_size": 32768, "dispatch_core_axis": "col"}}'
    v = Vllm("scripted", tmp_path, HY4_TT_CONFIG=config)
    try:
        assert "sample_on_device_mode=all" in v.log()
        for messages in (USER, [{"role": "user", "content": "Another question?\n\nA) 1\nB) 2\nC) 3\nD) 4"}]):
            same_answer(v, ours, messages)
        assert "first decode pass in" in v.log() and "first pass with logits" not in v.log()
        greedy = ids_of(v.chat(USER, temperature=0, return_token_ids=True))[1]
        got = v.chat(USER, temperature=0.5, seed=1, max_tokens=len(greedy), return_token_ids=True)["choices"][0][
            "token_ids"
        ]
        assert all(g - w in (0, 1) for g, w in zip(got, greedy)) and "first pass with logits" in v.log()
    finally:
        tail = v.stop()
    assert "force killing" not in tail and "Cluster destructor completed" in tail
