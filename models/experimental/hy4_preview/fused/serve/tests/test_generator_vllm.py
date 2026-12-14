# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The vLLM plugin model class (generator_vllm.py) called the way the plugin's documentation says it calls a model
class (docs/MODEL_SETUP.md, MODEL_EXECUTION.md, MODEL_LIFECYCLE.md, DECODE_RELOAD_CONTRACT.md of vllm_tt_plugin),
over the scripted model with the extended interface. No vllm, no plugin, no device in this file: the plugin's own
runner code drives the class in test_generator_vllm_plugin.py. HY4_HOST_MODEL=1 adds the torch reference on the
first layers of the checkpoint."""

import json
import os

import numpy as np
import pytest
import torch

from models.experimental.hy4_preview.fused.serve import generator_vllm
from models.experimental.hy4_preview.fused.serve.generator_vllm import HYV4ForCausalLM
from models.experimental.hy4_preview.fused.serve.scripted_model import hash_token

V = 1000
MESH = object()  # what the plugin hands over; the class must pass it on and never look inside


def build(monkeypatch, rows=8, max_batch_size=8, max_seq_len=4096, **model_args):
    monkeypatch.setenv(
        generator_vllm.MODEL_ENV, "models.experimental.hy4_preview.fused.serve.scripted_model:ScriptedModel.on_mesh"
    )
    monkeypatch.setenv(generator_vllm.MODEL_ARGS_ENV, json.dumps({"rows": rows, "record": True, **model_args}))
    return HYV4ForCausalLM.initialize_vllm_model(
        hf_config=None,
        mesh_device=MESH,
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
        tt_data_parallel=1,
        optimizations=None,
    )


def prompt(seed, n):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, V, (n,), generator=g).tolist()


def padded(prompts):
    t = torch.zeros(len(prompts), max(map(len, prompts)), dtype=torch.int64)
    for i, p in enumerate(prompts):
        t[i, : len(p)] = torch.tensor(p)
    return t


def prefill(m, prompts, slots, **kw):
    return m.prefill_forward(
        tokens=padded(prompts), start_pos=np.zeros(len(prompts), dtype=np.int64), prompt_lens=np.array([len(p) for p in prompts]),
        page_table=torch.zeros(len(prompts), 4, dtype=torch.int32), kv_cache=m.allocate_kv_cache((8, 1, 64, 64), torch.float32, 78),
        enable_trace=False, empty_slots=slots, **kw,
    )  # fmt: skip


def decode(m, feed, device=True, B=8, **kw):
    """feed: {slot: (token, position)}; the other slots idle."""
    tokens, start = torch.zeros(B, 1, dtype=torch.int64), torch.full((B,), -1, dtype=torch.int64)
    for slot, (token, position) in feed.items():
        tokens[slot, 0], start[slot] = token, position
    flags = dict(reload_inputs=True, reload_page_table=False, reload_sampling_params=False, reset_sampling_state=False)
    return m.decode_forward(
        tokens=tokens, start_pos=start, page_table=torch.zeros(B, 4, dtype=torch.int32), kv_cache=None, enable_trace=True,
        read_from_device=True, **({"sampling_params": object()} if device else {}), **{**flags, **kw},
    )  # fmt: skip


def test_built_on_the_plugins_mesh(monkeypatch):
    m = build(monkeypatch, max_seq_len=2048)
    assert m.model.mesh is MESH and m.model.max_positions == 2048 and m.rows == 8
    caps = HYV4ForCausalLM.model_capabilities
    assert m.model_capabilities == caps and m.decode_input_update_contract == 1
    assert (
        caps["supports_sample_on_device"] is True
        and caps["max_device_top_k"] == 1
        and caps["folds_dp_into_lanes"] is True
    )
    assert (
        not caps["supports_prefix_caching"]
        and not caps["supports_chunked_prefill"]
        and not caps["supports_async_decode"]
    )
    assert (
        HYV4ForCausalLM.get_max_tokens_all_users(
            model_name="x", num_devices=32, tt_data_parallel=1, max_model_len=16384, max_num_seqs=8
        )
        == 8 * 16384
    )
    assert len(m.allocate_kv_cache((100, 1, 64, 64), torch.float32, 78)) == 78
    with pytest.raises(AssertionError, match="rows a pass"):  # allow-pytest.raises: host-side check
        build(monkeypatch, max_batch_size=9)
    with pytest.raises(AssertionError, match="positions"):  # allow-pytest.raises: host-side check
        build(monkeypatch, max_seq_len=4096, max_positions=1024)
    with pytest.raises(AssertionError, match="tt_data_parallel"):  # allow-pytest.raises: host-side check
        HYV4ForCausalLM.initialize_vllm_model(None, MESH, 8, 4096, tt_data_parallel=2)


def test_prefill_is_a_loop_of_passes_and_returns_the_last_tokens_logits(monkeypatch):
    m = build(monkeypatch)
    a, b = prompt(1, 9), prompt(2, 4)
    out = prefill(m, [a, b], slots=[5, 2])
    assert out.shape == (2, 1, V) and out.dtype == torch.float32
    assert out[:, 0].argmax(-1).tolist() == [hash_token(a), hash_token(b)]  # each row's own next token
    calls = m.model.calls
    assert len(calls) == 9 == m.passes["prefill"]  # one pass per token of the longest prompt
    # pass k carries token k of both prompts at position k in THEIR rows; the short one is idle after its end
    assert calls[0] == ((None, None, b[0], None, None, a[0], None, None), (None, None, 0, None, None, 0, None, None))
    assert (
        calls[3][0][2] == b[3]
        and calls[4][0][2] is None
        and calls[8] == ((None,) * 5 + (a[8],) + (None,) * 2, (None,) * 5 + (8,) + (None,) * 2)
    )
    assert m.model.resets == [0, 0, 1, 0, 0, 1, 0, 0]
    # a device-sampled prefill returns the ids
    c = prompt(3, 3)
    ids = prefill(m, [c], slots=[0], sampling_params=object())
    assert ids.dtype == torch.int32 and ids.tolist() == [hash_token(c)]


def test_decode_ids_or_logits_and_idle_rows(monkeypatch):
    m = build(monkeypatch)
    a, b = prompt(4, 5), prompt(5, 7)
    first = prefill(m, [a, b], slots=[1, 6])[:, 0].argmax(-1).tolist()
    ha, hb = a + [first[0]], b + [first[1]]
    ids = decode(m, {1: (first[0], 5), 6: (first[1], 7)}, device=True)
    assert ids.shape == (8,) and ids.dtype == torch.int32
    assert ids.tolist() == [0, hash_token(ha), 0, 0, 0, 0, hash_token(hb), 0]
    assert m.model.calls[-1] == (
        (None, first[0], None, None, None, None, first[1], None),
        (None, 5, None, None, None, None, 7, None),
    )
    # host sampling: logits [B, 1, V]; only slot 1 this time, slot 6 keeps its state
    ha.append(int(ids[1]))
    logits = decode(m, {1: (ha[-1], 6)}, device=False)
    assert logits.shape == (8, 1, V) and logits.dtype == torch.float32
    assert int(logits[1, 0].argmax()) == hash_token(ha) and float(logits[1, 0].max()) == 10.0
    assert float(logits[[0, 2, 3, 4, 5, 6, 7]].abs().max()) == 0.0
    # the runner-up the scripted model put 1 logit below: what a host sampler with a temperature could draw
    assert int(logits[1, 0].topk(2).indices[1]) == (hash_token(ha) + 1) % V
    hb.append(int(ids[6]))
    assert int(decode(m, {6: (hb[-1], 8)})[6]) == hash_token(hb)  # slot 6 went on from where it was
    assert m.passes == {"prefill": 7, "decode": 3, "warmup": 0}


def test_decode_refuses_what_it_cannot_honour(monkeypatch):
    m = build(monkeypatch)
    a = prompt(6, 4)
    t = int(prefill(m, [a], slots=[0])[0, 0].argmax())
    with pytest.raises(ValueError, match="decodes position 9, the row holds 4"):  # allow-pytest.raises: host-side check
        decode(m, {0: (t, 9)})
    with pytest.raises(ValueError, match="reload_inputs=False"):  # allow-pytest.raises: host-side check
        decode(m, {0: (t, 4)}, reload_inputs=False)
    with pytest.raises(TypeError, match="reset_batch"):  # allow-pytest.raises: host-side check
        decode(m, {0: (t, 4)}, reset_batch=True)
    with pytest.raises(TypeError, match="spec_mode"):  # allow-pytest.raises: host-side check
        decode(m, {0: (t, 4)}, spec_mode="argmax_ids")
    with pytest.raises(ValueError, match="holds None"):  # allow-pytest.raises: host-side check
        decode(m, {3: (t, 0)})  # a slot that was never prefilled
    passes = m.model.passes
    assert (
        int(decode(m, {0: (t, 4)})[0]) == hash_token(a + [t]) and m.model.passes == passes + 1
    )  # nothing was consumed by the refusals


def test_requests_come_and_go_and_every_one_gets_its_own_text(monkeypatch):
    """Three requests through prefill and decode calls as a scheduler would issue them: a new request's prefill
    between the others' decode steps (they stall, their text does not change), a slot taken over after its request
    ended. Every request's ids are the scripted model's own function of its history."""
    m = build(monkeypatch, rows=4, max_batch_size=4)
    scripted = m.model
    want = {
        name: scripted.expected(p, 12)[0]
        for name, p in {"a": prompt(10, 6), "b": prompt(11, 3), "c": prompt(12, 8)}.items()
    }
    prompts = {"a": prompt(10, 6), "b": prompt(11, 3), "c": prompt(12, 8)}
    got = {k: [] for k in prompts}
    slot = {"a": 0, "b": 1}
    state = {}  # name -> (last token, next position)

    def start(names):
        out = prefill(m, [prompts[n] for n in names], slots=[slot[n] for n in names])
        for i, n in enumerate(names):
            got[n].append(int(out[i, 0].argmax()))
            state[n] = (got[n][-1], len(prompts[n]))

    def step(names, device=True):
        out = decode(m, {slot[n]: state[n] for n in names}, device=device, B=4)
        for n in names:
            t = int(out[slot[n]]) if device else int(out[slot[n], 0].argmax())
            got[n].append(t)
            state[n] = (t, state[n][1] + 1)

    start(["a", "b"])
    for _ in range(4):
        step(["a", "b"])
    step(["a", "b"], device=False)
    while len(got["b"]) < 12:
        step(["a", "b"])
    slot["c"] = 1  # b is done: c takes its slot
    start(["c"])  # a stalls for 8 passes
    while len(got["c"]) < 12:
        step([n for n in ("a", "c") if len(got[n]) < 12], device=len(got["c"]) % 2 == 0)
    assert got == want
    assert scripted.resets == [1, 2, 0, 0]


def test_slot_remap_moves_nothing_and_follows_the_requests(monkeypatch):
    """Front-packed execution compacts rows: slot i then reads the state old slot remap[i] had."""
    m = build(monkeypatch, rows=4, max_batch_size=4)
    a, b = prompt(20, 5), prompt(21, 6)
    out = prefill(m, [a, b], slots=[1, 3])
    ta, tb = out[:, 0].argmax(-1).tolist()
    # the plugin packs the two requests to slots 0 and 1: slot 0 <- old 1, slot 1 <- old 3 (and 2, 3 take the rest)
    ids = decode(m, {0: (ta, 5), 1: (tb, 6)}, B=4, slot_remap=[1, 3, 0, 2])
    assert ids.tolist()[:2] == [hash_token(a + [ta]), hash_token(b + [tb])]
    assert m.model.calls[-1][1] == (None, 5, None, 6)  # the model's rows did not move
    m.note_state_slots_moved({1: 0, 3: 1})
    # identity / None afterwards: the table stays
    ids2 = decode(m, {0: (int(ids[0]), 6), 1: (int(ids[1]), 7)}, B=4, slot_remap=torch.arange(4))
    assert ids2.tolist()[:2] == [hash_token(a + [ta, int(ids[0])]), hash_token(b + [tb, int(ids[1])])]
    # a new request prefilled into slot 2 lands on a row nobody uses
    m.release_request(1)
    c = prompt(22, 4)
    assert int(prefill(m, [c], slots=[2])[0, 0].argmax()) == hash_token(c)
    assert m.model.calls[-1][1].index(3) in (0, 2)
    with pytest.raises(AssertionError, match="not a permutation"):  # allow-pytest.raises: host-side check
        decode(m, {0: (1, 7)}, B=4, slot_remap=[0, 0, 1, 2])


def test_chunks_and_resumes(monkeypatch):
    m = build(monkeypatch, rewind=True)
    a = prompt(30, 10)
    t = padded([a])
    kw = dict(page_table=None, kv_cache=None, empty_slots=[4])
    # a prompt in two chunks: [0, 6) then [6, 10); the tokens tensor holds the history from 0 both times
    first = m.prefill_forward(tokens=t[:, :6], start_pos=np.array([0]), prompt_lens=np.array([6]), **kw)
    assert int(first[0, 0].argmax()) == hash_token(a[:6])
    second = m.prefill_forward(tokens=t, start_pos=torch.tensor([6]), prompt_lens=np.array([10]), **kw)
    assert int(second[0, 0].argmax()) == hash_token(a) and m.model.resets[4] == 1 and m.passes["prefill"] == 10
    # back to position 4 of a row that holds 10 (a resume that keeps a prefix): the row is cut, not rebuilt
    b = a[:4] + prompt(31, 3)
    third = m.prefill_forward(tokens=padded([b]), start_pos=np.array([4]), prompt_lens=np.array([7]), **kw)
    assert int(third[0, 0].argmax()) == hash_token(b) and m.model.rewinds == 1 and m.model.resets[4] == 1
    # beyond what the row holds (what a prefix-cache hit from another slot would look like): refused
    with pytest.raises(ValueError, match="holds 7 positions"):  # allow-pytest.raises: host-side check
        m.prefill_forward(tokens=padded([prompt(32, 12)]), start_pos=np.array([9]), prompt_lens=np.array([12]), **kw)
    with pytest.raises(ValueError, match="holds 0 positions"):  # allow-pytest.raises: host-side check
        m.prefill_forward(
            tokens=padded([prompt(32, 12)]),
            start_pos=np.array([2]),
            prompt_lens=np.array([12]),
            page_table=None,
            kv_cache=None,
            empty_slots=[0],
        )
    # a model without the rewind says what it lacks
    m2 = build(monkeypatch, rewind=False)
    m2.prefill_forward(tokens=t, start_pos=np.array([0]), prompt_lens=np.array([10]), **kw)
    with pytest.raises(NotImplementedError, match="keep="):  # allow-pytest.raises: host-side check
        m2.prefill_forward(tokens=padded([b]), start_pos=np.array([4]), prompt_lens=np.array([7]), **kw)


def test_a_model_without_logits_serves_greedy_only(monkeypatch):
    m = build(monkeypatch)
    m.supports_logits = False
    a = prompt(40, 3)
    with pytest.raises(NotImplementedError, match="returns ids only"):  # allow-pytest.raises: host-side check
        prefill(m, [a], slots=[0])
    ids = prefill(m, [a], slots=[0], sampling_params=object())
    assert ids.tolist() == [hash_token(a)]
    assert int(decode(m, {0: (int(ids[0]), 3)})[0]) == hash_token(a + [int(ids[0])])
    with pytest.raises(NotImplementedError, match="returns ids only"):  # allow-pytest.raises: host-side check
        decode(m, {0: (5, 4)}, device=False)


def test_warmup_and_shutdown(monkeypatch):
    m = build(monkeypatch)
    released = []
    m.model.release_trace = lambda: released.append(1)
    m.warmup_model_prefill(kv_cache=None, can_sample_on_device=False, enable_trace=False)
    m.warmup_model_decode(kv_cache=None, max_batch_size=8, num_blocks=64, can_sample_on_device=True, enable_trace=False)
    assert m.model.passes == 2 and m.vocab == V and m.model.calls == [((0,) * 8, (0,) * 8), ((0,) * 8, (1,) * 8)]
    m.warmup_model_decode(kv_cache=None, max_batch_size=8, num_blocks=64, can_sample_on_device=True, enable_trace=True)
    assert m.model.passes == 2  # the traced call finds the two steps done
    a = prompt(50, 4)
    assert int(prefill(m, [a], slots=[0])[0, 0].argmax()) == hash_token(a)  # the warmup left nothing in the row
    m.release_persistent_capture()
    assert released == [1]


@pytest.mark.skipif(os.environ.get("HY4_HOST_MODEL") != "1", reason="set HY4_HOST_MODEL=1 (slow, loads the checkpoint)")
def test_the_class_over_the_torch_reference(monkeypatch):
    """Prefill (logits) then decode (ids, then logits) of two requests through the class on the host model: the ids
    are the reference's own greedy generation and the logits are the reference's prefill-form logits."""
    layers = int(os.environ.get("HY4_HOST_LAYERS", "2"))
    monkeypatch.setenv(
        generator_vllm.MODEL_ENV, "models.experimental.hy4_preview.fused.serve.host_model:HostDecodeModel.on_mesh"
    )
    monkeypatch.setenv(generator_vllm.MODEL_ARGS_ENV, json.dumps({"layers": layers, "rows": 3}))
    m = HYV4ForCausalLM.initialize_vllm_model(None, MESH, max_batch_size=3, max_seq_len=512)
    host = m.model
    assert host.mesh is MESH
    prompts = [[120000, 3048, 12433, 25, 439, 64, 5294, 100], [120000, 7, 8, 9, 120001, 64]]
    new = 6
    t = padded(prompts)
    out = m.prefill_forward(
        tokens=t,
        start_pos=np.array([0, 0]),
        prompt_lens=np.array([8, 6]),
        page_table=None,
        kv_cache=None,
        empty_slots=[2, 0],
    )
    ref = [host.reference_logits(p)[-1] for p in prompts]
    for i in range(2):
        rel = float((out[i, 0] - ref[i]).abs().max() / ref[i].abs().max())
        assert rel < 1e-4, rel
        print(f"  prefill logits of row {i} against the prefill form: max relative difference {rel:.2e}")
    seqs = [p + [int(out[i, 0].argmax())] for i, p in enumerate(prompts)]
    slots = [2, 0]
    for k in range(new - 1):
        device = k % 2 == 0
        res = decode(m, {slots[i]: (seqs[i][-1], len(seqs[i]) - 1) for i in range(2)}, device=device, B=3)
        for i in range(2):
            seqs[i].append(int(res[slots[i]]) if device else int(res[slots[i], 0].argmax()))
    for i, p in enumerate(prompts):
        assert seqs[i][len(p) :] == host.reference_generate(p, new)
    print(
        f"  {new} tokens of 2 requests through prefill_forward / decode_forward equal the reference's greedy generation"
    )
