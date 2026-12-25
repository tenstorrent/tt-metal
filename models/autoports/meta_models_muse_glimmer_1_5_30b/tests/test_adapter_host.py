# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The adapter (tt/generator_vllm.py) driven as the plugin drives it, over the checking stand-in (tt/standin.py)."""
import os
from types import SimpleNamespace

import hostonly  # noqa: F401  no real ttnn in this process
import numpy as np
import pytest
import torch
import ttnn

BLOCK, USERS, CONTEXT = 128, 16, 4096


@pytest.fixture
def model(monkeypatch):
    pkg = "models.autoports.meta_models_muse_glimmer_1_5_30b.tt"
    monkeypatch.setenv("MUSE_GENERATOR", f"{pkg}.standin:Generator")
    monkeypatch.setenv("HF_HOME", os.environ["HF_HOME"])
    import importlib

    cls = importlib.import_module(f"{pkg}.generator_vllm").MuseGlimmerForCausalLM
    m = cls.initialize_vllm_model(None, ttnn.open_mesh_device(ttnn.MeshShape(1, 4)), USERS, CONTEXT)
    m.allocate_kv_cache_per_layer([((400, 1, BLOCK, 128), torch.bfloat16, i) for i in range(52)])
    for trace in (False, True):
        m.warmup_model_prefill(m.kv, trace)
        m.warmup_model_decode(m.kv, trace)
    return m


def params(n, seeds=None, t=1.0):
    return SimpleNamespace(temperature=[t] * n, top_k=[64] * n, top_p=[0.95] * n, seed=seeds or [None] * n)


def table(*rows, batch=None):
    out = torch.zeros(batch or len(rows), CONTEXT // BLOCK, dtype=torch.int32)
    for i, r in enumerate(rows):
        out[i, : len(r)] = torch.tensor(r)
    return out


def prefill(m, toks, blocks, slots=None, start=0, sp=None, mask=None):
    n = len(toks)
    t = torch.zeros(n, max(map(len, toks)), dtype=torch.int64)
    for i, x in enumerate(toks):
        t[i, : len(x)] = torch.tensor(x)
    return m.prefill_forward(
        tokens=t, page_table=table(*blocks), kv_cache=m.kv, prompt_lens=[len(x) for x in toks],
        start_pos=[start] * n if isinstance(start, int) else start, empty_slots=slots, sampling_params=sp,
        prefill_sampling_mask=mask,
    )  # fmt: skip


def words(n, seed):
    return np.random.default_rng(seed).integers(1000, 9000, n).tolist()


def test_steady_steps_and_reload_agree(model):
    m, toks, blocks = model, [words(200, 0), words(500, 1)], [list(range(1, 9)), list(range(9, 17))]
    first = prefill(m, toks, blocks, sp=params(2, [7, 8])).reshape(-1).tolist()
    pt = table(*blocks, batch=4)
    kw = dict(kv_cache=m.kv, sampling_params=params(4, [7, 8, None, None]), read_from_device=False)
    tok, pos = torch.tensor([*first, 0, 0]).reshape(4, 1), torch.tensor([200, 500, -1, -1])
    h = [m.decode_forward(tok, pos, pt, reload_inputs=True, reload_sampling_params=True, reset_sampling_state=True, **kw)]
    h += [m.decode_forward(tok, pos, pt, reload_inputs=False, **kw) for _ in range(200)]
    out = [m.process_decode_output_host(m.read_decode_output(x, async_read=True)[0], is_tokens=True) for x in h]
    assert all(x.shape == (4, 1) for x in out)
    ids = [[f] + [int(x[r, 0]) for x in out] for r, f in enumerate(first)]
    # The same requests in other slots, in other blocks, one token at a time with full reloads.
    again = [list(range(20, 28)), list(range(30, 38))]
    f2 = prefill(m, toks, again, slots=[5, 2], sp=params(2, [7, 8])).reshape(-1).tolist()
    assert f2 == first
    for i in range(50):
        tok, pos = torch.zeros(8, 1, dtype=torch.int64), torch.full((8,), -1)
        rows, seeds = [[]] * 8, [None] * 8
        for r, slot in enumerate((5, 2)):
            tok[slot], pos[slot], rows[slot], seeds[slot] = ids[r][i], len(toks[r]) + i, again[r], 7 + r
        o = m.decode_forward(tok, pos, table(*rows), m.kv, reload_inputs=True, reload_sampling_params=True,
                             reset_sampling_state=True, sampling_params=params(8, seeds))  # fmt: skip
        assert [int(o[5, 0]), int(o[2, 0])] == [ids[0][i + 1], ids[1][i + 1]]


def test_chunks_and_prefix_equal_one_prefill(model):
    m, t = model, words(1000, 2)
    whole = prefill(m, [t], [list(range(1, 9))])
    b = list(range(10, 18))
    assert prefill(m, [t[:300]], [b], mask=[False]).abs().sum() == 0
    prefill(m, [t[:777]], [b], start=300, mask=[False])  # chunks start anywhere
    assert torch.equal(prefill(m, [t], [b], start=777), whole)
    shared = b[:7] + [50]
    assert torch.equal(prefill(m, [t], [shared], start=7 * BLOCK), whole)
    assert m.stats.c["realigned_tokens"] == 300 % 32 + 777 % 32


def test_unseeded_requests_differ_and_follow_the_slots(model):
    m, t = model, words(100, 3)
    seeds = set()
    for i in range(8):
        prefill(m, [t], [[1 + i]], slots=[i], sp=params(1))
        seeds.add(m.slot_seed[i])
    assert len(seeds) == 8
    before = list(m.slot_seed)
    pos = torch.tensor([100] * 4)
    m.decode_forward(torch.ones(4, 1, dtype=torch.int64), pos, table([4, 40], [3, 41], [2, 42], [1, 43]), m.kv,
                     reload_inputs=True, reload_sampling_params=True, sampling_params=params(4), slot_remap=[3, 2, 1, 0])  # fmt: skip
    assert m.slot_seed[:4] == before[3::-1]


def test_standin_catches_faults(model):
    m, t = model, words(300, 4)
    prefill(m, [t], [[1, 2, 3]])
    with pytest.raises(AssertionError, match="another request"):
        prefill(m, [words(300, 5)], [[1, 2, 4]], start=256)  # a prefix hit on someone else's text
    with pytest.raises(AssertionError, match="holds position"):
        prefill(m, [t], [[2, 1, 4]], start=256)
    one = lambda pos, *rows: m.decode_forward(  # noqa: E731
        torch.ones(len(rows), 1, dtype=torch.int64), torch.tensor(pos), table(*rows), m.kv, sampling_params=params(len(rows))
    )
    with pytest.raises(AssertionError, match="null block"):
        one([256], [1, 2])
    prefill(m, [t], [[1, 2, 5]], start=256)
    with pytest.raises(AssertionError, match="writes? block 3"):
        one([300] * 2 + [-1] * 2, [1, 2, 3], [1, 2, 3], [], [])


def test_unknown_inputs_are_refused(model):
    with pytest.raises(TypeError):
        model.decode_forward(torch.ones(1, 1), torch.zeros(1), table([1]), model.kv, reset_batch=True)
    with pytest.raises(ValueError):
        model.decode_forward(torch.ones(3, 1), torch.zeros(3), table([1], [2], [3]), model.kv)
