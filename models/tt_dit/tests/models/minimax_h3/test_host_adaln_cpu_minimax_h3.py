# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host adaLN on the CPU (no device): `HostAdaLN` against a direct implementation of the reference modulation (one-
and two-time conditioning, LoRA deltas on the adaLN and time-embedder weights), its level cache, and the
`HostModulation` budget policy against a fake transformer."""

import math

import pytest
import torch
from safetensors.torch import save_file

from ....models.transformers.minimax_h3.host_adaln_minimax_h3 import HostAdaLN, HostModulation, step_key
from ....models.transformers.minimax_h3.transformer_block_minimax_h3 import (
    _SCALE_MLP,
    _SCALE_MSA,
    MODALITY_NUM,
    NUM_MODULATION_PARAMS,
)

LAYERS, HIDDEN, TIME_HIDDEN, TIME_EMBED, FREQ = 3, 64, 48, 40, 32


def _time_state(gen):
    return {
        "linear_1.weight": torch.randn(TIME_HIDDEN, FREQ, generator=gen) * 0.2,
        "linear_1.bias": torch.randn(TIME_HIDDEN, generator=gen) * 0.1,
        "linear_2.weight": torch.randn(TIME_EMBED, TIME_HIDDEN, generator=gen) * 0.2,
        "linear_2.bias": torch.randn(TIME_EMBED, generator=gen) * 0.1,
    }


@pytest.fixture
def checkpoint(tmp_path):
    gen = torch.Generator().manual_seed(0)
    out = NUM_MODULATION_PARAMS * HIDDEN * MODALITY_NUM
    state = {f"time_embedder.{k}": v for k, v in _time_state(gen).items()}
    for i in range(LAYERS):
        state[f"transformer_blocks.{i}.adaln_proj.linear.weight"] = (torch.randn(out, TIME_EMBED, generator=gen) * 0.1).bfloat16()
        state[f"transformer_blocks.{i}.adaln_proj.linear.bias"] = (torch.randn(out, generator=gen) * 0.1).bfloat16()
        state[f"transformer_blocks.{i}.norm1.weight"] = (1 + 0.1 * torch.randn(HIDDEN, generator=gen)).bfloat16()
        state[f"transformer_blocks.{i}.norm2.weight"] = (1 + 0.1 * torch.randn(HIDDEN, generator=gen)).bfloat16()
    save_file(state, str(tmp_path / "diffusion_pytorch_model.safetensors"))
    return tmp_path, state


def _embed(state, t):
    half = FREQ // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float64) / half)
    e = t.double()[:, None] * freqs[None]
    x = torch.cat([torch.cos(e), torch.sin(e)], -1)
    x = torch.nn.functional.silu(x @ state["linear_1.weight"].double().T + state["linear_1.bias"].double())
    return x @ state["linear_2.weight"].double().T + state["linear_2.bias"].double()


def _reference(state, levels, *, deltas=None, time=None, endpoint=None, gate=None):
    """Per block, six [slots * MODALITY_NUM, HIDDEN] tables in float64 (rounded to bf16 at the end)."""
    deltas = deltas or {}
    time = time or {k.removeprefix("time_embedder."): v for k, v in state.items() if k.startswith("time_embedder.")}
    time = {k: v.double() + deltas.get(f"time_embedder.{k}", torch.zeros(())).double() for k, v in time.items()}
    t = torch.tensor([lv[0] for lv in levels])
    temb = _embed(time, t)
    if endpoint is not None:
        temb = temb + (_embed(endpoint, torch.tensor([lv[1] for lv in levels])) - temb) * gate
    act = torch.nn.functional.silu(temb).float().bfloat16().double()
    out = []
    for i in range(LAYERS):
        key = f"transformer_blocks.{i}.adaln_proj.linear.weight"
        w = state[key].double() + deltas.get(key, torch.zeros(())).double()
        p = act @ w.T + state[f"transformer_blocks.{i}.adaln_proj.linear.bias"].double()
        p = p.reshape(len(levels), MODALITY_NUM, NUM_MODULATION_PARAMS, HIDDEN)
        tables = []
        for k in range(NUM_MODULATION_PARAMS):
            tab = p[:, :, k, :].reshape(-1, HIDDEN)
            if k in (_SCALE_MSA, _SCALE_MLP):
                norm = state[f"transformer_blocks.{i}.norm{1 if k == _SCALE_MSA else 2}.weight"].double()
                tab = (tab + 1) * norm
            tables.append(tab.bfloat16())
        out.append(tables)
    return out


def _assert_tables(actual, expected):
    for a_block, e_block in zip(actual, expected, strict=True):
        for a, e in zip(a_block, e_block, strict=True):
            assert a.shape == e.shape and a.dtype == torch.bfloat16
            # fp32 vs float64 math, one bf16 rounding each: at most one bf16 ulp apart
            assert torch.allclose(a.float(), e.float(), rtol=2**-6, atol=1e-5), (a.float() - e.float()).abs().max()


def test_single_time(checkpoint):
    folder, state = checkpoint
    host = HostAdaLN.from_checkpoint(folder, num_layers=LAYERS, freq_dim=FREQ)
    key = step_key(torch.tensor([0.73, 0.999]))
    _assert_tables(host.tables(key), _reference(state, key))


def test_lora_deltas_in_fp32(checkpoint):
    folder, state = checkpoint
    gen = torch.Generator().manual_seed(1)
    deltas = {
        "transformer_blocks.1.adaln_proj.linear.weight": torch.randn(NUM_MODULATION_PARAMS * HIDDEN * MODALITY_NUM, TIME_EMBED, generator=gen) * 1e-3,
        "time_embedder.linear_1.weight": torch.randn(TIME_HIDDEN, FREQ, generator=gen) * 1e-2,
    }
    host = HostAdaLN.from_checkpoint(folder, num_layers=LAYERS, freq_dim=FREQ, deltas=deltas)
    key = step_key(torch.tensor([0.4, 0.999, 1.0]))
    _assert_tables(host.tables(key), _reference(state, key, deltas=deltas))
    base = HostAdaLN.from_checkpoint(folder, num_layers=LAYERS, freq_dim=FREQ)
    assert not torch.equal(host.tables(key)[1][0], base.tables(key)[1][0]), "the delta must change block 1"
    with pytest.raises(KeyError):  # a delta on a weight host adaLN does not own is a caller bug
        HostAdaLN.from_checkpoint(folder, num_layers=LAYERS, freq_dim=FREQ, deltas={"proj_out.weight": torch.zeros(1)})


def test_two_time(checkpoint):
    folder, state = checkpoint
    gen = torch.Generator().manual_seed(2)
    time, endpoint = _time_state(gen), _time_state(gen)
    host = HostAdaLN.from_checkpoint(
        folder, num_layers=LAYERS, freq_dim=FREQ, time_embedder=time, endpoint_embedder=endpoint, gate=0.35
    )
    key = step_key(torch.tensor([0.8, 0.6, 0.999]), torch.tensor([0.55, 0.4, 0.999]))
    _assert_tables(host.tables(key), _reference(state, key, time=time, endpoint=endpoint, gate=0.35))
    # r matters: the same t with another endpoint is another level
    other = step_key(torch.tensor([0.8, 0.6, 0.999]), torch.tensor([0.5, 0.4, 0.999]))
    assert not torch.equal(host.tables(key)[0][0][:3], host.tables(other)[0][0][:3])


def test_level_cache_and_release(checkpoint):
    folder, _ = checkpoint
    host = HostAdaLN.from_checkpoint(folder, num_layers=LAYERS, freq_dim=FREQ, max_cached_levels=4)
    a = step_key(torch.tensor([0.9, 0.999]))
    assert host.compute(a) == 2
    assert host.compute(a) == 0  # cached
    b = step_key(torch.tensor([0.5, 0.999]))
    assert host.compute(b) == 1  # 0.999 shared
    first = host.tables(a)
    host.release_weights()
    _assert_tables(host.tables(a), first)  # cached levels survive the release
    with pytest.raises(RuntimeError):
        host.tables(step_key(torch.tensor([0.1, 0.999])))


class _FakeTransformer:
    """The `MiniMaxH3Transformer3DModel` modulation-cache surface, on host tensors."""

    def __init__(self):
        self._cache = {}
        self.uploads = 0

        class _Block:
            hidden_local = HIDDEN // 4

        self.transformer_blocks = [_Block() for _ in range(LAYERS)]

    def has_modulation(self, key):
        return key in self._cache

    def modulation_keys(self):
        return list(self._cache)

    def set_modulation(self, key, tables):
        if key not in self._cache:
            self._cache[key] = tables
            self.uploads += 1

    def discard_modulation(self, key):
        self._cache.pop(key, None)


def test_budget_policy(checkpoint):
    folder, _ = checkpoint
    host = HostAdaLN.from_checkpoint(folder, num_layers=LAYERS, freq_dim=FREQ)
    fake = _FakeTransformer()
    keys = [step_key(torch.tensor([t, 0.999])) for t in (0.9, 0.7, 0.5, 0.3)]
    per_key = HostModulation(host, fake, budget_bytes=0).key_bytes(keys[0])

    def run(mod, request_keys):
        mod.prepare(request_keys)
        for key in request_keys:
            mod.acquire(key)
            mod.release(key)

    # Room for 3 of 4 steps: the first request uploads all four, keeps three; the next streams only the fourth.
    mod = HostModulation(host, fake, budget_bytes=3 * per_key)
    run(mod, keys)
    assert len(fake.modulation_keys()) == 3 and fake.uploads == 4
    run(mod, keys)
    assert fake.uploads == 5 and mod.stats["hit"] == 3 and mod.stats["streamed"] == 2
    # A request with another schedule evicts keys it does not use to make room for its own.
    other = [step_key(torch.tensor([t, 0.999])) for t in (0.95, 0.85)]
    run(mod, other)
    assert set(other) <= set(fake.modulation_keys()) and mod.resident_bytes() <= mod.budget_bytes
