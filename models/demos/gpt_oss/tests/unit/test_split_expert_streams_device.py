# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The exact MXFP4 split decode expert streams (GPT_OSS_DECODE_EXPERTS_SPLIT, on in the gpt-oss-20b release settings)
on device: the split packer's streams (experts/weights.py _load_split_decode_expert_weights) through the gate|up and
down stream ops (fused_decode/stream.py ExpertGateUpStream / ExpertDownStream: kernels/stream_expert_split_reader.cpp,
stream_gate_up_compute.cpp, stream_matmul_split_compute.cpp) against a torch MoE of the same weights.

Modes (the switches the release settings combine per layer):
  exact      every routed expert reads its exact parts (BFP4 + BFP2)                       -> the exact weights
  r1         GPT_OSS_DECODE_SPLIT_RANKS=1: the top-1 routed expert exact, the others the
             BFP4 rounding along K stored after them                                       -> the top-1 mix
  r0         RANKS=0 + GPT_OSS_DECODE_SPLIT_ROUND_ONLY=1: the rounded parts only            -> the rounded weights
  r0_native  + GPT_OSS_DECODE_SPLIT_NATIVE(_FOLD)=1: the rounded parts as a plain bfloat4_b
             stream of transposed tiles (18 of the 24 layers in the release settings)       -> the rounded weights

Each mode's output must match its own reference (PCC) and be much closer to it than to the other references (the
exact and rounded weights differ by ~10% here, more than the device's LoFi / BF16 error), so a stream that read the
wrong parts fails. Shapes are one gpt-oss-20b tensor-parallel shard (hidden 2880, 768 intermediate columns, the
gate|up and down reader counts of the fused decode), 8 experts, top 4. Blackhole only (the fused decode path).
"""

import types

import pytest
import torch

import ttnn
from models.demos.gpt_oss import settings
from models.demos.gpt_oss.tt.experts.weights import _load_split_decode_expert_weights
from models.demos.gpt_oss.tt.fused_decode import mxfp4_split as ms
from models.demos.gpt_oss.tt.fused_decode.boundary import (
    flat_memory_config,
    flat_shape,
    flat_tiles,
    flat_to_tile_rows,
    tile_rows_to_flat,
)
from models.demos.gpt_oss.tt.fused_decode.config import DOWN_STREAM_READERS, GATE_UP_STREAM_READERS
from models.demos.gpt_oss.tt.fused_decode.stream import ExpertDownStream, ExpertGateUpStream

from ..test_factory import parametrize_mesh_with_fabric, skip_on_single_device


pytestmark = skip_on_single_device

H, INTER, EXPERTS, TOP_K = 2880, 768, 8, 4
LIMIT, ALPHA = 7.0, 1.702
TILE, FACE = ms.TILE, ms.FACE
CODES = torch.tensor([0.0, 0.5, 1, 1.5, 2, 3, 4, 6])  # MXFP4 (E2M1) magnitudes

MODES = {
    # mode: (GPT_OSS_DECODE_SPLIT_RANKS, ROUND_ONLY, NATIVE, NATIVE_FOLD)
    "exact": ("", "0", "0", "0"),
    "r1": ("1", "0", "0", "0"),
    "r0": ("0", "1", "0", "0"),
    "r0_native": ("0", "1", "1", "1"),
}


def _mxfp4(E, K, N, g):
    """Exact MXFP4 values [E, K, N]: one 2^s scale per 32 values along K of a column, magnitudes ~1 / sqrt(K)."""
    mag = CODES[torch.randint(0, len(CODES), (E, K, N), generator=g)]
    sign = torch.where(torch.rand(E, K, N, generator=g) < 0.5, -1.0, 1.0)
    s = torch.randint(-9, -5, (E, K // 32, 1, N), generator=g).float()
    return ((sign * mag).reshape(E, K // 32, 32, N) * torch.pow(2.0, s)).reshape(E, K, N)


def _stored_bias(b):
    """[E, N] bias -> the value the streams hold (two BFP4 terms per bias, mxfp4_split.bias_tiles_t), N % 32 == 0."""
    E, N = b.shape
    nt = N // TILE
    tiles = ms.bias_tiles_t(b.reshape(E, nt, TILE)).reshape(-1, TILE, TILE)
    t = ms.unpack_bfp(ms.pack_bfp(tiles, 3), 3).reshape(E, nt, TILE, TILE)
    return (t[..., 0] + t[..., FACE]).reshape(E, N)


def _moe(x, ids, w, gu, gub, dn, dnb):
    """sum_i w_i * (SwiGLU(x @ Wgu_e + bgu_e) @ Wd_e + bd_e) over the routed experts e = ids[i]; per routed rank i the
    weights (gu[i], dn[i]) to use. gate|up columns: [gate 0 .. I - 1 | up 0 .. I - 1]."""
    out = torch.zeros(dn[0].shape[-1], dtype=torch.float64)
    for i, e in enumerate(ids):
        h = x.double() @ gu[i][e].double() + gub[e].double()
        gate, up = h[:INTER].clamp(max=LIMIT), h[INTER:].clamp(min=-LIMIT, max=LIMIT)
        act = (up + 1) * gate * torch.sigmoid(gate * ALPHA)
        out += w[i] * (act @ dn[i][e].double() + dnb[e].double())
    return out


def _rel(a, b):
    return float((a - b).norm() / b.norm())


def _pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.double(), b.double()]))[0, 1])


@parametrize_mesh_with_fabric([(1, 1)])
@pytest.mark.parametrize("mode", list(MODES))
def test_split_expert_streams_match_reference(mesh_device, device_params, mode, monkeypatch):
    if not ttnn.device.is_blackhole(mesh_device):
        pytest.skip("the fused decode expert streams run on Blackhole")
    ranks, round_only, native, fold = MODES[mode]
    monkeypatch.setattr(settings, "_release", {})  # this test's switches only
    for name, value in (
        ("GPT_OSS_DECODE_EXPERTS_SPLIT", "1"),
        ("GPT_OSS_DECODE_SPLIT_RANKS", ranks),
        ("GPT_OSS_DECODE_SPLIT_ROUND_ONLY", round_only),
        ("GPT_OSS_DECODE_SPLIT_NATIVE", native),
        ("GPT_OSS_DECODE_SPLIT_NATIVE_FOLD", fold),
        ("GPT_OSS_DECODE_SPLIT_ROUND_DIR", ""),
    ):
        monkeypatch.setenv(name, value)

    g = torch.Generator().manual_seed(0)
    gate_up = _mxfp4(EXPERTS, H, 2 * INTER, g)  # checkpoint layout: gate / up interleaved (even / odd columns)
    gate_up_bias = torch.randn(EXPERTS, 2 * INTER, generator=g) * 0.1
    down = _mxfp4(EXPERTS, INTER, H, g)
    down_bias = torch.randn(EXPERTS, H, generator=g) * 0.1
    x = torch.randn(H, generator=g).bfloat16().float()
    ids = [5, 2, 7, 0]  # routed experts, rank order (the router writes them by descending weight)
    w = torch.tensor([0.4, 0.3, 0.2, 0.1]).bfloat16().float()

    # the references: weights as the streams hold them ([gate | up] column order; the down bias padded to the streams'
    # column count and cut back)
    gu = torch.cat([gate_up[..., ::2], gate_up[..., 1::2]], -1)
    gub = _stored_bias(torch.cat([gate_up_bias[..., ::2], gate_up_bias[..., 1::2]], -1))
    banks = mesh_device.dram_grid_size().x
    from models.demos.gpt_oss.tt.fused_decode.stream import columns_per_bank

    npad = columns_per_bank(H, banks) * banks * TILE - H
    dnb = _stored_bias(torch.nn.functional.pad(down_bias, (0, npad)))[:, :H]
    gu_r, dn_r = ms.round_k(gu), ms.round_k(down)
    refs = {
        "exact": _moe(x, ids, w, [gu] * TOP_K, gub, [down] * TOP_K, dnb),
        "rounded": _moe(x, ids, w, [gu_r] * TOP_K, gub, [dn_r] * TOP_K, dnb),
        "top1": _moe(x, ids, w, [gu] + [gu_r] * 3, gub, [down] + [dn_r] * 3, dnb),
    }
    expected = {"exact": "exact", "r1": "top1", "r0": "rounded", "r0_native": "rounded"}[mode]

    config = types.SimpleNamespace(num_experts=EXPERTS, hidden_size=H)
    state_dict = {
        "gate_up_proj": gate_up,
        "gate_up_proj_bias": gate_up_bias,
        "down_proj": down,
        "down_proj_bias": down_bias,
    }
    streams = _load_split_decode_expert_weights(
        mesh_device, config, state_dict, 1, INTER, INTER, banks, None, ("gate_up", "down"), 0
    )
    dtype = "split" if not ranks else f"split_r{ranks}"
    gate_up_op = ExpertGateUpStream(
        mesh_device, H, INTER, TOP_K, LIMIT, ALPHA, readers=GATE_UP_STREAM_READERS, weight_dtype=dtype
    )
    down_op = ExpertDownStream(mesh_device, H, INTER, TOP_K, readers=DOWN_STREAM_READERS, weight_dtype=dtype)
    assert gate_up_op.native == down_op.native == (mode == "r0_native")

    def row_major(values, dtype):
        t = torch.zeros(1, 32, dtype=torch.int32 if dtype == ttnn.uint16 else torch.float32)
        t[0, : len(values)] = torch.as_tensor(values, dtype=t.dtype)
        return ttnn.from_torch(
            t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, memory_config=ttnn.L1_MEMORY_CONFIG
        )

    pages = flat_tiles(H)
    flat = lambda v: ttnn.from_torch(
        flat_to_tile_rows(v, pages).reshape(flat_shape(H)),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=flat_memory_config(mesh_device, H),
    )
    tt_x, tt_partial = flat(x), flat(torch.zeros(H))
    tt_ids, tt_w = row_major(ids, ttnn.uint16), row_major(w, ttnn.bfloat16)
    tt_act = ttnn.from_torch(
        torch.zeros(TOP_K, INTER),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    act = gate_up_op(tt_x, tt_ids, tt_w, streams["gate_up"], tt_act)
    out = down_op(act, tt_ids, tt_w, streams["down"], tt_partial)
    got = tile_rows_to_flat(ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float().reshape(TILE, -1), H)

    errors = {name: _rel(got, ref) for name, ref in refs.items()}
    report = f"{mode}: relative error vs exact {errors['exact']:.4f}, rounded {errors['rounded']:.4f}, top1 {errors['top1']:.4f}"
    assert torch.isfinite(got).all(), report
    assert _pcc(got, refs[expected]) > 0.99, f"{report}; PCC vs {expected} {_pcc(got, refs[expected]):.5f}"
    others = [errors[n] for n in refs if n != expected]
    assert errors[expected] < 0.5 * min(others), f"{report}: the output is not closest to the {expected} weights"
