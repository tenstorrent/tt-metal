# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""A PV push of cb_out_tiles must never straddle the ring's end.

On Quasar the pack addresses its reserved window as cursor + offset with no wrap (llk_pack_tile_api.h,
get_output_tile_index). With D_t = 4 the PV subblocks are 3 + 1 tiles on a 6-tile ring a NEO, so the third push of
a NEO that computes two or more rows (slots 4, 5, 6) would write past the ring, over cb_causal_mask, cb_ones and
cb_reduce_scaler: the reduce-max then reads an output value as its scaler, and the result is wrong (a PCC of 0.79
on the (1, 32, 256, 128) call below). The compute kernel cuts a push that reaches the ring's end in two (up to the
end, then from the start).
"""

import pytest
import torch

import ttnn

from ttnn.operations.generated.scaled_dot_product_attention import scaled_dot_product_attention
from ttnn.operations.generated.scaled_dot_product_attention import (
    scaled_dot_product_attention_program_artifacts as artifacts,
)

# The limits for these calls (bfloat16, the default 32-bit accumulator): a PCC, and beside it the RMS error relative
# to the result's standard deviation, which sees a factor common to the whole result.
PCC_MIN = 0.999
RMS_MAX = 0.05


def _reference(q, k, v, is_causal, scale):
    """softmax(scale * Q Kᵀ + mask) V in float64. Query head h uses key/value head h // (Hq // Hkv)."""
    q, k, v = q.double(), k.double(), v.double()
    tokens = q.shape[2]
    group = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1)
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    if is_causal:  # token i attends tokens 0 to i
        scores = scores.masked_fill(torch.ones(tokens, tokens, dtype=torch.bool).triu(1), float("-inf"))
    return torch.matmul(torch.softmax(scores, dim=-1), v)


def _run_and_check(device, q_shape, kv_shape, is_causal):
    torch.manual_seed(0)
    q = torch.randn(q_shape).to(torch.bfloat16)
    k = torch.randn(kv_shape).to(torch.bfloat16)
    v = torch.randn(kv_shape).to(torch.bfloat16)
    tq, tk, tv = (ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device) for t in (q, k, v))
    scale = q_shape[-1] ** -0.5
    got = ttnn.to_torch(scaled_dot_product_attention(tq, tk, tv, is_causal=is_causal, scale=scale)).double()
    expected = _reference(q, k, v, is_causal, scale)
    pcc = torch.corrcoef(torch.stack([got.flatten(), expected.flatten()]))[0, 1].item()
    rms = ((got - expected).pow(2).mean().sqrt() / expected.std()).item()
    assert pcc >= PCC_MIN and rms <= RMS_MAX, f"pcc {pcc:.6f} (>= {PCC_MIN}), relative rms {rms:.5f} (<= {RMS_MAX})"


def test_full_grid_grouped_causal_head_dim_128(device):
    """Qwen3-VL's text prefill (32 query heads on 8, a head dimension of 128, causal) at 256 tokens, on the full grid:
    causal pairs, two rows a NEO, D_t = 4."""
    _run_and_check(device, (1, 32, 256, 128), (1, 8, 256, 128), True)


@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("tokens", [256, 512])
def test_one_cluster_several_rows_a_neo_head_dim_128(device, monkeypatch, is_causal, tokens):
    """One cluster, D_t = 4: 256 tokens are 2 tile-rows a NEO, the smallest call that straddled; 512 tokens are 4,
    which walk the whole 3 + 1 cycle of the ring and catch a cut position shared between the NEOs (a kernel's
    .bss is one image for the four NEOs: the position is thread_local)."""
    monkeypatch.setattr(artifacts, "GRID_OVERRIDE", (1, 1))
    _run_and_check(device, (1, 1, tokens, 128), (1, 1, tokens, 128), is_causal)


def test_kernel_knows_the_out_ring_depth(device):
    """The compute kernel cuts a push at the end of its slice of cb_out_tiles: the depth it is given must be the
    ring's entries per NEO, or it would cut in the wrong place."""
    from ttnn.operations.generated.scaled_dot_product_attention.scaled_dot_product_attention import (
        resolve_compute_kernel_config,
    )

    q = ttnn.from_torch(torch.zeros(1, 2, 64, 128, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    kv = ttnn.from_torch(torch.zeros(1, 1, 64, 128, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.allocate_tensor_on_device(q.spec, device)
    spec, _, _ = artifacts.create_program_artifacts(
        q, kv, kv, out, is_causal=True, scale=0.125, compute_config=resolve_compute_kernel_config(None)
    )
    compute = next(k for k in spec.kernels if k.unique_id == "compute")
    ring = next(b for b in spec.dataflow_buffers if b.unique_id == "cb_out_tiles")
    C = artifacts.THREAD_PLAN["compute"]
    assert compute.compile_time_args["out_depth_tiles"] * C == ring.num_entries
