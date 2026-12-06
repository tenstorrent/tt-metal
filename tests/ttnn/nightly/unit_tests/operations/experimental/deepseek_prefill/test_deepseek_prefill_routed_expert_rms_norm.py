# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for ttnn.experimental.deepseek_prefill.routed_expert_rms_norm.

The op normalizes, in place, the ceil_tile(count) rows of each local expert's region of the experts' shared
output buffer, with that expert's gamma. Each region is checked against a torch RMSNorm of the bfp8 input and
against ttnn.rms_norm on the extracted region (the extract -> rms_norm -> insert path the op replaces); every
row outside the local regions, including other experts' regions and the gaps between regions, must come back
bit-exact. Regions running past the end of y, as an overflowing dispatch leaves them, stop at y's last row: a
tensor allocated right after y must come back bit-exact too.
"""

import pytest
import torch
import ttnn

from tests.ttnn.utils_for_testing import assert_with_pcc


TILE = 32
NUM_GLOBAL_EXPERTS = 16
# Local expert -> global expert, deliberately not monotonic.
LOCAL_TO_GLOBAL = [3, 12, 0, 7, 9, 15, 4, 10]
NON_LOCAL_COUNT = 40
EPSILON = 1e-6
PCC = 0.9999


def _ceil_to_tile(n):
    """Round n up to a whole tile height."""
    return (n + TILE - 1) // TILE * TILE


def _index(device, values):
    """1D UINT32 DRAM-interleaved index tensor."""
    return ttnn.from_torch(
        torch.tensor(values, dtype=torch.int32),
        device=device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _tile(device, torch_tensor, dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """TILE-layout device tensor."""
    return ttnn.from_torch(
        torch_tensor, device=device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=memory_config
    )


def _norm_config(device):
    """HiFi4 with fp32 DEST, as Ergo's norms run."""
    return ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True
    )


def _layout(local_counts):
    """Per global expert counts and 32-aligned offsets, with a one-tile gap after every region."""
    counts = [NON_LOCAL_COUNT] * NUM_GLOBAL_EXPERTS
    for local, global_id in enumerate(LOCAL_TO_GLOBAL):
        counts[global_id] = local_counts[local]
    offsets = []
    row = 0
    for count in counts:
        offsets.append(row)
        row += _ceil_to_tile(count) + TILE
    return counts, offsets, row


def _run_and_check(device, local_counts, hidden_dim, seed, y_rows=None):
    """Check the op's regions, untouched rows and the tensor after y; return the program cache entries it added."""
    torch.manual_seed(seed)
    counts, offsets, rows = _layout(local_counts)
    rows = rows if y_rows is None else y_rows
    y = _tile(device, torch.randn(rows, hidden_dim), ttnn.bfloat8_b)
    after_y = _tile(device, torch.randn(rows, hidden_dim), ttnn.bfloat8_b)
    y_q = ttnn.to_torch(y).float()
    after_y_q = ttnn.to_torch(after_y).float()
    gammas_torch = [torch.randn(1, 1, 1, hidden_dim).to(torch.bfloat16) for _ in LOCAL_TO_GLOBAL]
    gammas = [_tile(device, gamma, ttnn.bfloat16) for gamma in gammas_torch]
    config = _norm_config(device)

    entries_before = device.num_program_cache_entries()
    out = ttnn.experimental.deepseek_prefill.routed_expert_rms_norm(
        y,
        _index(device, offsets),
        _index(device, counts),
        _index(device, LOCAL_TO_GLOBAL),
        gammas,
        epsilon=EPSILON,
        compute_kernel_config=config,
    )
    entries_added = device.num_program_cache_entries() - entries_before
    out_torch = ttnn.to_torch(out).float()
    assert torch.equal(ttnn.to_torch(y).float(), out_torch), "the op must write y in place"

    touched = torch.zeros(rows, dtype=torch.bool)
    for local, global_id in enumerate(LOCAL_TO_GLOBAL):
        region = slice(offsets[global_id], min(offsets[global_id] + _ceil_to_tile(counts[global_id]), rows))
        touched[region] = True
        if region.start >= region.stop:
            continue
        x = y_q[region]
        golden = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPSILON) * gammas_torch[local].float().reshape(-1)
        assert_with_pcc(golden, out_torch[region], pcc=PCC)
        reference = ttnn.rms_norm(
            _tile(device, x, ttnn.bfloat8_b), weight=gammas[local], epsilon=EPSILON, compute_kernel_config=config
        )
        assert_with_pcc(ttnn.to_torch(reference).float(), out_torch[region], pcc=PCC)
    assert torch.equal(out_torch[~touched], y_q[~touched]), "rows outside the local regions changed"
    assert torch.equal(ttnn.to_torch(after_y).float(), after_y_q), "the tensor after y changed"
    return entries_added


@pytest.mark.parametrize("hidden_dim", [8192, 33 * TILE], ids=["ergo_hidden", "tile_tails"])
@pytest.mark.parametrize(
    "local_counts",
    [
        [0, 1, 31, 32, 33, 2500, 64, 5],
        [33, 0, 8000, 1, 32, 31, 0, 100],
    ],
    ids=["edge_counts", "more_tile_rows_than_cores"],
)
def test_routed_expert_rms_norm(device, local_counts, hidden_dim):
    _run_and_check(device, local_counts, hidden_dim, seed=0)


def test_routed_expert_rms_norm_stops_at_y_end(device):
    local_counts = [64] * len(LOCAL_TO_GLOBAL)
    _, offsets, _ = _layout(local_counts)
    # y ends a tile into global expert 12's region; expert 15's lies wholly past it.
    _run_and_check(device, local_counts, 1024, seed=0, y_rows=offsets[12] + TILE)


def test_routed_expert_rms_norm_program_cache_hit(device):
    """A cache hit must read the new counts and buffers, not those of the miss."""
    device.enable_program_cache()
    # Same tile-row total: same y shape, same hash.
    assert _run_and_check(device, [0, 1, 31, 32, 33, 300, 64, 5], 1024, seed=0) == 1
    assert _run_and_check(device, [70, 3, 0, 96, 1, 32, 200, 33], 1024, seed=1) == 0


def _valid_args(device, *, y_dtype=ttnn.bfloat8_b, y_memory_config=ttnn.DRAM_MEMORY_CONFIG, gamma_width=256):
    """Small valid op arguments, with one knob per rejected case."""
    counts, offsets, rows = _layout([32] * len(LOCAL_TO_GLOBAL))
    return dict(
        y=_tile(device, torch.zeros(rows, 256), y_dtype, y_memory_config),
        expert_region_offsets=_index(device, offsets),
        expert_token_counts=_index(device, counts),
        global_expert_idx_table=_index(device, LOCAL_TO_GLOBAL),
        gammas=[_tile(device, torch.ones(1, gamma_width), ttnn.bfloat16) for _ in LOCAL_TO_GLOBAL],
    )


def test_y_must_be_bfloat8_b(device, expect_error):
    args = _valid_args(device, y_dtype=ttnn.bfloat16)
    with expect_error(RuntimeError, "y must be BFLOAT8_B"):
        ttnn.experimental.deepseek_prefill.routed_expert_rms_norm(**args, epsilon=EPSILON)


def test_y_must_be_dram_interleaved(device, expect_error):
    args = _valid_args(device, y_memory_config=ttnn.L1_MEMORY_CONFIG)
    with expect_error(RuntimeError, "y must be DRAM interleaved"):
        ttnn.experimental.deepseek_prefill.routed_expert_rms_norm(**args, epsilon=EPSILON)


def test_gamma_must_match_hidden_dim(device, expect_error):
    args = _valid_args(device, gamma_width=512)
    with expect_error(RuntimeError, "must be a single row of y's hidden_dim"):
        ttnn.experimental.deepseek_prefill.routed_expert_rms_norm(**args, epsilon=EPSILON)


def test_gammas_must_not_outnumber_idx_table(device, expect_error):
    args = _valid_args(device)
    args["global_expert_idx_table"] = _index(device, LOCAL_TO_GLOBAL[:-1])
    with expect_error(RuntimeError, "must not outnumber global_expert_idx_table entries"):
        ttnn.experimental.deepseek_prefill.routed_expert_rms_norm(**args, epsilon=EPSILON)


def test_offsets_and_counts_last_dim_must_match(device, expect_error):
    args = _valid_args(device)
    args["expert_token_counts"] = _index(device, [0] * (NUM_GLOBAL_EXPERTS + 1))
    with expect_error(RuntimeError, "must have the same last dimension"):
        ttnn.experimental.deepseek_prefill.routed_expert_rms_norm(**args, epsilon=EPSILON)
