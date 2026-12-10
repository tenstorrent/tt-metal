# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The handshake quantum / DEST group of regime `interleaved_stream`, chosen per call (stream_sync_tiles():
STREAM_GROUPS on the L1 plan, NARROW_DRAM_GROUPS for narrow MX pages on a DRAM-bound plan).

1. The host's choice for each dtype and placement (and SYNC_TILES where it must not change: bfloat16 and wide MX
   pages in DRAM, float32 at 4 tiles per NEO, a vector-unit activation list).
2. Every grouped call equals the same call at one tile per group, bit for bit: the per-element add is unchanged, only
   the handshake and DEST grouping differ, including a NEO share that is not a whole number of groups.
3. The strided split (STRIDED_SPLIT) on a DRAM stream, against the contiguous split.
4. One device session: a program before, a tt-metal program (to_layout) after a grouped call.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config
from ttnn.operations.generated.add.add_program_artifacts import (
    SYNC_TILES,
    core_set_for,
    create_program_artifacts,
)

DEST16 = ttnn.ComputeConfigDescriptor(
    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=False
)
PLACE = {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}

# id -> (shape, dtype, placement, the group stream_sync_tiles() chooses)
CASES = {
    "bf16_l1_9_per_neo": ((1, 2, 33600), ttnn.bfloat16, "l1", 4),
    "bf16_l1_6_per_neo": ((1, 1, 3072, 256), ttnn.bfloat16, "l1", 2),
    "bf16_l1_4_per_neo": ((1, 1, 2048, 256), ttnn.bfloat16, "l1", 2),
    "bf16_l1_3_per_neo": ((1, 1, 1536, 256), ttnn.bfloat16, "l1", SYNC_TILES),
    "fp32_l1_9_per_neo": ((1, 2, 33600), ttnn.float32, "l1", 4),
    "fp32_l1_4_per_neo": ((1, 1, 2048, 256), ttnn.float32, "l1", SYNC_TILES),
    "mxfp8_l1_4_per_neo": ((1, 1, 2048, 256), ttnn.mxfp8_e4m3, "l1", 2),
    "mxint2_dram": ((1, 2, 33600), ttnn.mxint2, "dram", 4),
    "mxfp4_dram": ((1, 2, 33600), ttnn.mxfp4, "dram", 2),
    "mxfp8_dram": ((1, 2, 33600), ttnn.mxfp8_e4m3, "dram", SYNC_TILES),
    "bf16_dram": ((1, 2, 33600), ttnn.bfloat16, "dram", SYNC_TILES),
}


def _operands(device, shape, dtype, placement):
    torch.manual_seed(0)
    return tuple(
        ttnn.from_torch(
            torch.randn(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=PLACE[placement]
        )
        for _ in range(3)
    )


def _compute_sync_tiles(spec):
    compute = next(k for k in spec.kernels if k.unique_id == "compute")
    return compute.compile_time_args["sync_tiles"]


@pytest.mark.parametrize("case", list(CASES))
def test_group_equals_per_tile(device, case):
    """The chosen group (pinned) and its result, bit-equal to one tile per group."""
    shape, dtype, placement, group = CASES[case]
    a, b, out = _operands(device, shape, dtype, placement)
    config, core_set = default_compute_kernel_config(), core_set_for(device)
    # the stream's group (L1-interleaved calls run in place by default, so the regime is pinned)
    stream = {"regime": "interleaved_stream"}
    spec, _, _ = create_program_artifacts(a, b, out, config, core_set=core_set, **stream)
    assert _compute_sync_tiles(spec) == group, f"{case}: group {_compute_sync_tiles(spec)}, expected {group}"
    _dispatch(a, b, out, config, core_set, **stream)
    grouped = ttnn.to_torch(out).double()
    _dispatch(a, b, out, config, core_set, sync_tiles=1, **stream)
    per_tile = ttnn.to_torch(out).double()
    assert torch.equal(grouped, per_tile)
    # and the sum itself (bfloat16 / float32 operands; MX operands are graded in test_add_mx_operands.py)
    if dtype in (ttnn.bfloat16, ttnn.float32):
        exact = ttnn.to_torch(a).double() + ttnn.to_torch(b).double()
        rtol = 0.0 if dtype == ttnn.float32 else 2**-8  # float32: exact (one rounding); bfloat16: within 1 ulp
        want = exact.float().double() if dtype == ttnn.float32 else exact
        assert torch.allclose(grouped, want, rtol=rtol, atol=1e-30 if dtype == ttnn.float32 else 1e-6)


def test_group_at_16_bit_dest(device):
    """bfloat16 at the 16-bit DEST, L1, 9 tiles per NEO: group 4 (the 16-bit FPU DEST group is 8), bit-equal to one
    tile per group, through the public entry point."""
    a, b, _ = _operands(device, (1, 2, 33600), ttnn.bfloat16, "l1")
    grouped = ttnn.to_torch(add(a, b, compute_kernel_config=DEST16)).double()
    out = ttnn.from_torch(
        torch.zeros(1, 2, 33600),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    _dispatch(a, b, out, DEST16, core_set_for(device), sync_tiles=1)
    assert torch.equal(grouped, ttnn.to_torch(out).double())


def test_no_group_with_a_vector_unit_list(device):
    """A list on an operand or a non-RELU list on the sum keeps SYNC_TILES; one RELU on the sum (the packer) groups."""
    a, b, out = _operands(device, (1, 2, 33600), ttnn.bfloat16, "l1")
    config, core_set = default_compute_kernel_config(), core_set_for(device)
    for acts, group in ((((), ("silu",), ()), SYNC_TILES), ((("tanh",), (), ()), SYNC_TILES), ((("relu",), (), ()), 4)):
        spec, _, _ = create_program_artifacts(
            a, b, out, config, core_set=core_set, activations=acts, regime="interleaved_stream"
        )
        assert _compute_sync_tiles(spec) == group, acts
    relu = ttnn.to_torch(add(a, b, activations=[ttnn.UnaryOpType.RELU])).double()
    want = torch.relu(ttnn.to_torch(add(a, b)).double())
    assert torch.equal(relu, want)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.mxfp8_e4m3], ids=["bf16", "mxfp8"])
def test_strided_split(device, dtype):
    """The strided split (cluster k of N takes pages k, k + N, ...) equals the contiguous split."""
    a, b, out = _operands(device, (1, 2, 33600), dtype, "dram")
    config, core_set = default_compute_kernel_config(), core_set_for(device)
    _dispatch(a, b, out, config, core_set, strided=True)
    strided = ttnn.to_torch(out).double()
    _dispatch(a, b, out, config, core_set, strided=False)
    assert torch.equal(strided, ttnn.to_torch(out).double())


def test_session_between_programs(device):
    """A program before, a grouped call, a tt-metal program (to_layout) after, in one session."""
    a, b, _ = _operands(device, (1, 1, 2048, 256), ttnn.bfloat16, "dram")
    before = ttnn.to_torch(add(a, b)).double()  # DRAM: one tile per group
    la, lb, _ = _operands(device, (1, 1, 2048, 256), ttnn.bfloat16, "l1")  # the same values (one seed), in L1
    out = add(la, lb)  # L1, 4 tiles per NEO: group 2
    rm = ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)).double()
    assert torch.equal(rm, before)
