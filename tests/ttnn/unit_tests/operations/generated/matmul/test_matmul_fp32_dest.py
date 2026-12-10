# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The float32 accumulator (`fp32_dest_acc_en=True`, a 32-bit DEST).

- every kernel path at a 32-bit DEST, pinned through the planning knobs of `create_program_artifacts`: the per-NEO
  regime on four NEOs with a 2 x 2 unit (the whole of DEST at 4 tiles), the shared regime's strips, the multicast
  regime's strips, the K split with an even and an odd number of float32 partials (FPU add from a float32 ring),
  the transposed-a path spilling float32 partial sums between K-chunks, the resident regime's shards,
  untilize_out, an activation on the finished float32 sum;
- the DEST cap: a unit of 8 tiles is refused at 32 bits and taken at 16;
- that the accumulator really is wider: on K = 4096 its error is below the 16-bit one;
- the op at a 32-bit DEST in one device session with another program and one of tt-metal's own after it.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.matmul.matmul_test_utils import (
    HIFI4,
    HIFI4_FP32,
    allocate,
    allocate_result,
    check,
    program_config,
    put,
    random_operands,
    read,
    read_untilized,
    reference,
    relative_rms,
    run_program,
    sharded_memory_config,
)
from ttnn.operations.generated.matmul import matmul
from ttnn.operations.generated.matmul.matmul_program_artifacts import THREAD_PLAN, blocking, compute_unpack_modes


def _check(got, expected, pcc=0.999, rms=0.01):
    """`check` with the limits of a 32-bit accumulator: the PCC and the relative RMS of the error."""
    check(got, expected, pcc, rms=rms)


H, W = ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH

# id -> (a's shape, b's shape, knobs, what blocking must give: a subset of its keys)
PATHS = {
    # the per-NEO regime, four NEOs, 2 x 2 units: the whole 32-bit DEST, several K-chunks
    "per_neo_plan4_2x2": (
        (1, 1, 256, 256),
        (1, 1, 256, 256),
        {"threads": THREAD_PLAN, "sub_block": (2, 2), "shared": False, "k_block_tiles": 2},
        {"sub_block_m": 2, "sub_block_n": 2, "num_k_blocks": 4},
    ),
    # the shared regime: union strips in ALL rings, 2 x 2 rounds
    "shared": (
        (1, 1, 256, 128),
        (1, 1, 128, 256),
        {"threads": THREAD_PLAN, "max_clusters": 1, "sub_block": (1, 2), "shared": (2, 2)},
        {},
    ),
    # the multicast regime: multicast strips over the 8 x 4 grid
    "mcast": (
        (1, 1, 256, 256),
        (1, 1, 256, 256),
        {"mcast": (8, 4), "threads": (2, 1, 1), "shared": (1, 1), "sub_block": (1, 2)},
        {},
    ),
    # the K split: three partials (an odd last one, added through dest reuse) and two (one pair)
    "k_split4": ((1, 1, 32, 4096), (1, 1, 4096, 32), {"k_split": 4, "threads": (1, 1, 1)}, {"k_split": 4}),
    "k_split3_unit2": (
        (1, 1, 64, 1536),
        (1, 1, 1536, 64),
        {"k_split": 3, "threads": (1, 1, 1), "sub_block": (2, 2)},
        {"k_split": 3},
    ),
}


@pytest.mark.parametrize("name", list(PATHS))
def test_fp32_dest_paths(device, name):
    a_shape, b_shape, knobs, expected = PATHS[name]
    ta, tb, a, b = random_operands(device, a_shape, b_shape)
    out = allocate_result(a, b)
    k = blocking(a, b, out, True, **knobs)
    for key, value in expected.items():
        assert k[key] == value, (key, k[key])
    _check(read(run_program(a, b, out, HIFI4_FP32, **knobs)), reference(ta, tb))


@pytest.mark.parametrize(
    "knobs",
    [{"k_block_tiles": 2, "shared": False}, {"threads": THREAD_PLAN, "sub_block": (2, 2), "k_block_tiles": 2}],
    ids=["one_neo", "plan4_2x2"],
)
def test_fp32_dest_transpose_a_spills(device, knobs):
    """transpose_a: the unit's float32 partial sums are packed and reloaded between K-chunks."""
    ta, tb, a, b = random_operands(device, (1, 1, 256, 128), (1, 1, 256, 64))
    out = allocate(device, (1, 1, 128, 64))
    k = blocking(a, b, out, True, transpose_a=True, **knobs)
    assert k["staged"] and k["num_k_blocks"] > 1
    got = read(run_program(a, b, out, HIFI4_FP32, transpose_a=True, **knobs))
    _check(got, reference(ta, tb, transpose_a=True))


def test_fp32_dest_resident(device):
    """The resident regime: a height-sharded a consumed in place, at a 32-bit DEST."""
    where = sharded_memory_config(H, (32, 128), 4)
    torch.manual_seed(0)
    ta, tb = torch.randn((1, 1, 128, 128), dtype=torch.bfloat16), torch.randn((1, 1, 128, 96), dtype=torch.bfloat16)
    a, b = put(ta, device, memory_config=where), put(tb, device)
    out = allocate(device, (1, 1, 128, 96))
    assert set(blocking(a, b, out, True, local=True)["resident"]) == {"a"}
    _check(read(run_program(a, b, out, HIFI4_FP32, local=True)), reference(ta, tb))


def test_fp32_dest_untilize_out_split_k(device):
    """A row-major result (untilize_out) of a K split: the owner adds the float32 partials, then packs untilized
    into a bfloat16 row-major result."""
    ta, tb, a, b = random_operands(device, (1, 1, 32, 1024), (1, 1, 1024, 64))
    out = allocate(
        device, (1, 1, 32, 64), memory_config=sharded_memory_config(W, (32, 64), 1), layout=ttnn.ROW_MAJOR_LAYOUT
    )
    got = read(run_program(a, b, out, HIFI4_FP32, k_split=4, threads=(1, 1, 1), sub_block=(1, 2)))
    _check(got, reference(ta, tb))


def test_fp32_dest_untilize_out_public(device):
    ta, tb, a, b = random_operands(device, (1, 1, 64, 64), (1, 1, 64, 128))
    pc = program_config(
        "1d",
        compute_with_storage_grid_size=(2, 1),
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=2,
        per_core_N=2,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
        untilize_out=True,
    )
    out = matmul(
        a, b, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, program_config=pc, compute_kernel_config=HIFI4_FP32
    )
    assert out.layout == ttnn.ROW_MAJOR_LAYOUT
    _check(read(out), reference(ta, tb))


@pytest.mark.parametrize("activation", ["gelu", "silu", "sigmoid"])
def test_fp32_dest_activation(device, activation):
    """The activation acts on the finished 32-bit sum, then the one rounding into bfloat16."""
    ta, tb, a, b = random_operands(device, (1, 1, 128, 512), (1, 1, 512, 128))
    got = read(matmul(a, b, activation=activation, compute_kernel_config=HIFI4_FP32))
    _check(got, reference(ta, tb, activation=activation), pcc=0.998, rms=0.07)


def test_fp32_dest_cap(device, expect_error):
    """DEST holds 4 tiles at 32 bits: a 2 x 4 unit is refused there and taken at 16 bits; the kernel's dest_limit and
    the float32 rings' unpack modes follow the flag."""
    _, _, a, b = random_operands(device, (1, 1, 64, 128), (1, 1, 128, 128))
    out = allocate(device, (1, 1, 64, 128))
    with expect_error(ValueError, "and fit DEST"):
        blocking(a, b, out, True, sub_block=(2, 4))
    assert blocking(a, b, out, False, sub_block=(2, 4))["sub_block_m"] == 2
    derived = blocking(a, b, out, True)
    assert derived["sub_block_m"] * derived["sub_block_n"] <= 4
    ring = ttnn.experimental.DataflowBufferSpec(
        unique_id="partials_in", entry_size=4096, num_entries=2, data_format_metadata=ttnn.float32
    )
    assert compute_unpack_modes([ring], True) == {"partials_in": ttnn.experimental.UnpackMode.UnpackToSrc}
    assert compute_unpack_modes([ring], False) == {}


def test_fp32_dest_is_wider_on_long_k(device):
    """A K of 128 tiles (64 x 4096 x 64): the 32-bit accumulator's error is below the 16-bit one's."""
    ta, tb, a, b = random_operands(device, (1, 1, 64, 4096), (1, 1, 4096, 64), 42)
    expected = reference(ta, tb)
    wide = read(matmul(a, b, compute_kernel_config=HIFI4_FP32))
    narrow = read(matmul(a, b, compute_kernel_config=HIFI4))
    _check(wide, expected)
    assert relative_rms(wide, expected) < relative_rms(narrow, expected), (
        relative_rms(wide, expected),
        relative_rms(narrow, expected),
    )


def test_fp32_dest_in_one_device_session(device):
    """A 16-bit program before, the 32-bit one, tt-metal's to_layout after it, and the 32-bit one again."""
    ta, tb, a, b = random_operands(device, (1, 1, 128, 1024), (1, 1, 1024, 128))
    expected = reference(ta, tb)
    _check(read(matmul(a, b, compute_kernel_config=HIFI4)), expected, pcc=0.998, rms=0.07)
    out = matmul(a, b, compute_kernel_config=HIFI4_FP32)
    _check(read_untilized(out), expected)
    _check(read(matmul(a, b, transpose_b=False, compute_kernel_config=HIFI4_FP32)), expected)
