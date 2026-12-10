# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""float32 operands and a float32 result.

- a float32 result under a 16-bit DEST (`widens`): the compute kernel packs a bfloat16 out ring and the writer widens
  each entry into the float32 result. It is exact: on every kernel path (the per-NEO regime on four NEOs, the
  shared regime, the multicast regime, the K split, the transposed-a spill, untilize_out) the float32 result
  equals the bfloat16 result of the same call, cast. The simulator cannot pack a float32 tile from a 16-bit DEST,
  so this is the path that runs at all;
- the transposed-a staging ring follows DEST's width (a float32 a is staged in bfloat16 under a 16-bit DEST);
- the resident regime never borrows a widened result's shard (the packer would write bfloat16 into float32 pages);
  a resident operand still is;
- float32 operands at a 32-bit DEST on the shared paths, each operand ring in its own tensor's format (mixed pairs);
- float32 operands under a 16-bit DEST are unpacked truncated to bfloat16 (tt-metal's JIT picks Float16_b as the
  source format there), except under an exponential activation (ROUNDED_ACTIVATIONS) or with `round_operands`,
  where the readers round them to nearest first: bit-exact against host rounding, for both operands and for one
  beside a bfloat16 operand;
- the widened op in one device session, before tt-metal's own to_layout.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.matmul.matmul_test_utils import (
    HIFI4,
    HIFI4_FP32,
    allocate,
    check,
    program_config,
    put,
    reference,
    run_program,
    sharded_memory_config,
)
from ttnn.operations.generated.matmul import matmul
from ttnn.operations.generated.matmul.axes import product_shape
from ttnn.operations.generated.matmul.matmul_program_artifacts import (
    THREAD_PLAN,
    blocking,
    out_ring_dtype,
    staged_dtype,
    widens,
)

F32, BF16 = ttnn.float32, ttnn.bfloat16


def _check(got, expected, pcc=0.999, rms=0.01):
    """`check` with the limits of a float32 result: the PCC and the relative RMS of the error."""
    check(got, expected, pcc, rms=rms)


def _put(t, device, dtype=F32, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return put(t, device, dtype, memory_config)


def _operands(device, a_shape, b_shape, seed=0, dtypes=(F32, F32), where_a=ttnn.DRAM_MEMORY_CONFIG):
    torch.manual_seed(seed)
    a, b = _put(torch.randn(a_shape), device, dtypes[0], where_a), _put(torch.randn(b_shape), device, dtypes[1])
    # The reference is taken on the operands as the device stores them.
    return ttnn.to_torch(a).double(), ttnn.to_torch(b).double(), a, b


def _run(a, b, out, config, **knobs):
    """The program's result as the device holds it, in its own dtype (the tests compare results bit for bit)."""
    return ttnn.to_torch(run_program(a, b, out, config, **knobs))


H, W = ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH

# id -> (a's shape, b's shape, knobs, what blocking must give: a subset of its keys)
PATHS = {
    # the per-NEO regime, four NEOs, 2 x 4 units (a 16-bit DEST holds 8 tiles), several K-chunks: two writer harts
    # widen
    "per_neo_plan4_2x4": (
        (1, 1, 256, 256),
        (1, 1, 256, 256),
        {"threads": THREAD_PLAN, "sub_block": (2, 4), "shared": False, "k_block_tiles": 2},
        {"sub_block_m": 2, "sub_block_n": 4, "num_k_blocks": 4},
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
    # the K split: the owner adds three bfloat16 partials, then widens
    "k_split4": ((1, 1, 32, 4096), (1, 1, 4096, 32), {"k_split": 4, "threads": (1, 1, 1)}, {"k_split": 4}),
    # transpose_a: a float32 a staged in bfloat16, partial sums spilled between K-chunks
    "transpose_a_spill": (
        (1, 1, 256, 128),
        (1, 1, 256, 64),
        {"transpose_a": True, "threads": THREAD_PLAN, "sub_block": (2, 2), "k_block_tiles": 2},
        {"staged": True},
    ),
}


SHARED_PATHS = ("shared", "mcast", "k_split4")


@pytest.mark.parametrize("name", list(PATHS))
def test_widened_result_is_exact(device, name):
    """A float32 result under a 16-bit DEST is the bfloat16 one, widened bit for bit, on every kernel path."""
    a_shape, b_shape, knobs, expected = PATHS[name]
    # The shared regime, the multicast regime and the K split take no float32 operand under a 16-bit DEST (the reader
    # rounds those in the per-NEO regime), so their widening is tested on bfloat16 operands: the out ring is bfloat16
    # either way.
    dtypes = (BF16, BF16) if name in SHARED_PATHS else (F32, F32)
    ra, rb, a, b = _operands(device, a_shape, b_shape, dtypes=dtypes)
    transpose_a = knobs.get("transpose_a", False)
    shape = product_shape(a_shape, b_shape, transpose_a)
    wide_out, narrow_out = allocate(device, shape, F32), allocate(device, shape, BF16)
    assert widens(wide_out, False) and not widens(wide_out, True) and not widens(narrow_out, False)
    assert out_ring_dtype(wide_out, False) == BF16 and out_ring_dtype(wide_out, True) == F32
    k = blocking(a, b, wide_out, False, **knobs)
    for key, value in expected.items():
        assert k[key] == value, (key, k[key])
    wide, narrow = _run(a, b, wide_out, HIFI4, **knobs), _run(a, b, narrow_out, HIFI4, **knobs)
    assert wide.dtype == torch.float32
    assert torch.equal(wide, narrow.float())
    _check(wide, reference(ra, rb, transpose_a), rms=0.02)


def test_staged_ring_follows_dest():
    class A:
        dtype = F32

    assert staged_dtype(A, True) == F32 and staged_dtype(A, False) == BF16


def test_widened_untilize_out(device):
    """untilize_out: a row-major float32 result under a 16-bit DEST: each untilized entry is widened, then its rows
    stored."""
    ra, rb, a, b = _operands(device, (1, 1, 64, 64), (1, 1, 64, 128))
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
    wide = matmul(
        a, b, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, program_config=pc, compute_kernel_config=HIFI4
    )
    narrow = matmul(
        a,
        b,
        memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
        program_config=pc,
        dtype=BF16,
        compute_kernel_config=HIFI4,
    )
    assert wide.layout == ttnn.ROW_MAJOR_LAYOUT and wide.dtype == F32
    assert torch.equal(ttnn.to_torch(wide), ttnn.to_torch(narrow).float())
    _check(ttnn.to_torch(wide), reference(ra, rb), rms=0.02)


def test_widened_result_is_never_resident(device):
    """The resident regime: a height-sharded float32 result under a 16-bit DEST is stored by the writer, not packed in
    place; a's bfloat16 height shard is still consumed in place, a float32 one too unless its reader rounds it."""
    where = sharded_memory_config(H, (32, 128), 4)
    ra, rb, a, b = _operands(device, (1, 1, 128, 128), (1, 1, 128, 96), dtypes=(BF16, BF16), where_a=where)
    out = allocate(device, (1, 1, 128, 96), F32, sharded_memory_config(H, (32, 96), 4))
    assert blocking(a, b, out, False, local=True)["resident"] == {"a"}
    assert "out" in blocking(a, b, out, True, local=True)["resident"]
    a32 = _put(ttnn.to_torch(a).float(), device, F32, where)
    assert "a" not in blocking(a32, b, out, False, round_operands=True)["resident"]
    assert "a" in blocking(a32, b, out, False, local=True)["resident"]
    assert "a" in blocking(a32, b, out, True, local=True)["resident"]
    _check(_run(a, b, out, HIFI4, local=True), reference(ra, rb), rms=0.02)
    _check(_run(a, b, out, HIFI4_FP32, local=True), reference(ra, rb))


@pytest.mark.parametrize("dtypes", [(F32, F32), (F32, BF16), (BF16, F32)], ids=["f32_f32", "f32_bf16", "bf16_f32"])
@pytest.mark.parametrize("name", ["shared", "mcast", "k_split4"])
def test_float32_operands_wide_dest(device, name, dtypes):
    """Each operand ring in its own tensor's format, on the shared paths, at a 32-bit DEST."""
    a_shape, b_shape, knobs, _ = PATHS[name]
    ra, rb, a, b = _operands(device, a_shape, b_shape, dtypes=dtypes)
    out = allocate(device, product_shape(a_shape, b_shape), F32)
    _check(_run(a, b, out, HIFI4_FP32, **knobs), reference(ra, rb), rms=0.003)


def _truncated(x):
    return (x.view(torch.int32) & ~0xFFFF).view(torch.float32)


def _rounded(x):
    """x to nearest bfloat16, ties away from zero (0x8000 added to the magnitude bits), as float32: the readers'."""
    bits = (x.view(torch.int32).to(torch.int64) + 0x8000) & 0xFFFF0000
    return bits.to(torch.int32).view(torch.float32)


def test_float32_operands_narrow_dest_truncate(device):
    """Without an activation of ROUNDED_ACTIVATIONS the unpacker truncates float32 operands to bfloat16 under a 16-bit
    DEST (the JIT's Float16_b source format for Float32): the result equals that of host-truncated operands."""
    torch.manual_seed(1)
    ta, tb = torch.randn(1, 1, 64, 256), torch.randn(1, 1, 256, 64)
    raw = matmul(_put(ta, device), _put(tb, device), compute_kernel_config=HIFI4)
    cut = matmul(_put(_truncated(ta), device), _put(_truncated(tb), device), compute_kernel_config=HIFI4)
    assert torch.equal(ttnn.to_torch(raw), ttnn.to_torch(cut))


def test_float32_operands_narrow_dest_round(device):
    """Rounding forced (`round_operands`): the readers round float32 operands to nearest under a 16-bit DEST, so the
    result equals, bit for bit, that of operands rounded on the host, and not that of truncated ones."""
    torch.manual_seed(1)
    ta, tb = torch.randn(1, 1, 64, 256), torch.randn(1, 1, 256, 64)
    out = lambda: allocate(device, (1, 1, 64, 64), BF16)  # noqa: E731
    raw = _run(_put(ta, device), _put(tb, device), out(), HIFI4, round_operands=True)
    rounded = _run(_put(_rounded(ta), device), _put(_rounded(tb), device), out(), HIFI4, round_operands=True)
    cut = _run(_put(_truncated(ta), device), _put(_truncated(tb), device), out(), HIFI4, round_operands=True)
    assert torch.equal(raw, rounded)
    assert not torch.equal(raw, cut)


@pytest.mark.parametrize("activation", ["sinh", "exp"])
def test_rounded_activation_rounds(device, activation):
    """The public op rounds float32 operands under a 16-bit DEST when the call applies an activation of
    ROUNDED_ACTIVATIONS: the result is that of host-rounded operands (rounding them again keeps them)."""
    torch.manual_seed(3)
    ta, tb = torch.randn(1, 1, 32, 64) * 0.5, torch.randn(1, 1, 64, 32)
    go = lambda x, y: ttnn.to_torch(  # noqa: E731
        matmul(_put(x, device), _put(y, device), activation=activation, compute_kernel_config=HIFI4)
    )
    assert torch.equal(go(ta, tb), go(_rounded(ta), _rounded(tb)))
    assert not torch.equal(go(ta, tb), go(_truncated(ta), _truncated(tb)))


@pytest.mark.parametrize("dtypes", [(F32, BF16), (BF16, F32)], ids=["a_f32", "b_f32"])
@pytest.mark.parametrize(
    "shape",
    [((1, 1, 64, 256), (1, 1, 256, 128)), ((1, 1, 50, 70), (1, 1, 70, 40)), ((1, 1, 32, 64), (64,))],
    ids=["aligned", "k_tail", "vector_b"],
)
def test_mixed_operands_narrow_dest_round(device, dtypes, shape):
    """One float32 operand beside a bfloat16 one under a 16-bit DEST, rounding forced: only the float32 ring is
    rounded (in0 or in1; with K padding the rounding follows the zeroing; a vector b is in0), bit-exact against host
    rounding."""
    torch.manual_seed(2)
    ta, tb = torch.randn(shape[0]), torch.randn(shape[1])
    result = product_shape(shape[0], shape[1])
    # the same dtypes (the same regime and summation order), operands rounded on the host: rounding them again keeps
    # them
    raw = _run(
        put(ta, device, dtypes[0]),
        put(tb, device, dtypes[1]),
        allocate(device, result, BF16),
        HIFI4,
        round_operands=True,
    )
    # (the bfloat16 operand as given: the host's own conversion, the same in both calls)
    host = lambda x, dt: _rounded(x) if dt == F32 else x  # noqa: E731
    rne = _run(
        put(host(ta, dtypes[0]), device, dtypes[0]),
        put(host(tb, dtypes[1]), device, dtypes[1]),
        allocate(device, result, BF16),
        HIFI4,
        round_operands=True,
    )
    assert torch.equal(raw, rne)


def test_widened_in_one_device_session(device):
    """A 32-bit-DEST float32 program, the widened one, tt-metal's to_layout of its result, and the widened one again."""
    ra, rb, a, b = _operands(device, (1, 1, 128, 512), (1, 1, 512, 128))
    expected = reference(ra, rb)
    _check(ttnn.to_torch(matmul(a, b, compute_kernel_config=HIFI4_FP32)), expected)
    out = matmul(a, b, compute_kernel_config=HIFI4)
    _check(ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)), expected, rms=0.02)
    _check(ttnn.to_torch(matmul(a, b, compute_kernel_config=HIFI4)), expected, rms=0.02)


def test_rounded_in_one_device_session(device):
    """The rounding readers (they leave clean lines of the rings in their harts' caches), tt-metal's to_layout of the
    result, a program that does not round, and the rounding one again, in one device session."""
    torch.manual_seed(4)
    ta, tb = torch.randn(1, 1, 64, 128) * 0.25, torch.randn(1, 1, 128, 64)
    a, b = _put(ta, device), _put(tb, device)
    expected = ttnn.to_torch(
        matmul(_put(_rounded(ta), device), _put(_rounded(tb), device), activation="exp", compute_kernel_config=HIFI4)
    )
    out = matmul(a, b, activation="exp", compute_kernel_config=HIFI4)
    assert torch.equal(ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)), expected)
    _check(ttnn.to_torch(matmul(a, b, compute_kernel_config=HIFI4_FP32)), reference(ta, tb), rms=0.003)
    assert torch.equal(ttnn.to_torch(matmul(a, b, activation="exp", compute_kernel_config=HIFI4)), expected)
