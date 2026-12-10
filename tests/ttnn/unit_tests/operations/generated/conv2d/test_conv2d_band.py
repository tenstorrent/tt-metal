# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""A window gathered from a band of input rows that each cluster stages once (regime BAND).

1. An input that is not sharded: interleaved in DRAM or in L1, or on the host (put in DRAM by the op), flattened or
   as [N, H, W, C]. A window larger than one position is gathered from the band (halo included); a 1x1 window
   straight from the source. The output is in DRAM where the call goes through DRAM, else height-sharded in L1.
   Plans pinned to several M groups, so that bands of neighbouring clusters overlap by their halo.
2. A band staged from a height-sharded input in short reads (Plan.band_chunked, CONV2D_BAND_CHUNK). The rule that
   builds the path is opened to every banded plan and the read size shortened, so that a small call stages its band
   in many reads: shard boundaries inside a band and inside a thread's share, batches (bands that span images),
   edges, a stride, 48 channels (TAPS), plans of several M and N groups, and a share longer than band_stage_batch
   (the barrier inside the staging loop). And one device session with tt-metal programs around the op.
3. The reader's lean issue path (`lean_gather`): which gathers take it, and the values of band gathers by runs of
   adjacent sticks on it.
"""

import importlib
from types import SimpleNamespace

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.conv2d.conv2d_test_utils import (
    RESNET_PCC,
    assert_close,
    call_arguments,
    check_model_call,
    compute_config,
    put,
    random_values,
    resnet_call,
    torch_conv2d,
)
from ttnn.operations._op_placement import memory_axes
from ttnn.operations.generated.conv2d import conv2d_padgrid as padgrid
from ttnn.operations.generated.conv2d import conv2d_program_artifacts as artifacts
from ttnn.operations.generated.conv2d import planning
from ttnn.operations.generated.conv2d.conv2d import _run

impl = importlib.import_module(
    "ttnn.operations.generated.conv2d.conv2d"
)  # the module; the package exports the function

# --- 1. inputs that are not sharded ---------------------------------------------------------------------------------

# (n, h, w, c_in, c_out, kernel, stride, padding, where the input is, nhwc, pinned plan or None)
CASES = {
    "dram_3x3_s1": (1, 12, 10, 64, 64, (3, 3), (1, 1), (1, 1), "DRAM", False, None),
    "dram_3x3_s1_4_groups": (
        1,
        20,
        20,
        64,
        64,
        (3, 3),
        (1, 1),
        (1, 1),
        "DRAM",
        True,
        {"g_m": 4, "rounds_per_group": 1},
    ),
    "host_nhwc_3x3_s2": (1, 20, 18, 32, 96, (3, 3), (2, 2), (1, 1), "host", True, None),
    "l1_3x3_s1_2x2": (
        1,
        16,
        16,
        32,
        64,
        (3, 3),
        (1, 1),
        (1, 1),
        "L1",
        False,
        {"g_m": 2, "g_n": 2, "rounds_per_group": 1},
    ),
    "dram_1x1_s1": (1, 9, 9, 64, 128, (1, 1), (1, 1), (0, 0), "DRAM", False, None),
    "host_nhwc_1x1_s2": (1, 15, 14, 64, 64, (1, 1), (2, 2), (0, 0), "host", True, None),
    # K_t = 9 x 16 = 144 > 127: the window and the weight slice each in a low and a high ring (k_ring_split_tiles)
    "dram_3x3_512_k_split": (1, 8, 8, 512, 96, (3, 3), (1, 1), (1, 1), "DRAM", True, None),
}


def _pinned(plan, pinned):
    """`plan` with the fields `pinned` names; every round goes to the M groups there are unless it says otherwise."""
    fields = dict(
        geo=plan.geo,
        threads=plan.threads,
        g_m=plan.g_m,
        g_n=plan.g_n,
        rounds_per_group=plan.rounds_per_group,
        m_b=plan.m_b,
        out_dram=plan.out_dram,
    )
    fields.update(pinned)
    if "rounds_per_group" not in pinned:
        rounds = artifacts.Plan(**{**fields, "rounds_per_group": 1}).num_rounds
        fields["rounds_per_group"] = -(-rounds // fields["g_m"])
    plan = artifacts.Plan(**fields)
    assert plan.g_m * plan.rounds_per_group >= plan.num_rounds
    return plan


@pytest.mark.parametrize("fp32_dest_acc_en", [True, False])
@pytest.mark.parametrize("case", list(CASES))
def test_band(device, case, fp32_dest_acc_en):
    n, h, w, c_in, c_out, kernel, stride, padding, where, nhwc, pinned = CASES[case]
    x, wt, b = random_values(n, h, w, c_in, c_out, kernel, nhwc=nhwc)
    arguments = call_arguments(
        device, put(x, where, device), wt, b, n, h, w, stride, padding, compute_config=compute_config(fp32_dest_acc_en)
    )
    plan = planning.plan_of(**arguments)
    assert plan.geo.banded == (kernel != (1, 1)), plan.geo
    if pinned:
        plan = _pinned(plan, pinned)
    out, dims, _ = _run(arguments, plan=plan)
    expected = torch_conv2d(x.reshape(n, h, w, c_in), wt, b, stride, padding)
    assert tuple(out.shape) == tuple(expected.shape)
    is_matmul = kernel == (1, 1) and stride == (1, 1)
    placed = memory_axes(out)
    if where != "L1" and not is_matmul:
        assert placed == {"memory_config": "DRAM", "sharding": "interleaved"}, placed
    elif where == "L1":
        assert placed == {"memory_config": "L1", "sharding": "height"}, placed
    assert_close(ttnn.to_torch(out), expected, fp32_dest_acc_en)


# --- 2. a band staged from a height-sharded input in short reads ----------------------------------------------------

# (n, h, w, c_in, c_out, kernel, stride, sticks a shard, pinned plan fields or None, bytes a staging read)
CHUNKED = {
    # 392 sticks in 8 shards of 49: every band crosses shards mid-row; 4 M groups, bands overlap by their halo
    "b2_14x14_64_gm4": (2, 14, 14, 64, 64, (3, 3), (1, 1), 49, {"g_m": 4, "g_n": 1, "rounds_per_group": 1}, 256),
    # 2 x 2 clusters, one-stick reads
    "16x16_32_2x2": (1, 16, 16, 32, 64, (3, 3), (1, 1), 40, {"g_m": 2, "g_n": 2, "rounds_per_group": 1}, 64),
    # a stride of 2 over two images (a per-stick gather from the band)
    "s2_b2_20x18_32": (2, 20, 18, 32, 96, (3, 3), (2, 2), 100, None, 128),
    # 48 channels (TAPS): 96-byte sticks
    "12x12_48": (1, 12, 12, 48, 64, (3, 3), (1, 1), 30, None, 192),
    # one M group on two N groups: the band is the whole input (1,600 sticks), a thread's share 400 one-stick reads,
    # more than band_stage_batch (256 on two clusters): the barrier inside the loop
    "b4_20x20_32_gm1": (4, 20, 20, 32, 64, (3, 3), (1, 1), 250, {"g_m": 1, "g_n": 2}, 64),
    # the plan the op picks for 256 channels on one image (several N groups), shards of half an image row
    "14x14_256": (1, 14, 14, 256, 256, (3, 3), (1, 1), 7, None, 1024),
}


@pytest.fixture
def chunked_staging(monkeypatch):
    """Opens the rule to every banded plan on a sharded input, with reads of the size a test asks for. These tests pin
    plans of the op's own split from what the rule answers, so the rule runs without PADGRID, which would take some
    of their calls."""
    monkeypatch.setattr(padgrid, "PADGRID", False)
    monkeypatch.setattr(artifacts, "BAND_CHUNK_MIN_STAGED_BYTES", 0)
    return lambda read_bytes: monkeypatch.setattr(artifacts, "BAND_READ_BYTES", read_bytes)


def _chunked_call(device, n, h, w, c_in, c_out, kernel, stride, shard_rows, seed=0):
    """(arguments, reference) of a call on an input height-sharded in L1 in shards of `shard_rows` sticks, the window
    padded to keep the image's size at stride 1, a 16-bit accumulator."""
    x, wt, b = random_values(n, h, w, c_in, c_out, kernel, seed=seed)
    padding = (kernel[0] // 2, kernel[1] // 2)
    arguments = call_arguments(
        device,
        put(x, f"L1/rows={shard_rows}", device),
        wt,
        b,
        n,
        h,
        w,
        stride,
        padding,
        compute_config=compute_config(False),
    )
    return arguments, torch_conv2d(x.reshape(n, h, w, c_in), wt, b, stride, padding)


def _check_chunked(got, expected):
    assert tuple(got.shape) == tuple(expected.shape)
    assert_close(got, expected, False)


@pytest.mark.parametrize("case", list(CHUNKED))
def test_chunked_staging(case, device, monkeypatch, chunked_staging):
    n, h, w, c_in, c_out, kernel, stride, shard_rows, pinned, read_bytes = CHUNKED[case]
    chunked_staging(read_bytes)
    arguments, expected = _chunked_call(device, n, h, w, c_in, c_out, kernel, stride, shard_rows)
    plan = planning.plan_of(**arguments)
    if pinned:
        plan = _pinned(plan, pinned)
    assert plan.geo.banded and plan.geo.source == "shard" and plan.band_chunked, plan.knobs()
    if case == "b4_20x20_32_gm1":
        share = -(-plan.band_sticks // plan.threads.readers)
        reads = -(-share * plan.geo.stick_bytes // max(read_bytes, plan.geo.stick_bytes))
        assert reads > plan.band_stage_batch, (reads, plan.band_stage_batch)
    # the reader the program is built with: the chunked staging, with the read size of this case
    built = {}
    real = impl.create_program_artifacts

    def spy(*a, **k):
        spec, run_args, indices = real(*a, **k)
        reader = next(kernel for kernel in spec.kernels if kernel.unique_id == "reader")
        built["defines"] = dict(reader.compiler_options.defines)
        built["args"] = dict(reader.compile_time_args)
        return spec, run_args, indices

    monkeypatch.setattr(impl, "create_program_artifacts", spy)
    out = _run(arguments, plan=plan)[0]
    assert built["defines"].get("CONV2D_BAND_CHUNK") == "1" and built["args"]["band_read_bytes"] == read_bytes, built
    _check_chunked(ttnn.to_torch(out), expected)


def test_chunked_staging_session(device, chunked_staging):
    """One session: tt-metal's softmax, the op with a chunked staging twice (2 x 2 clusters), tt-metal's untilize of
    each output, then of a tensor of its own (exact)."""
    chunked_staging(128)
    t = ttnn.from_torch(torch.randn(1, 1, 64, 64).to(torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    ttnn.to_torch(ttnn.experimental.quasar.softmax(t, dim=-1))
    for seed in (0, 1):
        arguments, expected = _chunked_call(device, 2, 16, 16, 64, 64, (3, 3), (1, 1), 100, seed=seed)
        plan = _pinned(planning.plan_of(**arguments), {"g_m": 2, "g_n": 2})
        assert plan.band_chunked
        out = _run(arguments, plan=plan)[0]
        rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
        _check_chunked(ttnn.to_torch(ttnn.from_device(rm)), expected)
    neg = torch.randn(1, 1, 64, 64).to(torch.bfloat16)
    rm = ttnn.to_layout(ttnn.from_torch(neg, layout=ttnn.TILE_LAYOUT, device=device), ttnn.ROW_MAJOR_LAYOUT)
    assert torch.equal(ttnn.to_torch(rm).to(torch.bfloat16), neg)


# --- 3. the reader's lean issue path --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stick, stride_w, pitch, from_band, dense, expected",
    [
        (128, 1, 128, True, False, True),  # runs of adjacent sticks from the band
        (1024, 1, 1024, True, False, True),
        (2048, 1, 2048, True, False, False),  # a stick of 2 KB or more from the band keeps the general path
        (256, 2, 256, True, False, True),  # stick by stick from the band
        (1280, 1, 1280, False, False, False),  # the runs of a 1x1 window straight from the shards: the general path
        (128, 2, 128, False, False, True),  # stick by stick from the shards, a small stick
        (512, 2, 512, False, False, False),  # ... of 512 bytes and more: the general path
        (6, 1, 16, True, True, True),  # DENSE: always
    ],
)
def test_lean_rule(stick, stride_w, pitch, from_band, dense, expected):
    geo = SimpleNamespace(dense=dense, stick_bytes=stick, sw=stride_w)
    assert artifacts.lean_gather(geo, pitch, from_band) is expected


# Calls on an input height-sharded in L1, made as ResNet-50's op tests make theirs (LoFi, a 16-bit accumulator), whose
# band gathers read runs of adjacent sticks on the lean path: (n, h, w, c_in, c_out, kernel, layout, activation)
LEAN_BAND_RUNS = {
    "c64_3x3": (2, 20, 20, 64, 64, 3, ttnn.ROW_MAJOR_LAYOUT, "relu"),  # 128-byte sticks
    "c96_3x3": (1, 28, 28, 96, 32, 3, ttnn.ROW_MAJOR_LAYOUT, None),  # 192-byte sticks, one channel tile out
    "c64_5x5": (1, 24, 24, 64, 64, 5, ttnn.ROW_MAJOR_LAYOUT, "relu"),  # a 5x5 window's runs
    "c64_tile": (1, 20, 20, 64, 64, 3, ttnn.TILE_LAYOUT, "relu"),  # a tile-layout input: the untilized band (UNBAND)
}


@pytest.mark.parametrize("case", list(LEAN_BAND_RUNS))
def test_values_lean_band_runs(device, case):
    n, h, w, c_in, c_out, k, layout, activation = LEAN_BAND_RUNS[case]
    pad = (k - 1) // 2
    arguments, x, weight, bias = resnet_call(
        device, h, w, c_in, c_out, (k, k), (1, 1), (pad, pad), activation, n=n, layout=layout
    )
    check_model_call(arguments, x, weight, bias, RESNET_PCC)
