# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Blackhole BF16 sparse attention over two tables in one logical index space."""

from contextlib import ExitStack

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.sdpa.sparse_sdpa_test_utils import (
    kv_staging_supported,
    nd_sharded_dram_config,
    run_counting_cbs,
    to_dev,
)
from tt_py_test_utils_common.accuracy import assert_equal
from tt_py_test_utils_common.flash_bfp4_reference import decode_rows, encode_rows
from tt_py_test_utils_common.utility_functions import run_for_blackhole

pytestmark = pytest.mark.use_module_device


def _indices(split, rows):
    # The first and second halves of a K chunk are gathered on different NoCs.
    # Alternate sources within both halves, including both sides of the seam.
    offset = torch.arange(320)
    mixed = torch.stack((split - 1 - offset, split + offset), dim=1).flatten()
    ids = mixed.repeat(160, 1)
    # The sampler visits row zero at offsets 0,20,... . Include the last
    # whole history block there, while keeping tail picks in the DRAM path.
    end = split + ((rows - split) // 1024) * 1024
    ids[0] = torch.cat((torch.arange(128), torch.arange(end - 512, end)))
    ids[1] = torch.arange(640)  # window only
    ids[2] = rows - 1 - torch.arange(640)  # history only
    ids[3] = torch.cat((torch.arange(128), split + torch.arange(512)))  # Flash order
    # Flash padding has one valid window key and no history. A completely
    # sentinel row violates the operator's at-least-one-key contract.
    for row, count in enumerate((1, 2, 63, 64, 127, 128, 129, 639), start=4):
        ids[row, count:] = -1
    return ids.int().reshape(1, 1, 160, 640)


@run_for_blackhole()
def test_sparse_sdpa_two_source_exact(device):
    """Match a physically joined BF16 table, including fresh addresses on a cache hit and replay."""
    gen = torch.Generator().manual_seed(73)

    def random(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.bfloat16)

    q = to_dev(random(1, 64, 160, 512), device, ttnn.bfloat16)
    options = dict(
        kv_format=ttnn.transformer.SparseKVFormat.BF16,
        scale=512**-0.5,
        k_chunk_size=128,
        attention_sink=to_dev(random(1, 1, 1, 64), device, ttnn.bfloat16),
        compute_kernel_config=ttnn.types.BlackholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        ),
    )

    def reference(kv, ids):
        joined = to_dev(kv, device, ttnn.bfloat16)
        return ttnn.to_torch(ttnn.transformer.sparse_sdpa(q, joined, ids, 512, **options))

    def split_inputs(kv, split):
        ids = to_dev(_indices(split, kv.shape[2]), device, ttnn.uint32)
        window, history = (to_dev(t, device, ttnn.bfloat16) for t in kv.tensor_split((split,), dim=2))
        return (window, history, ids), reference(kv, ids)

    def run(args, *, stage=False):
        return ttnn.transformer.sparse_sdpa_two_source(q, *args, 512, stage_history=stage, **options)

    def check(output, expected):
        assert expected.dtype == torch.bfloat16
        assert_equal(expected, ttnn.to_torch(output), name="two-source sparse SDPA vs joined KV", bitwise=True)

    # Keep all sources alive. A and B reuse the split with a new history length.
    # C has B's total length but moves 32 rows from history to the window.
    split = 2 * 5248
    a, expected_a = split_inputs(random(1, 1, split + 1280, 512), split)
    kv = random(1, 1, split + 2560, 512)
    b, expected_b = split_inputs(kv, split)
    c, expected_c = split_inputs(kv, split + 32)
    updated = -kv
    expected_updated = reference(updated, b[2])
    device.clear_program_cache()
    check(run(a), expected_a)
    check(run(b), expected_b)
    assert device.num_program_cache_entries() == 1
    check(run(c), expected_c)
    assert device.num_program_cache_entries() == 2

    # Switch policies on the same allocations. Staging must see B's second
    # whole block on a cache hit and never reuse a prior trace's row data.
    expected_programs = 3 if kv_staging_supported(device) else 2
    for stage in (True, False, True):
        check(run(a, stage=stage), expected_a)
        check(run(b, stage=stage), expected_b)
        assert device.num_program_cache_entries() == expected_programs

    with ExitStack() as cleanup:
        trace = ttnn.begin_trace_capture(device, cq_id=0)
        cleanup.callback(ttnn.release_trace, device, trace)
        try:
            out_a, out_b = run(a, stage=True), run(b, stage=True)
            plain_b = run(b)
        finally:
            ttnn.end_trace_capture(device, trace, cq_id=0)
        for data, expected in ((updated, expected_updated), (kv, expected_b)):
            for source, dest in zip(data.tensor_split((split,), dim=2), b[:2], strict=True):
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(source, dtype=ttnn.bfloat16), dest)
            ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
            check(out_a, expected_a)
            check(out_b, expected)
            check(plain_b, expected)


@run_for_blackhole()
def test_sparse_sdpa_two_source_split_k(device):
    # Four 128-key chunks divide each query between HEAD and TAIL workers.
    grid = device.compute_with_storage_grid_size()
    cores = grid.x * grid.y
    queries, head_dim, topk, split = 4, 512, 512, 256
    assert 2 * queries <= cores
    rng = torch.Generator().manual_seed(71143)
    q = to_dev(torch.randn(1, 32, queries, head_dim, generator=rng), device, ttnn.bfloat16)
    kv = torch.randn(1, 1, split + 2048, head_dim, generator=rng, dtype=torch.bfloat16)
    joined = to_dev(kv, device, ttnn.bfloat16)
    window, history = (to_dev(t, device, ttnn.bfloat16) for t in kv.tensor_split((split,), dim=2))
    # Both split halves alternate window and history. Include partial and entirely
    # sentinel TAIL halves while preserving a valid key in each query.
    offset = torch.arange(topk // 2)
    mixed = torch.stack((split - 1 - offset, split + offset), dim=1).flatten()
    rows = mixed.repeat(queries, 1)
    for row, valid in enumerate((512, 385, 257, 129)):
        rows[row, valid:] = -1
    indices = to_dev(rows.int().view(1, 1, queries, topk), device, ttnn.uint32)
    opts = dict(kv_format=ttnn.transformer.SparseKVFormat.BF16, k_chunk_size=128)
    expected = ttnn.to_torch(ttnn.transformer.sparse_sdpa(q, joined, indices, head_dim, **opts))

    def run(q_input, index_input, stage):
        return ttnn.transformer.sparse_sdpa_two_source(
            q_input, window, history, index_input, head_dim, stage_history=stage, **opts
        )

    # At S == cores, every worker owns a complete query. The split program
    # allocates six extra merge CBs, plus one history staging CB when supported.
    whole_q = to_dev(torch.zeros(1, 32, cores, head_dim), device, ttnn.bfloat16)
    whole_indices = to_dev(torch.zeros(1, 1, cores, topk).int(), device, ttnn.uint32)
    device.clear_program_cache()
    _, whole_cbs = run_counting_cbs(lambda: run(whole_q, whole_indices, False), ttnn.graph.RunMode.NO_DISPATCH)
    for stage in (False, True):
        device.clear_program_cache()
        out, split_cbs = run_counting_cbs(lambda: run(q, indices, stage))
        assert whole_cbs > 0 and split_cbs == whole_cbs + 6 + int(stage and kv_staging_supported(device))
        assert_equal(expected, ttnn.to_torch(out), name=f"split-K two-source, stage_history={stage}", bitwise=True)


@run_for_blackhole()
@pytest.mark.parametrize(
    "case,message",
    [
        pytest.param("host-q", "q must be an allocated device tensor", id="host-q"),
        pytest.param("deallocated-q", "q must be an allocated device tensor", id="deallocated-q"),
        pytest.param("zero-chunk", "k_chunk_size must be a positive multiple of 32", id="zero-chunk"),
        pytest.param("staged-64", "stage_history requires 512-wide history rows", id="staged-64"),
        pytest.param("width", "history must have shape", id="width"),
        pytest.param("empty-history", "history must have shape", id="empty-history"),
        pytest.param("q-fp8", "q and window must be BF16", id="q-fp8"),
        pytest.param("rank", "history must have shape", id="rank"),
        pytest.param("batch", "history must have shape", id="batch"),
        pytest.param("kv-heads", "history must have shape", id="kv-heads"),
        pytest.param("dtype", "expected BF16 history", id="dtype"),
        pytest.param("layout", "history must be unpadded ROW_MAJOR", id="layout"),
        pytest.param("l1", "window and history must be interleaved DRAM", id="l1"),
        pytest.param("sharded-history", "window and history must be interleaved DRAM", id="sharded-history"),
        pytest.param("sharded-window", "window and history must be interleaved DRAM", id="sharded-window"),
        pytest.param("other-device-history", "history must be allocated on the same device", id="other-device-history"),
        pytest.param("host-history", "Device Operations expect device tensors as inputs", id="host-history"),
    ],
)
def test_sparse_sdpa_two_source_rejects_invalid_sources(device, expect_error, case, message):
    q = to_dev(torch.zeros(1, 32, 1, 64), device, ttnn.bfloat16)
    window = to_dev(torch.zeros(1, 1, 32, 64), device, ttnn.bfloat16)
    history = window
    ids = to_dev(torch.arange(32).int().reshape(1, 1, 1, 32), device, ttnn.uint32)
    options = dict(kv_format=ttnn.transformer.SparseKVFormat.BF16, k_chunk_size=32)
    op = ttnn.transformer.sparse_sdpa_two_source
    op(q, window, history, ids, 64, **options)  # warm valid program for cache-hit validation

    shapes = {"width": (1, 1, 32, 32), "rank": (1, 32, 64), "batch": (2, 1, 32, 64), "kv-heads": (1, 2, 32, 64)}
    shapes["empty-history"] = (1, 1, 0, 64)
    if case in shapes:
        history = to_dev(torch.zeros(shapes[case]), device, ttnn.bfloat16)
    elif case == "host-q":
        q = ttnn.from_device(q)
    elif case == "deallocated-q":
        ttnn.deallocate(q)
    elif case == "q-fp8":
        q = to_dev(torch.zeros(1, 32, 1, 64), device, ttnn.fp8_e4m3)
    elif case == "dtype":
        history = to_dev(torch.zeros(1, 1, 32, 64), device, ttnn.float32)
    elif case == "layout":
        history = ttnn.to_layout(window, ttnn.TILE_LAYOUT)
    elif case == "l1":
        history = ttnn.to_memory_config(window, ttnn.L1_MEMORY_CONFIG)
    elif case in ("sharded-history", "sharded-window"):
        sharded = to_dev(torch.zeros(1, 1, 32, 64), device, ttnn.bfloat16, nd_sharded_dram_config(device, 32, 64))
        if case == "sharded-history":
            history = sharded
        else:
            window = sharded
    elif case == "other-device-history":
        device.quiesce_devices()
        with ExitStack() as cleanup:
            other = device.create_submesh(ttnn.MeshShape(1, 1))
            cleanup.callback(ttnn.close_mesh_device, other)
            history = to_dev(torch.zeros(1, 1, 32, 64), other, ttnn.bfloat16)
            cleanup.callback(ttnn.deallocate, history)
            other.quiesce_devices()
            with expect_error(RuntimeError, message):
                op(q, window, history, ids, 64, **options)
        return
    elif case == "host-history":
        history = ttnn.from_device(window)
    elif case == "zero-chunk":
        options["k_chunk_size"] = 0
    elif case == "staged-64":
        options["stage_history"] = True
    if case in ("host-q", "deallocated-q"):
        with expect_error(RuntimeError, message):
            ttnn.transformer.sparse_sdpa(q, window, ids, 64, **options)
    with expect_error(RuntimeError, message):
        op(q, window, history, ids, 64, **options)


@run_for_blackhole()
def test_sparse_sdpa_two_source_bfp4(device, expect_error):
    """Exercise mixed picks, the packed suffix, staging, rebinding and trace replay."""
    gen = torch.Generator().manual_seed(74)

    def random(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.bfloat16)

    split = 2 * 5248
    formats = ttnn.transformer.SparseKVFormat
    q = to_dev(random(1, 64, 160, 512), device, ttnn.bfloat16)
    options = dict(
        k_chunk_size=128,
        scale=512**-0.5,
        attention_sink=to_dev(random(1, 1, 1, 64), device, ttnn.bfloat16),
        compute_kernel_config=ttnn.types.BlackholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        ),
    )

    def inputs(rows):
        ids = _indices(split, split + rows)
        # Keep the sampler and mixed rows, plus partial and full Flash-order
        # suffixes.
        ids[:, :, 12:] = ids[:, :, 3:4].clone()
        ids[:, :, 12, 129:] = -1
        ids[:, :, 13, 639:] = -1
        return (
            to_dev(random(1, 1, split, 512), device, ttnn.bfloat16),
            to_dev(encode_rows(random(1, 1, rows, 512)), device, ttnn.uint8),
            to_dev(ids, device, ttnn.uint32),
        )

    def run(args, fmt=formats.ROW_BFP4, stage=False):
        return ttnn.transformer.sparse_sdpa_two_source(q, *args, 512, kv_format=fmt, stage_history=stage, **options)

    def bits(tensor):
        return ttnn.to_torch(tensor).view(torch.int16)

    def reference(args):
        window, history, ids = args
        decoded = to_dev(decode_rows(ttnn.to_torch(history)), device, ttnn.bfloat16)
        return bits(run((window, decoded, ids), formats.BF16))

    a, b = inputs(1280), inputs(2560)
    device.clear_program_cache()
    expected_a, expected_b = reference(a), reference(b)
    assert device.num_program_cache_entries() == 1
    for stage in (False, True, False):
        assert torch.equal(bits(run(a, stage=stage)), expected_a)
        assert torch.equal(bits(run(b, stage=stage)), expected_b)
    assert device.num_program_cache_entries() == (3 if kv_staging_supported(device) else 2)

    window, history, ids = b
    with expect_error(RuntimeError, "UINT8"):
        run((window, window, ids))
    with expect_error(RuntimeError, "shape"):
        run((window, to_dev(torch.zeros(1, 1, 2560, 288), device, ttnn.uint8), ids))
    with expect_error(RuntimeError, "ROW_BFP4"):
        ttnn.transformer.sparse_sdpa(q, window, ids, 512, kv_format=formats.ROW_BFP4, **options)

    replacement = inputs(2560)
    expected_new = reference(replacement)
    with ExitStack() as cleanup:
        trace = ttnn.begin_trace_capture(device, cq_id=0)
        cleanup.callback(ttnn.release_trace, device, trace)
        try:
            out_a, out_b = run(a), run(b, stage=True)
        finally:
            ttnn.end_trace_capture(device, trace, cq_id=0)
        for src, dst in zip(replacement[:2], b[:2], strict=True):
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(ttnn.to_torch(src), dtype=dst.dtype), dst)
        ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
        assert torch.equal(bits(out_a), expected_a)
        assert torch.equal(bits(out_b), expected_new)

    # With no sink and 2*S <= cores the small-query plan splits each token
    # across two cores. The second segment starts inside the packed suffix
    # for Flash order, and is empty when the sentinel tail starts early.
    short_q = to_dev(random(1, 32, 16, 512), device, ttnn.bfloat16)
    short_ids = to_dev(_indices(split, split + 1280)[:, :, :16], device, ttnn.uint32)
    decoded = to_dev(decode_rows(ttnn.to_torch(a[1])), device, ttnn.bfloat16)

    def short(history, fmt):
        return bits(
            ttnn.transformer.sparse_sdpa_two_source(
                short_q, a[0], history, short_ids, 512, kv_format=fmt, k_chunk_size=128
            )
        )

    assert torch.equal(short(a[1], formats.ROW_BFP4), short(decoded, formats.BF16))
