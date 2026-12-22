# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Blackhole BF16 sparse attention over two tables in one logical index space."""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.sdpa.sparse_sdpa_test_utils import to_dev
from tt_py_test_utils_common.flash_bfp4_reference import decode_rows, encode_rows
from tt_py_test_utils_common.utility_functions import run_for_blackhole

pytestmark = pytest.mark.use_module_device({"trace_region_size": 8 << 20})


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
        return ttnn.to_torch(ttnn.transformer.sparse_sdpa(q, joined, ids, 512, **options)).view(torch.int16)

    def split_inputs(kv, split):
        ids = to_dev(_indices(split, kv.shape[2]), device, ttnn.uint32)
        window, history = (to_dev(t, device, ttnn.bfloat16) for t in kv.tensor_split((split,), dim=2))
        return (window, history, ids), reference(kv, ids)

    def run(args, *, stage=False):
        return ttnn.transformer.sparse_sdpa_two_source(q, *args, 512, stage_history=stage, **options)

    def check(output, expected):
        assert torch.equal(ttnn.to_torch(output).view(torch.int16), expected)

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
    for stage in (True, False, True):
        check(run(a, stage=stage), expected_a)
        check(run(b, stage=stage), expected_b)
        assert device.num_program_cache_entries() == 3

    trace = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        out_a, out_b = run(a, stage=True), run(b, stage=True)
        plain_b = run(b)
    finally:
        ttnn.end_trace_capture(device, trace, cq_id=0)
    try:
        for data, expected in ((updated, expected_updated), (kv, expected_b)):
            for source, dest in zip(data.tensor_split((split,), dim=2), b[:2], strict=True):
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(source, dtype=ttnn.bfloat16), dest)
            ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
            check(out_a, expected_a)
            check(out_b, expected)
            check(plain_b, expected)
    finally:
        ttnn.release_trace(device, trace)


@run_for_blackhole()
def test_sparse_sdpa_two_source_invalid_history(device, expect_error):
    q = to_dev(torch.zeros(1, 32, 1, 64), device, ttnn.bfloat16)
    window = to_dev(torch.zeros(1, 1, 32, 64), device, ttnn.bfloat16)
    ids = to_dev(torch.arange(32).int().reshape(1, 1, 1, 32), device, ttnn.uint32)
    with expect_error(RuntimeError, "stage_history"):
        ttnn.transformer.sparse_sdpa_two_source(
            q,
            window,
            window,
            ids,
            64,
            kv_format=ttnn.transformer.SparseKVFormat.BF16,
            k_chunk_size=32,
            stage_history=True,
        )
    for history in (
        to_dev(torch.zeros(1, 1, 32, 32), device, ttnn.bfloat16),
        to_dev(torch.zeros(1, 1, 32, 64), device, ttnn.float32),
        ttnn.to_layout(window, ttnn.TILE_LAYOUT),
        ttnn.to_memory_config(window, ttnn.L1_MEMORY_CONFIG),
    ):
        with expect_error(RuntimeError, "sparse_sdpa_two_source"):
            ttnn.transformer.sparse_sdpa_two_source(
                q, window, history, ids, 64, kv_format=ttnn.transformer.SparseKVFormat.BF16, k_chunk_size=32
            )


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
    assert device.num_program_cache_entries() == 3

    window, history, ids = b
    with expect_error(RuntimeError, "UINT8"):
        run((window, window, ids))
    with expect_error(RuntimeError, "shape"):
        run((window, to_dev(torch.zeros(1, 1, 2560, 288), device, ttnn.uint8), ids))
    with expect_error(RuntimeError, "ROW_BFP4"):
        ttnn.transformer.sparse_sdpa(q, window, ids, 512, kv_format=formats.ROW_BFP4, **options)

    replacement = inputs(2560)
    expected_new = reference(replacement)
    trace = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        out_a, out_b = run(a), run(b, stage=True)
    finally:
        ttnn.end_trace_capture(device, trace, cq_id=0)
    try:
        for src, dst in zip(replacement[:2], b[:2], strict=True):
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(ttnn.to_torch(src), dtype=dst.dtype), dst)
        ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
        assert torch.equal(bits(out_a), expected_a)
        assert torch.equal(bits(out_b), expected_new)
    finally:
        ttnn.release_trace(device, trace)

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
