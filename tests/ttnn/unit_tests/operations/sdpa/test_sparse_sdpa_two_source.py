# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Blackhole sparse attention over two tables in one logical index space."""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.sdpa.sparse_sdpa_test_utils import to_dev
from tt_py_test_utils_common.utility_functions import run_for_blackhole

pytestmark = pytest.mark.use_module_device({"trace_region_size": 8 << 20})


def _indices(split, rows):
    # The first and second halves of a K chunk are gathered on different NoCs.
    # Alternate sources within both halves, including both sides of the seam.
    offset = torch.arange(320)
    mixed = torch.stack((split - 1 - offset, split + offset), dim=1).flatten()
    ids = mixed.repeat(160, 1)
    ids[1] = torch.arange(640)  # window only
    ids[2] = rows - 1 - torch.arange(640)  # history only
    ids[3] = torch.cat((torch.arange(128), split + torch.arange(512)))  # Flash order
    # Flash padding has one valid window key and no history. A completely
    # sentinel row violates the operator's at-least-one-key contract.
    for row, count in enumerate((1, 2, 63, 64, 127, 128, 129, 639), start=4):
        ids[row, count:] = -1
    return ids.int().reshape(1, 1, 160, 640)


@run_for_blackhole()
def test_sparse_sdpa_two_source_exact(device, monkeypatch):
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

    def run(args):
        return ttnn.transformer.sparse_sdpa_two_source(q, *args, 512, **options)

    def check(output, expected):
        assert torch.equal(ttnn.to_torch(output).view(torch.int16), expected)

    # Keep all sources alive. A and B reuse the split with a new history length.
    # C has B's total length but moves 32 rows from history to the window.
    split = 2 * 5248
    a, expected_a = split_inputs(random(1, 1, split + 1280, 512), split)
    kv = random(1, 1, split + 1536, 512)
    b, expected_b = split_inputs(kv, split)
    c, expected_c = split_inputs(kv, split + 32)
    updated = -kv
    expected_updated = reference(updated, b[2])
    device.clear_program_cache()
    # At least one full history block plus an unstaged tail. Prove the sampler-only,
    # automatic, disabled and forced plans are distinct before replaying forced.
    for count, mode in enumerate(("off", "0", "auto", "1"), 1):
        monkeypatch.setenv("TT_SPARSE_SDPA_STAGE", mode)
        assert torch.equal(ttnn.to_torch(run(a)).view(torch.int16), expected_a.view(torch.int16))
        assert device.num_program_cache_entries() == count
    device.clear_program_cache()
    check(run(a), expected_a)
    check(run(b), expected_b)
    assert device.num_program_cache_entries() == 1
    check(run(c), expected_c)
    assert device.num_program_cache_entries() == 2

    trace = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        out_a, out_b = run(a), run(b)
    finally:
        ttnn.end_trace_capture(device, trace, cq_id=0)
    try:
        for data, expected in ((updated, expected_updated), (kv, expected_b)):
            for source, dest in zip(data.tensor_split((split,), dim=2), b[:2], strict=True):
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(source, dtype=ttnn.bfloat16), dest)
            ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
            check(out_a, expected_a)
            check(out_b, expected)
    finally:
        ttnn.release_trace(device, trace)


@run_for_blackhole()
def test_sparse_sdpa_two_source_invalid_history(device, expect_error):
    q = to_dev(torch.zeros(1, 32, 1, 64), device, ttnn.bfloat16)
    window = to_dev(torch.zeros(1, 1, 32, 64), device, ttnn.bfloat16)
    ids = to_dev(torch.arange(32).int().reshape(1, 1, 1, 32), device, ttnn.uint32)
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
def test_sparse_sdpa_two_source_scaled(device, expect_error, monkeypatch):
    """Packed rows and their four scales move together across the seam on both NoCs."""
    gen = torch.Generator().manual_seed(74)
    split = 2 * 5248
    q = to_dev(torch.randn(1, 64, 160, 576, generator=gen), device, ttnn.bfloat16)
    options = dict(
        kv_format=ttnn.transformer.SparseKVFormat.SCALED_FP8,
        k_chunk_size=128,
        scale=512**-0.5,
        attention_sink=to_dev(torch.randn(1, 1, 1, 64, generator=gen), device, ttnn.bfloat16),
    )

    def pack(rows):
        latent = to_dev(rows[..., :512].contiguous(), device, ttnn.bfloat16)
        rope = to_dev(rows[..., 512:].contiguous(), device, ttnn.bfloat16)
        fp8, scales = ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8(latent, round_scale_to_power_of_two=True)
        return ttnn.experimental.deepseek_prefill.pack_scaled_fp8_kv_cache(fp8, scales, rope)

    def case(history_rows):
        rows = torch.randn(1, 1, split + history_rows, 576, generator=gen)
        rows[:, :, split:, :128] *= 0.125
        ids = to_dev(_indices(split, rows.shape[2]), device, ttnn.uint32)
        expected = ttnn.transformer.sparse_sdpa(q, pack(rows), ids, 512, **options)
        return (pack(rows[:, :, :split]), pack(rows[:, :, split:]), ids), ttnn.to_torch(expected)

    def run(args):
        return ttnn.transformer.sparse_sdpa_two_source(q, *args, 512, **options)

    a, expected_a = case(1280)
    b, expected_b = case(1536)
    device.clear_program_cache()
    # At least one full history block plus an unstaged tail. Prove the sampler-only,
    # automatic, disabled and forced plans are distinct before replaying forced.
    for count, mode in enumerate(("off", "0", "auto", "1"), 1):
        monkeypatch.setenv("TT_SPARSE_SDPA_STAGE", mode)
        assert torch.equal(ttnn.to_torch(run(a)).view(torch.int16), expected_a.view(torch.int16))
        assert device.num_program_cache_entries() == count
    device.clear_program_cache()
    assert torch.equal(ttnn.to_torch(run(a)), expected_a)
    assert torch.equal(ttnn.to_torch(run(b)), expected_b)
    assert device.num_program_cache_entries() == 1

    trace = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        out_a, out_b = run(a), run(b)
    finally:
        ttnn.end_trace_capture(device, trace, cq_id=0)
    try:
        ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
        assert torch.equal(ttnn.to_torch(out_a), expected_a)
        assert torch.equal(ttnn.to_torch(out_b), expected_b)
    finally:
        ttnn.release_trace(device, trace)

    # History is absent from the program hash. Reject a mixed-format cache hit.
    mixed = to_dev(torch.zeros(1, 1, 1536, 656), device, ttnn.bfloat16)
    with expect_error(RuntimeError, "sparse_sdpa_two_source"):
        run((b[0], mixed, b[2]))
