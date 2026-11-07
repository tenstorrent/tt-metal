# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from models.demos.qwen38_flash_next.tt.prefill_runtime import PrefillChunkExecution, plan_prefill_execution
from models.demos.qwen38_flash_next.tt.trace_prefill import PrefillChunkMetadata, SparsePrefillTraceController


class FakeModel:
    pass


def test_full_chunk_eligible_for_fixed_shape():
    chunk = PrefillChunkExecution(0, 2048, 2048, 2048, 4224)
    assert chunk.use_fixed_trace_shape
    assert chunk.physical_end == 2048


def test_short_final_chunk_uses_eager_shape():
    chunk = PrefillChunkExecution(4096, 128, 104, 2048, 4224)
    assert not chunk.use_fixed_trace_shape
    assert chunk.physical_end == 4224
    assert chunk.logical_end == 4200


def test_reject_cache_overflow(expect_error):
    with expect_error(ValueError, "chunk exceeds cache capacity"):
        PrefillChunkExecution(4096, 2048, 104, 2048, 4224)


def test_execution_plan():
    controller = SparsePrefillTraceController(FakeModel())
    chunks = controller.execution_plan(
        total_tokens=4224,
        cache_capacity=4224,
        valid_tokens=4200,
    )

    assert len(chunks) == 3
    assert [c.physical_len for c in chunks] == [2048, 2048, 128]
    assert [c.use_fixed_trace_shape for c in chunks] == [
        True,
        True,
        False,
    ]


def test_execution_plan_rejects_insufficient_capacity(expect_error):
    chunks = [PrefillChunkMetadata(0, 2048, 2048)]
    with expect_error(ValueError, "chunk exceeds cache capacity"):
        plan_prefill_execution(chunks, 2048, 1024)
