# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check router semantics, trace gates and the packed socket record."""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, PrefillChunk, forward_metadata_words
from models.demos.deepseek_v3_d_p.tests.measure.gate import median_ceiling
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.moe_reference import (
    FLASH_MOE_US,
    checkpoint_limits,
    packed_route_rows,
)
from tt_py_test_utils_common.ci_failure import PerfGateFailure
from tt_py_test_utils_common.moe_block_op_checks import assert_no_perf_failures


@pytest.mark.parametrize("blocks", [1, 2, 4])
def test_packed_route_rows_restore_owner_and_lane_order(blocks, monkeypatch):
    words = torch.arange(4 * 2560 * 20).reshape(4, 2560, 20)
    owners = []
    for sp in range(4):
        local = words[:, sp * 640 : (sp + 1) * 640].reshape(-1, 20)
        pieces = local.chunk(4 * blocks)
        owners.extend(torch.cat(pieces[tp::4]) for tp in range(4))
    monkeypatch.setattr(ttnn, "get_device_tensors", lambda t: t.unbind())
    monkeypatch.setattr(ttnn, "to_torch", lambda t: t)
    head = SimpleNamespace(routing_rows=torch.stack(owners).to(torch.uint32), row_blocks=blocks)
    actual = packed_route_rows(head)
    assert torch.equal(actual, words & 0xFFFF)


def test_bias_selects_experts_without_changing_combine_weights():
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference, clamped_relu2

    spec = SimpleNamespace(top_k=10, bias_space="logit", routed_scale=3.16)
    logits = torch.linspace(-2, 2, 512)
    bias = torch.zeros(512, dtype=torch.float32)
    # Move the first expert just above the tenth. Substituting sigmoid scores
    # before bias, or folding the bias into the mixture, changes this result.
    bias[0] = logits[-10] - logits[0] + 1e-5
    bias[1] = 1.0
    weights = NemoChonkReference._router(
        spec, {"gate.weight": logits[:, None], "router_biases": bias}, torch.ones((1, 1), dtype=torch.bfloat16)
    )[0]
    ids = torch.tensor([0, *range(503, 512)])
    assert weights.dtype == torch.float32 and torch.equal(weights.nonzero().flatten(), ids)
    probabilities = logits[ids].sigmoid()
    torch.testing.assert_close(weights[ids], probabilities / probabilities.sum() * 3.16)
    values = torch.tensor([-1e4, 0, 16, 1e4])
    torch.testing.assert_close(clamped_relu2(values, 16), torch.tensor([0.0, 0.0, 148.48657, 256.0]))


@pytest.mark.parametrize("start", [0, 2560, 5120, 53760, 1044480])
def test_checkpoint_budgets(monkeypatch, start, expect_error):
    monkeypatch.setattr("tt_py_test_utils_common.moe_block_op_checks.machine", lambda: "host")

    def gate(samples, **overrides):
        assert_no_perf_failures(checkpoint_limits(29, start, samples, {**FLASH_MOE_US, **overrides}))

    gate([2.65] * 15)
    with expect_error(PerfGateFailure, "trace"):
        gate([2.651] * 8 + [1.0] * 7)
    with expect_error(PerfGateFailure, "(?s)2 perf number.*moe_head.*moe_tail"):
        gate([1.0] * 15, moe_head=500, moe_tail=400)


@pytest.mark.parametrize("count,limit", [(7, 800)] + [(15, x) for x in (1320, 1360, 1300, 1950, 4950, 7200)])
def test_device_and_trace_medians(count, limit, monkeypatch, expect_error):
    monkeypatch.setattr("tt_py_test_utils_common.moe_block_op_checks.machine", lambda: "host")
    label = "device" if count == 7 else "trace"
    samples = [limit] * (count // 2 + 1) + [limit + 200] * (count // 2)
    assert_no_perf_failures([median_ceiling(label, samples, limit, count=count)])
    samples[0] += 1
    with expect_error(PerfGateFailure, label):
        assert_no_perf_failures([median_ceiling(label, samples, limit, count=count)])


@pytest.mark.parametrize("values", [[1] * 14, [1] * 14 + [float("nan")], [0] * 15])
def test_bad_clock_fails_closed(values, expect_error):
    with expect_error(ValueError, "positive finite samples"):
        median_ceiling("trace", values, 1320, count=15)


def _socket_record(width, **override):
    record = dict(
        storage_type=lambda: ttnn.DEVICE_STORAGE_TYPE,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        shape=(1, 1, 1, 3 if width == 1 else 14),
        memory_config=lambda: ttnn.DRAM_MEMORY_CONFIG,
    )
    return SimpleNamespace(**dict(record, **override))


@pytest.mark.parametrize(
    "chunks",
    [
        [PrefillChunk(12, 2560, 2561)],
        [PrefillChunk(15, 1047040, 1048512)],
        [PrefillChunk(1, 0, 2560), PrefillChunk(1, 2560, 2561), EMPTY_CHUNK, EMPTY_CHUNK],
        [PrefillChunk(0, 0, 31), PrefillChunk(1, 0, 2560), PrefillChunk(2, 0, 33), PrefillChunk(3, 0, 639)],
        [PrefillChunk(0, 2560 * n, 2560 * (n + 1)) for n in range(4)],
    ],
)
def test_moe_consumes_the_exact_socket_record(chunks, expect_error):
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.moe import moe_forward_kwargs
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import forward_words

    width = len(chunks)
    words = [word & 0xFFFFFFFF for word in forward_metadata_words(chunks, width)]
    assert words == forward_words(chunks, width)
    record = _socket_record(width)
    assert len(words) == record.shape[-1]
    assert moe_forward_kwargs(chunks, record) == dict(forward_chunks=width, forward_metadata=record)
    assert moe_forward_kwargs(chunks) == dict(forward_chunks=width, chunks=chunks)
    for incompatible in (
        _socket_record(width, storage_type=lambda: None),
        _socket_record(width, shape=(1, 1, 1, 1)),
        _socket_record(width, dtype=ttnn.bfloat16),
        _socket_record(width, layout=ttnn.TILE_LAYOUT),
        _socket_record(width, memory_config=lambda: ttnn.L1_MEMORY_CONFIG),
    ):
        with expect_error(ValueError, "MoE metadata"):
            moe_forward_kwargs(chunks, incompatible)
