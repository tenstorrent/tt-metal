# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""pplx-embed-v2-context-0.6b embedding performance benchmark (text, single device).

test_perf captures the whole text path in one trace and times the trace replay:
token embedding, the 12-layer text stack, masked mean pooling, contextual projection and
int8 quantization (PplxContextualModelTT.forward, task "query"). The input is B independent
sequences of 512 tokens each, so one replay returns B embeddings of 1024 int8 values.

Shapes: batch 8, 16 and 32 at sequence length 512. The timing loop replays the trace only,
so the device time carries no host cost (input upload and output download are not timed).

Precision is the bring-up default (PrecisionConfig()), the same configuration the accuracy tests
gate against HF. Before timing, the test checks that the traced output equals the eager output
bit for bit.

Run it from the tt-metal root:

    pytest models/demos/pplx_embed_v2_context/tests/perf/perf.py::test_perf -s

Select one shape with -k:

    pytest models/demos/pplx_embed_v2_context/tests/perf/perf.py::test_perf -k b32 -s
"""

import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.pplx_embed_v2_context.tt.model import PplxContextualModelTT

NUM_ITERATIONS = 10
NUM_WARMUP = 3
SEQ_LEN = 512
BATCH_SIZES = [8, 16, 32]
TRACE_REGION_SIZE = 300_000_000

# Random ids come from this range: ordinary vocabulary, below every special and image token
# (special tokens start at 248044, image token 248056).
TOKEN_ID_RANGE = (1000, 200_000)


def report_perf(batch_size, seq_len, best_ms, avg_ms):
    """Log one result block."""
    total_tokens = batch_size * seq_len
    logger.info("")
    logger.info("=" * 60)
    logger.info(f"  pplx-embed-v2-context-0.6b  B{batch_size} S{seq_len}  mode=forward")
    logger.info("=" * 60)
    logger.info(f"  Batch size:           {batch_size}")
    logger.info(f"  Seq length:           {seq_len}")
    logger.info(f"  Total tokens:         {total_tokens}")
    logger.info(f"  Iterations:           {NUM_ITERATIONS}")
    logger.info("-" * 60)
    logger.info(f"  Avg latency:          {avg_ms:.3f} ms")
    logger.info(f"  Best latency:         {best_ms:.3f} ms")
    logger.info(f"  Avg embeddings/s:     {batch_size / (avg_ms / 1000):.1f}")
    logger.info(f"  Best embeddings/s:    {batch_size / (best_ms / 1000):.1f}")
    logger.info(f"  Avg tokens/s:         {total_tokens / (avg_ms / 1000):.0f}")
    logger.info(f"  Best tokens/s:        {total_tokens / (best_ms / 1000):.0f}")
    logger.info(f"  Avg requests/s:       {1.0 / (avg_ms / 1000):.3f}")
    logger.info(f"  Best requests/s:      {1.0 / (best_ms / 1000):.3f}")
    logger.info("=" * 60)


def make_features(batch_size, seq_len, seed=0):
    """B full-length query rows of random ordinary token ids (no padding)."""
    generator = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(*TOKEN_ID_RANGE, (batch_size, seq_len), generator=generator, dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long)}


@pytest.mark.parametrize(
    "device_params",
    [{"l1_small_size": 0, "trace_region_size": TRACE_REGION_SIZE, "num_command_queues": 1}],
    indirect=True,
)
@pytest.mark.parametrize("batch_size", BATCH_SIZES, ids=[f"b{b}_s{SEQ_LEN}" for b in BATCH_SIZES])
def test_perf(device, batch_size):
    """Report the trace replay time of the text path for one batch size.

    Each test builds the model from the checkpoint; the vision tower is not loaded.
    """
    model = PplxContextualModelTT.from_pretrained(device, with_vision=False)
    inputs = model.prepare(make_features(batch_size, SEQ_LEN), task="query")

    # Eager pass: compiles the kernels and uploads the weights and constants, so the
    # trace capture below records device work only.
    eager = model(inputs)
    ttnn.synchronize_device(device)
    eager_torch = ttnn.to_torch(eager)
    ttnn.deallocate(eager)

    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    output = model(inputs)
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    ttnn.synchronize_device(device)
    try:
        ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
        assert torch.equal(ttnn.to_torch(output), eager_torch), "traced output differs from the eager output"

        for _ in range(NUM_WARMUP):
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)

        times = []
        for _ in range(NUM_ITERATIONS):
            start = time.perf_counter()
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            times.append((time.perf_counter() - start) * 1000.0)
    finally:
        ttnn.release_trace(device, trace_id)
        ttnn.deallocate(output)
        inputs.deallocate()

    times.sort()
    report_perf(batch_size, SEQ_LEN, times[0], sum(times) / len(times))
