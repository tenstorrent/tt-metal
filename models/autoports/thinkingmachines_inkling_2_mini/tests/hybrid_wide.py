# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Offline startup and cross-page feedback on a fully provisioned 1M hybrid model."""

from types import SimpleNamespace

import torch

import ttnn

from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt.decoder.graph import Backbone, Plan, cache_pages
from ..tt.generator import Generator
from ..tt.hybrid import Inkling2ForCausalLM
from ..tt.hybrid_layout import BLOCK, BUFFER_COUNT, GROUPS, VISIT_COUNT
from ..tt.tail import LOCAL, VOCAB
from ..tt.wide.sequence import Sequence
from .hybrid_size import BATCH, BLOCKS, CONTEXT, PAYLOAD, TRACE_BYTES, main

WIDTHS = (32, 64, 128, 256, 512, 1024, 2048)
BUCKETS = (1, 2, 4, 8, 16)
FLAGS = tuple(
    """INK_STRIPE INK_MULTICAST INK_DIRECT INKLING_FIXED_SPLITS INK_RESIDENT INK_MOE_DUAL INK_MOE_TRIM
    INKLING_FAST_DECODE INK_MOE_OUTER INK_STRIPE_VECTOR INK_STRIPE_RATIONAL INKLING_TEAM_REDUCE
    INKLING_PIPELINED_QK INKLING_POLY_EXP INK_MOE_EARLY INKLING_DUAL_KV INK_TP_CONV INK_LOCAL_SYNC""".split()
)


def memory(mesh, stage):
    ttnn.synchronize_device(mesh)
    usage = []
    for name in ("DRAM", "TRACE"):
        view = ttnn.get_memory_view(mesh, getattr(ttnn.BufferType, name))
        allocated = view.num_banks * view.total_bytes_allocated_per_bank
        free = view.num_banks * view.total_bytes_free_per_bank
        largest = view.largest_contiguous_bytes_free_per_bank
        usage.append(allocated)
        print(stage, name, f"allocated={allocated} free={free} largest_per_bank={largest}", flush=True)
    return usage


class WideGenerator(Generator):
    sequence = None

    def allocate_cache(self, num_blocks, block_size, *, hybrid=False):
        assert num_blocks == BLOCKS and block_size == BLOCK and hybrid
        self.num_blocks = num_blocks
        self.hybrid = hybrid
        store = [cache_pages(self.mesh, num_blocks) for _ in range(BUFFER_COUNT)]
        self.cache = [store[i // GROUPS] for i in range(VISIT_COUNT)]
        memory(self.mesh, "cache")
        args = self.model, self.cache
        kw = dict(context=self.context, hybrid=True, variant=FLAGS)
        self.prefill_plan = Plan(*args, 16, chunk=True, **kw)
        self.prefill_out = self.model.tail.allocate(1, LOCAL)
        self.decode_plans = {r: Plan(*args, r, **kw) for r in BUCKETS}
        memory(self.mesh, "narrow")
        self.sequence = Sequence(*args, widths=WIDTHS, **kw)
        return self.cache

    def warmup_prefill(self):
        super().warmup_prefill()
        self.sequence.warm(self.num_blocks)

    def warmup_decode(self, *, trace):
        super().warmup_decode(trace=trace)
        if trace:
            memory(self.mesh, "narrow_capture")
            self.sequence.capture()
            memory(self.mesh, "wide_capture")

    def close(self):
        if self.sequence is not None:
            self.sequence.close()
        super().close()


def feedback(model, rows):
    g = model.generator
    active = torch.arange(BATCH - 1, -1, -(BATCH // rows)).flip(0)
    positions = torch.full((BATCH,), -1, dtype=torch.int32)
    positions[active] = BLOCK - 1

    def prepare(end):
        pages = torch.zeros(BATCH, GROUPS, CONTEXT // BLOCK, dtype=torch.int32)
        pages[active, :, :2] = torch.arange(end - 2 * rows * GROUPS, end, dtype=torch.int32).reshape(rows, GROUPS, 2)
        tables = list(pages.unbind(1)) * BUFFER_COUNT
        kw = dict(kv_cache=model.cache, page_table=tables[0], page_tables_per_layer=tables, enable_trace=True)
        logits = []
        for slot in active.tolist():
            prompt = torch.arange(BLOCK - 1, dtype=torch.int32) + slot * BLOCK
            output = g.sequence.forward(prompt, 0, pages[slot], g.prefill_plan, g.prefill_out)
            assert output.shape == (1, VOCAB) and torch.isfinite(output).all()
            logits.append(output.clone())
        return pages, kw, torch.cat(logits)

    # Each page stores only three previous raw projections. The first
    # decode at 127 overwrites 124, so it cannot be replayed on that page.
    history, kw, initial = prepare(BLOCKS - 2 * rows * GROUPS)
    ids = torch.zeros(BATCH, 1, dtype=torch.int32)
    ids[active] = initial.argmax(-1, keepdim=True).int()
    expected = []
    tokens = ids
    pos = positions.clone()
    for _ in range(3):
        logits = model.decode_forward(tokens=tokens, start_pos=pos, **kw)
        assert logits.shape == (BATCH, 1, VOCAB) and torch.isfinite(logits).all()
        assert model.async_decode.bucket == rows
        tokens = logits.argmax(-1)
        expected.append(tokens)
        pos[active] += 1

    # The second page becomes available only after the last position on
    # the first page. Submit all three steps before waiting for any output.
    pages, kw, restored = prepare(BLOCKS)
    assert history.max() < pages[active, :, :2].min()
    torch.testing.assert_close(restored, initial, atol=0, rtol=0)
    print("independent prefixes exact", rows, flush=True)
    second = pages[:, :, 1].clone()
    pages[:, :, 1] = 0
    params = SimpleNamespace(temperature=[0.0] * BATCH, top_k=[1] * BATCH, top_p=[1.0] * BATCH, seed=[7] * BATCH)
    pending = []
    for step in range(3):
        if step == 1:
            pages[:, :, 1] = second
        output = model.decode_forward(
            tokens=ids if step == 0 else None,
            start_pos=positions if step == 0 else None,
            sampling_params=params,
            read_from_device=False,
            reload_inputs=step == 0,
            reload_sampling_params=step == 0,
            reset_sampling_state=step == 0,
            reload_page_table=step == 1,
            **kw,
        )
        assert model.async_decode.bucket == rows
        pending.append(model.read_decode_output(output, async_read=True))
    for step, (host, events) in enumerate(pending):
        for event in events:
            ttnn.event_synchronize(event)
        result = model.process_decode_output_host(host, is_tokens=True)
        torch.testing.assert_close(result, expected[step], atol=0, rtol=0)
        print("feedback", rows, BLOCK - 1 + step, result[active].flatten().tolist(), flush=True)


def run(mesh):
    print(f"{CONTEXT=} {BATCH=} {BLOCKS=} {TRACE_BYTES=} {WIDTHS=} {BUCKETS=} {FLAGS=}", flush=True)
    memory(mesh, "mesh")
    net = Backbone(mesh, Checkpoint(CHECKPOINT), scaled=True, direct=True)
    model = Inkling2ForCausalLM(WideGenerator(mesh, CHECKPOINT, BATCH, CONTEXT, model=net))
    try:
        weights, _ = memory(mesh, "weights")
        specs = [((BLOCKS, 2, BLOCK, 128), torch.bfloat16, i // GROUPS) for i in range(VISIT_COUNT)]
        cache = model.allocate_kv_cache_per_layer(specs)
        allocated, _ = memory(mesh, "all_plans")
        assert allocated >= weights + PAYLOAD
        model.warmup_model_prefill(kv_cache=cache, can_sample_on_device=False, enable_trace=False)
        memory(mesh, "prefill")
        for trace in (False, True):
            model.warmup_model_decode(
                kv_cache=cache, max_batch_size=BATCH, num_blocks=BLOCKS, can_sample_on_device=True, enable_trace=trace
            )
            baseline = memory(mesh, "all_traces" if trace else "eager")
        assert 0 < baseline[1] <= TRACE_BYTES
        assert len(model.async_decode.traces) == 2 * len(BUCKETS)
        for rows in (4, 8):
            feedback(model, rows)
        assert memory(mesh, "replayed") == baseline
        print("Wide startup and async page-boundary feedback passed", flush=True)
    finally:
        model.release_persistent_capture()


if __name__ == "__main__":
    main(run)
