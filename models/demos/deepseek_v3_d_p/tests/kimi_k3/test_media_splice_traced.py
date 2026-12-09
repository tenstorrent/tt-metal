# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Traced splice (TracedMediaSplice) on device, bit-exact against torch: the embed and the splice are captured
once (twice, to mirror the runtime's per-real-count captures that share the buffers), then a sequence of packed
forwards is staged and replayed against those captures with no recompiles.

The forwards change image count, position and size: two slots with images in one forward, an image crossing a
chunk boundary, a chunk starting mid-slab, a ref starting before its chunk (a forward resuming mid-image), a partial
chunk with an empty tail, text-only forwards between media ones (is_img must be cleared, not left stale), and a
forward that is image rows at every position (the fixed table's tallest use). Each replay must equal the torch
embedding with the image rows in place, bit for bit. Replays are enqueued with blocking=False, as the runtime's
segmented replay enqueues them, and synchronized before the readback.

The production-shaped case (4x4, hidden 7168, four 2560-token chunks: 2560 positions per SP rank, a 2592-row
table, 9.3 MB per chip, 148.6 MB per block/stage, which takes the pinned upload path) also logs stage()'s host
time, the upload's device completion and one replay. No encoder, no checkpoint, no fabric traffic.

Run guide (Bogdan's hardware agent, from TT_METAL_HOME):

    # one Blackhole p150 (1x1, no fabric): 1 test
    pytest models/demos/deepseek_v3_d_p/tests/kimi_k3/test_media_splice_traced.py -k 1x1 -v
    # one 4x4 block/stage of a Galaxy, both SP axes, plus the production-shaped case: 3 tests
    models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh -- \\
        models/demos/deepseek_v3_d_p/tests/kimi_k3/test_media_splice_traced.py -k 4x4 -v
    # optional: trace allocation tracking (a buffer allocated while a trace is live and still alive at a replay
    # raises; the captures' own outputs are acknowledged, see _Rig)
    TT_METAL_TRACE_ALLOC_TRACKING=1 <either command above>

Passing: every test PASSED, with no "forward N" assertion (a bit mismatch names the forward and its refs) and no
"compiled a program" assertion. The production case logs "[traced media 4x4 production] stage() host ... ms,
upload done ... ms, replay ... ms" per forward; there is no time bar, the numbers go in the PR. Then the integrated
check: test_k31_packed_traced_media_matches_eager in test_k31_prefill_packed.py (traced vs eager KV, index cache
and KDA carries, bit-exact).
"""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch
from loguru import logger
from ttnn.tools import trace_allocation_tracker

import ttnn
from models.demos.common.prefill.media.stub_keys import stub_media_key
from models.demos.common.prefill.prefill_chunk import MediaRef, PrefillChunk, pad_chunks, validate_media_refs
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params
from models.demos.deepseek_v3_d_p.tests.kimi_k3.media_helpers import chip_major_positions
from models.demos.deepseek_v3_d_p.tt.kimi_k3.media_splice import TracedMediaSplice, traced_table_height
from models.demos.deepseek_v3_d_p.tt.kimi_k3.media_stub_reader import StubEmbeddingReader
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import mesh_shard_dims
from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding
from models.experimental.kimi_k3_moonvit_v2.service.format import embeddings

VOCAB, HIDDEN, CHUNK_LOCAL, N_CHUNKS = 64, 128, 32, 4
PLACEHOLDER = 17
TRACE_REGION_SIZE = 8 * 1024 * 1024
# kimi_k3_1_media.json on one 4x4 block/stage: SP 4, TP 4, four 2560-token chunks per forward.
PROD_HIDDEN, PROD_CHUNK_LOCAL = 7168, 640

FOUR_BY_FOUR = pytest.param(
    (4, 4),
    torus_x_device_params(trace_region_size=TRACE_REGION_SIZE),
    marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
    id="4x4",
)


def _composer_dims(sp_axis: int) -> tuple:
    dims = [None, None]
    dims[sp_axis], dims[1 - sp_axis] = 2, 3
    return tuple(dims)


def _refs(chunks, images):
    """One MediaRef per chunk an image (slot, start, tokens, seed) overlaps, in chunk then position order."""
    refs = []
    for k, c in enumerate(chunks):
        if c.is_empty:
            continue
        for slot, lo, n, seed in sorted(images, key=lambda im: im[1]):
            if slot == c.slot_id and lo < c.actual_end and lo + n > c.actual_start:
                refs.append(MediaRef(k, lo, lo + n, stub_media_key(n, seed)))
    return refs


def _video_blocks(slot: int, length: int, chunk: int) -> list:
    """A video's blocks as images: text tokens, then a block's pads, repeated over ``length`` positions. At 2560
    positions a chunk they are MoonViT's smallest (7 timestamp tokens, 39 pads): 222 blocks over four chunks, 225
    refs. Smaller chunks scale the block down (5 positions a block at 32 or 128 a chunk)."""
    period = max(5, 46 * chunk // 2560)
    text = max(2, 7 * period // 46)
    return [(slot, lo + text, period - text, 100 + i) for i, lo in enumerate(range(0, length - period + 1, period))]


def _forwards(chunk: int, chunk_local: int) -> list:
    """(chunks, images) per forward, at ``chunk`` positions per chunk (sp * chunk_local)."""
    C, l = chunk, chunk_local
    P = PrefillChunk
    return [
        # Two slots with images; slot 0's second image crosses its chunk boundary; slot 2's chunk starts mid-slab.
        (
            [P(0, 0, C), P(0, C, 2 * C), P(1, 0, C), P(2, C + l, 2 * C + l)],
            [(0, 3, 9, 0), (0, C - 4, 10, 1), (1, 5, C // 2, 2), (2, C + 2, 2 * l, 3)],
        ),
        # Text only, same chunks, right after a spliced forward: is_img must be cleared.
        ([P(0, 0, C), P(0, C, 2 * C), P(1, 0, C), P(2, C + l, 2 * C + l)], []),
        # Slot 0 resumes mid-image (the ref starts before its chunk), then a partial chunk; two empty chunks after.
        ([P(0, 2 * C, 3 * C), P(0, 3 * C, 3 * C + C // 2)], [(0, 2 * C - 5, 20, 4), (0, 3 * C + 1, C // 4, 5)]),
        # One small image only: no stale slot of the earlier, larger images may show.
        ([P(1, C, 2 * C)], [(1, C + 1, 5, 6)]),
        # Every position an image row: the fixed table's tallest use.
        ([P(3, k * C, (k + 1) * C) for k in range(N_CHUNKS)], [(3, 0, N_CHUNKS * C, 7)]),
        # Text again after full coverage.
        ([P(3, N_CHUNKS * C, (N_CHUNKS + 1) * C)], []),
        # A video of the smallest blocks over a whole forward: many short runs, each after its timestamp's text.
        ([P(4, k * C, (k + 1) * C) for k in range(N_CHUNKS)], _video_blocks(4, N_CHUNKS * C, C)),
    ]


class _Rig:
    """An embedding and a traced splice on one mesh, captured: stage() then replay() per forward, read back
    chip-major [sp, s_local, hidden] as bf16 bits."""

    def __init__(self, mesh_device, sp_axis: int, hidden: int, chunk_local: int, captures: int = 2):
        self.mesh_device, self.sp_axis, self.hidden, self.chunk_local = mesh_device, sp_axis, hidden, chunk_local
        self.mesh = tuple(mesh_device.shape)
        tp_axis = 1 - sp_axis
        self.sp = self.mesh[sp_axis]
        self.chunk = self.sp * chunk_local
        self.s_total = N_CHUNKS * self.chunk
        mesh_device.enable_program_cache()
        torch.manual_seed(0)
        self.table = (torch.randn(VOCAB, hidden) * 0.02).to(torch.bfloat16)
        self.reader = StubEmbeddingReader(hidden)
        self.embed = TtParallelEmbedding(
            mesh_device, vocab_size=VOCAB, emb_dim=hidden, torch_weight=self.table, sp_axis=sp_axis, tp_axis=tp_axis
        )
        self._shard_ids = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=self.mesh, dims=mesh_shard_dims(0, sp_axis))
        self.ids = ttnn.to_device(
            self._ids_host(torch.ones(self.sp, self.s_total // self.sp, dtype=torch.int32)),
            mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        # Persistent buffers first, then the warm pass, then the captures: as TtKimiK3Runtime.compile orders them.
        self.traced = TracedMediaSplice(
            mesh_device,
            hidden=hidden,
            sp=self.sp,
            s_total=self.s_total,
            mesh_shape=self.mesh,
            sp_axis=sp_axis,
            tp_axis=tp_axis,
            reader=self.reader,
        )
        assert self.traced.height == traced_table_height(self.s_total // self.sp)
        ttnn.deallocate(self._forward())  # warm: compiles every program the captures record
        ttnn.synchronize_device(mesh_device)
        self.programs = mesh_device.num_program_cache_entries()
        self.tids, self.outs = [], []
        # A later capture's output is allocated while the earlier traces are live, so replaying those may overwrite
        # it (TT_METAL_TRACE_ALLOC_TRACKING flags it). Acknowledged: replay() reads each output right after its own
        # trace's replay, before any other replay. Everything else the replays read is allocated before the captures.
        with trace_allocation_tracker.corruptible_allocation_scope(mesh_device):
            for _ in range(captures):
                tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
                self.outs.append(self._forward())
                ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
                self.tids.append(tid)
        assert mesh_device.num_program_cache_entries() == self.programs, "a capture compiled a program"

    def _ids_host(self, chip_major: torch.Tensor):
        return ttnn.from_torch(
            chip_major.to(torch.int32).reshape(self.sp, 1, -1),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=self._shard_ids,
        )

    def _forward(self):
        emb = ttnn.unsqueeze_to_4D(self.embed(self.ids))
        out = self.traced.apply(emb)
        ttnn.deallocate(emb)
        return out

    def inputs(self, chunks, images, g):
        """(chip-major ids [sp, s_local], refs, want [sp, s_local, hidden] bf16) of one forward."""
        refs = _refs(chunks, images)
        if refs:
            validate_media_refs(refs, chunks)
        positions = chip_major_positions(chunks, self.sp, self.chunk_local)
        tokens = torch.randint(1, VOCAB, (len(chunks), self.chunk), generator=g)
        tokens[tokens == PLACEHOLDER] = PLACEHOLDER + 1
        chunk_of = torch.arange(len(chunks)).repeat_interleave(self.chunk_local)
        starts = torch.tensor([c.actual_start for c in chunks])
        offset = positions - starts[chunk_of]  # [sp, s_local], the position within its chunk
        ids = tokens[chunk_of.expand(self.sp, -1), offset]
        want = self.table[ids.long()].clone()
        rows = {}
        for ref in refs:
            c = chunks[ref.chunk_index]
            lo, hi = max(ref.start_pos, c.actual_start), min(ref.end_pos, c.actual_end)
            sel = (chunk_of.expand(self.sp, -1) == ref.chunk_index) & (positions >= lo) & (positions < hi)
            if ref.media_key not in rows:
                bits = np.copy(embeddings(self.reader.fetch(ref.media_key), self.hidden))
                rows[ref.media_key] = torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16)
            want[sel] = rows[ref.media_key][positions[sel] - ref.start_pos]
            ids[sel] = PLACEHOLDER
        return ids, refs, want

    def replay(self, f: int, ids, chunks, refs, timings: list | None = None):
        ttnn.copy_host_to_device_tensor(self._ids_host(ids), self.ids, cq_id=0)
        if timings is not None:
            ttnn.synchronize_device(self.mesh_device)
        t0 = time.perf_counter()
        self.traced.stage(chunks, refs)
        t1 = time.perf_counter()
        if timings is not None:
            ttnn.synchronize_device(self.mesh_device)
        t2 = time.perf_counter()
        k = f % len(self.tids)
        ttnn.execute_trace(self.mesh_device, self.tids[k], cq_id=0, blocking=False)
        ttnn.synchronize_device(self.mesh_device)
        t3 = time.perf_counter()
        if timings is not None:
            timings.append((1e3 * (t1 - t0), 1e3 * (t2 - t0), 1e3 * (t3 - t2)))
        got = ttnn.to_torch(
            self.outs[k],
            mesh_composer=ttnn.ConcatMesh2dToTensor(
                self.mesh_device, mesh_shape=self.mesh, dims=_composer_dims(self.sp_axis)
            ),
        )
        return got.reshape(self.sp, -1, self.hidden).to(torch.bfloat16)

    def release(self):
        for tid in self.tids:
            ttnn.release_trace(self.mesh_device, tid)
        self.traced.release()  # after the traces that read its buffers
        for t in self.outs + [self.ids]:
            ttnn.deallocate(t)


def _run_traced(mesh_device, sp_axis: int):
    rig = _Rig(mesh_device, sp_axis, HIDDEN, CHUNK_LOCAL)
    g = torch.Generator().manual_seed(1)
    try:
        for f, (chunks, images) in enumerate(_forwards(rig.chunk, CHUNK_LOCAL)):
            chunks = pad_chunks(chunks, N_CHUNKS)
            ids, refs, want = rig.inputs(chunks, images, g)
            got = rig.replay(f, ids, chunks, refs)
            assert torch.equal(got.view(torch.int16), want.view(torch.int16)), f"forward {f} (refs {refs})"
        assert mesh_device.num_program_cache_entries() == rig.programs, "a replay compiled a program"
    finally:
        rig.release()


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize(
    "device_params", [{"fabric_config": None, "trace_region_size": TRACE_REGION_SIZE}], indirect=True
)
def test_traced_splice_1x1_matches_torch(mesh_device):
    _run_traced(mesh_device, sp_axis=0)


@pytest.mark.parametrize("sp_axis", (0, 1), ids=["sp0", "sp1"])
@pytest.mark.parametrize("mesh_device, device_params", [FOUR_BY_FOUR], indirect=True)
def test_traced_splice_4x4_matches_torch(mesh_device, sp_axis):
    _run_traced(mesh_device, sp_axis)


@pytest.mark.parametrize("mesh_device, device_params", [FOUR_BY_FOUR], indirect=True)
def test_traced_splice_4x4_production_shape(mesh_device):
    """kimi_k3_1_media.json's shape on one 4x4 block/stage, here on SP axis 1: hidden 7168, four 2560-token chunks.
    Bit-exact on a multi-image forward, a full-coverage forward and a text-only one, and logs stage()'s host time (the
    pinned table upload blocks, so this includes it), the upload's device completion and the replay, cold and warm."""
    rig = _Rig(mesh_device, 1, PROD_HIDDEN, PROD_CHUNK_LOCAL, captures=1)
    C = rig.chunk
    assert (rig.chunk, rig.traced.height) == (2560, 2592)
    P = PrefillChunk
    forwards = [
        (
            [P(0, k * C, (k + 1) * C) for k in range(N_CHUNKS)],
            [(0, 100, 1000, 0), (0, C - 300, 900, 1), (0, 3 * C, C, 2)],
        ),
        ([P(1, k * C, (k + 1) * C) for k in range(N_CHUNKS)], [(1, 0, N_CHUNKS * C, 3)]),
        ([P(2, 0, C), P(3, 0, C)], []),
        ([P(0, 4 * C, 5 * C), P(1, 4 * C, 4 * C + 1024)], [(0, 4 * C + 64, 512, 4), (1, 4 * C + 32, 256, 5)]),
        ([P(4, k * C, (k + 1) * C) for k in range(N_CHUNKS)], _video_blocks(4, N_CHUNKS * C, C)),
    ]
    g = torch.Generator().manual_seed(2)
    timings = []
    try:
        for f, (chunks, images) in enumerate(forwards):
            chunks = pad_chunks(chunks, N_CHUNKS)
            ids, refs, want = rig.inputs(chunks, images, g)
            got = rig.replay(f, ids, chunks, refs, timings)
            assert torch.equal(got.view(torch.int16), want.view(torch.int16)), f"forward {f} (refs {refs})"
            host_ms, upload_ms, replay_ms = timings[-1]
            logger.info(
                f"[traced media 4x4 production] forward {f} ({len(refs)} refs): stage() host {host_ms:.2f} ms, "
                f"upload done {upload_ms:.2f} ms, replay {replay_ms:.2f} ms"
            )
        assert mesh_device.num_program_cache_entries() == rig.programs, "a replay compiled a program"
    finally:
        rig.release()
