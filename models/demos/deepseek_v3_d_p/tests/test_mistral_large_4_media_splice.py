# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Bit-exact image splice on Mistral Large 4's first rank, against a torch reference. No encoder, no checkpoint.

The splice runs as TtPrefillTransformer runs it (ByPositionMediaSplicing._splice_media on a transformer with just its
embedding: fetch, plan, KimiMediaSplice), at Mistral Large 4's hidden size (6144) over a small random
vocabulary. Two readers:
  * the stub reader (PREFILL_MEDIA_STUB_EMBEDDINGS=1's): every position a ref covers takes the stub's rows;
  * fixed stored values, one per [IMG] line of the Pixtral layout (mistral_large_4_media.py): the result must equal the
    model's own [IMG]-only masked_scatter, [IMG_BREAK] / [IMG_END] keeping their token embedding.
Both name one ref per line, as the engine does for this model; [IMG_BREAK] / [IMG_END] are in no ref.

Hardware:
  * ``1x1``: one Blackhole p150 (no fabric).
        pytest models/demos/deepseek_v3_d_p/tests/test_mistral_large_4_media_splice.py -k 1x1
  * ``4x4``: one 4x4 Galaxy tray half, the model's stage mesh (SP 4 on axis 0, TP 4 on the ring), at the manifest's
    2560-token chunks; a 55x55-token image (1540 px, the largest) crosses the boundary of two chunks, one of its
    lines across it.
        models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh -- \\
            models/demos/deepseek_v3_d_p/tests/test_mistral_large_4_media_splice.py -k 4x4
  * ``4x2``: an 8-chip LoudBox (8x p150b) as SP 4 x TP 2, Fabric2D: the stage's SP and chunk size on half its TP.
        pytest models/demos/deepseek_v3_d_p/tests/test_mistral_large_4_media_splice.py -k 4x2

``lines`` swaps the images for the most refs a chunk can take: one-token-wide images (55 rows of 1 [IMG], the tallest)
back to back from position 0, one [IMG] line per two positions, so the first chunk carries chunk / 2 refs (1280 at
2560, the media manifest's PREFILL_MEDIA_MAX_REFS) and the last image runs on into the second chunk.

test_mistral_large_4_traced_splice_matches_the_eager_one runs the traced path as the runtime does at one chunk a
forward: the transformer's fixed buffers (enable_traced_media) allocated first, the embed + splice warmed and captured
once, then single-chunk forwards staged through TtMediaPrefillRuntime._stage_traced_media and replayed. Each replay must
equal the eager splice of that chunk (computed before the capture) and the torch reference bit for bit, a text-only
replay right after an image replay must leave every token embedding as it is, and no replay may compile a program.
Same hardware and commands (``-k traced``); with TT_METAL_TRACE_ALLOC_TRACKING=1 a buffer allocated while the trace is
live and read by a replay raises.

test_mistral_large_4_media_host.py runs host_setup and the host emulation of the same splice without a device, and
the traced staging and replay sequence on host.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ttnn
from models.demos.common.prefill.media.stub_keys import stub_media_key
from models.demos.common.prefill.media.stub_reader import StubEmbeddingReader
from models.demos.common.prefill.prefill_chunk import PrefillChunk, validate_media_refs
from models.demos.common.prefill.runners.runner_utils import SP_AXIS, TP_AXIS
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import fabric2d_device_params, torus_x_device_params
from models.demos.deepseek_v3_d_p.tests.mistral_large_4_media import (
    IMG,
    IMG_BREAK,
    IMG_END,
    MAX_IMAGE_TOKENS_A_SIDE,
    DictReader,
    chip_major_positions,
    hf_reference,
    line_refs,
    line_rows,
    line_spans,
    pixtral_image_tokens,
    stored_value,
)
from models.demos.deepseek_v3_d_p.tt.media_prefill_runtime import TtMediaPrefillRuntime
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import mesh_shard_dims
from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding
from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer
from models.experimental.kimi_k3_moonvit_v2.service import format as media_format
from models.experimental.kimi_k3_moonvit_v2.service.format import embeddings

HIDDEN = MistralLarge4Config.EMB_SIZE  # 6144
TRACE_REGION_SIZE = 16 * 1024 * 1024  # one embed + splice capture
VOCAB = 64  # small: the splice reads no vocabulary row past the image token ids
CASES = {
    # mesh: (chunk size, the images as (first position, rows, cols), two chunks of one slot)
    (1, 1): (256, [(20, 4, 6), (200, 3, 30)]),  # the second's line [231, 261) crosses the chunk boundary at 256
    # 3080 positions; line 9, [2514, 2569), crosses 2560
    (4, 4): (2560, [(8, 2, 3), (2010, MAX_IMAGE_TOKENS_A_SIDE, MAX_IMAGE_TOKENS_A_SIDE)]),
    (4, 2): (2560, [(8, 2, 3), (2010, MAX_IMAGE_TOKENS_A_SIDE, MAX_IMAGE_TOKENS_A_SIDE)]),
}
LAYOUTS = ["images", "lines"]


def dense_line_images(chunk: int) -> list:
    """One-token-wide images of the most lines (55 x 1 tokens, 110 positions each) back to back from position 0, until
    one runs past ``chunk``: every other position of the first chunk is an [IMG] line of its own."""
    span = len(pixtral_image_tokens(MAX_IMAGE_TOKENS_A_SIDE, 1))
    return [(start, MAX_IMAGE_TOKENS_A_SIDE, 1) for start in range(0, chunk + 1, span)]


def case_images(mesh_shape, layout: str = "images") -> tuple:
    """(chunk size, images) of a case."""
    chunk, images = CASES[tuple(mesh_shape)]
    return chunk, images if layout == "images" else dense_line_images(chunk)


def host_setup(mesh_shape, pixtral: bool, layout: str = "images") -> SimpleNamespace:
    """Everything a case builds before device work: two chunks of slot 0, the images in the Pixtral layout, one ref per
    (chunk, [IMG] line) it overlaps, each line under its own key, the reader, the table, and the expected embedding."""
    sp = mesh_shape[SP_AXIS]
    chunk, images = case_images(mesh_shape, layout)
    chunk_local = chunk // sp
    torch.manual_seed(5)
    table = (torch.randn(VOCAB, HIDDEN) * 0.02).to(torch.bfloat16)
    g = torch.Generator().manual_seed(6)
    seq = torch.randint(IMG_END + 1, VOCAB, (2 * chunk,), generator=g)
    chunks = [PrefillChunk(0, 0, chunk), PrefillChunk(0, chunk, 2 * chunk)]
    stub = StubEmbeddingReader(media_format, HIDDEN)
    values, lines, features = {}, [], []
    for i, (start, rows, cols) in enumerate(images):
        seq[start : start + rows * (cols + 1)] = torch.tensor(pixtral_image_tokens(rows, cols))
        spans = line_spans(start, rows, cols)
        if pixtral:
            image = (torch.randn(rows * cols, HIDDEN, generator=g) * 0.02).to(torch.bfloat16)
            features.append(image)
            for r, (span, line) in enumerate(zip(spans, line_rows(image, cols))):
                key = bytes([i + 1, r]) * 16  # distinct for up to 255 images of up to 256 lines
                values[key] = stored_value(line)
                lines.append((span, key))
        else:
            lines += [(span, stub_media_key(cols, len(lines) + r)) for r, span in enumerate(spans)]
    refs = line_refs(chunks, lines)
    validate_media_refs(refs, chunks)
    if pixtral:
        reader = DictReader(values)
        want = hf_reference(table, seq, torch.cat(features))
    else:
        reader = stub
        want = table[seq.long()].clone()
        for ref in {r.media_key: r for r in refs}.values():
            bits = np.copy(embeddings(stub.fetch(ref.media_key), HIDDEN))
            want[ref.start_pos : ref.end_pos] = torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16)
    positions = chip_major_positions(chunks, sp, chunk_local)
    chip = seq[positions.reshape(-1)].reshape(sp, -1).to(torch.int64)
    return SimpleNamespace(
        sp=sp,
        tp=mesh_shape[TP_AXIS],
        chunk_local=chunk_local,
        table=table,
        seq=seq,
        chunks=chunks,
        refs=refs,
        reader=reader,
        want=want,
        positions=positions,
        chip=chip,
    )


def bare_transformer(mesh_device, embed, reader) -> TtPrefillTransformer:
    """A TtPrefillTransformer with only what its media splice reads: the first rank's embedding, the mesh axes, the
    block-cyclic layout and the reader."""
    model = object.__new__(TtPrefillTransformer)
    model.mesh_device, model.sp_axis, model.tp_axis = mesh_device, SP_AXIS, TP_AXIS
    model.is_first_rank, model.is_balanced, model.embed = True, False, embed
    model._init_media_splicing()
    model.media_embedding_reader = reader
    return model


def composer_dims() -> tuple:
    """ConcatMesh2dToTensor dims for [1, 1, seq, hidden/tp]: seq (2) over the SP axis, hidden (3) over TP."""
    dims = [None, None]
    dims[SP_AXIS], dims[TP_AXIS] = 2, 3
    return tuple(dims)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("pixtral", [False, True], ids=["stub", "pixtral"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param((1, 1), {"fabric_config": None}, id="1x1"),
        pytest.param(
            (4, 4),
            torus_x_device_params(l1_small_size=MistralLarge4Config.L1_SMALL_SIZE),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="4x4",
        ),
        pytest.param(
            (4, 2),
            fabric2d_device_params(l1_small_size=MistralLarge4Config.L1_SMALL_SIZE),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 2), topology="mesh-4x2"),
            id="4x2",
        ),
    ],
    indirect=True,
)
def test_mistral_large_4_embed_splice_is_bit_exact(mesh_device, pixtral, layout):
    mesh_shape = tuple(mesh_device.shape)
    s = host_setup(mesh_shape, pixtral, layout)
    images = case_images(mesh_shape, layout)[1]
    assert int((s.seq == IMG_BREAK).sum()) and int((s.seq == IMG_END).sum()) == len(images)
    assert len({r.media_key for r in s.refs}) == sum(rows for _, rows, _ in images)
    assert not any(bool((s.seq[r.start_pos : r.end_pos] != IMG).any()) for r in s.refs)

    embed = TtParallelEmbedding(
        mesh_device, vocab_size=VOCAB, emb_dim=HIDDEN, torch_weight=s.table, sp_axis=SP_AXIS, tp_axis=TP_AXIS
    )
    ids = ttnn.from_torch(
        s.chip.to(torch.int32).reshape(s.sp, 1, -1),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=mesh_shard_dims(0, SP_AXIS)),
    )
    model = bare_transformer(mesh_device, embed, s.reader)
    hidden = model._splice_media(ttnn.unsqueeze_to_4D(embed(ids)), s.chunks, s.refs)
    got = ttnn.to_torch(
        hidden, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=mesh_shape, dims=composer_dims())
    )
    s_local = 2 * s.chunk_local
    got = got.reshape(s.sp * s_local, HIDDEN).to(torch.bfloat16)
    # Chip-major rows back to natural order, then compare each TP slice.
    back = torch.empty_like(s.want)
    for r in range(s.sp):
        for i, pos in enumerate(s.positions[r].tolist()):
            back[pos] = got[r * s_local + i]
    cols = HIDDEN // s.tp
    for t in range(s.tp):
        sl = slice(t * cols, (t + 1) * cols)
        assert torch.equal(back[:, sl].view(torch.int16), s.want[:, sl].view(torch.int16)), f"TP slice {t}"
    assert model.media_failures == {}
    ttnn.deallocate(hidden)
    ttnn.deallocate(ids)


def _chunk_ids(mesh_device, s, chunk) -> ttnn.Tensor:
    """One chunk's ids as the first rank's H2D drain lays them out: [sp, 1, chunk_local] chip-major, on host."""
    positions = chip_major_positions([chunk], s.sp, s.chunk_local)
    return ttnn.from_torch(
        s.seq[positions.reshape(-1)].reshape(s.sp, 1, -1).to(torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(
            mesh_device, mesh_shape=tuple(mesh_device.shape), dims=mesh_shard_dims(0, SP_AXIS)
        ),
    )


def _chip_major(mesh_device, t, s) -> torch.Tensor:
    """[1, 1, chunk_local, hidden/tp] per chip -> [sp, chunk_local, hidden] bf16, chip-major."""
    mesh_shape = tuple(mesh_device.shape)
    got = ttnn.to_torch(
        t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=mesh_shape, dims=composer_dims())
    )
    return got.reshape(s.sp, s.chunk_local, HIDDEN).to(torch.bfloat16)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("pixtral", [False, True], ids=["stub", "pixtral"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param((1, 1), {"fabric_config": None, "trace_region_size": TRACE_REGION_SIZE}, id="1x1"),
        pytest.param(
            (4, 4),
            torus_x_device_params(l1_small_size=MistralLarge4Config.L1_SMALL_SIZE, trace_region_size=TRACE_REGION_SIZE),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="4x4",
        ),
        pytest.param(
            (4, 2),
            fabric2d_device_params(
                l1_small_size=MistralLarge4Config.L1_SMALL_SIZE, trace_region_size=TRACE_REGION_SIZE
            ),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 2), topology="mesh-4x2"),
            id="4x2",
        ),
    ],
    indirect=True,
)
def test_mistral_large_4_traced_splice_matches_the_eager_one(mesh_device, pixtral, layout):
    mesh_shape = tuple(mesh_device.shape)
    s = host_setup(mesh_shape, pixtral, layout)
    mesh_device.enable_program_cache()
    embed = TtParallelEmbedding(
        mesh_device, vocab_size=VOCAB, emb_dim=HIDDEN, torch_weight=s.table, sp_axis=SP_AXIS, tp_axis=TP_AXIS
    )
    chunk_size = s.chunks[0].actual_end
    # Each chunk's own refs renumbered to chunk 0, as the runner hands prefill_chunk a chunk of a forward.
    refs_of = [[replace(r, chunk_index=0) for r in s.refs if r.chunk_index == k] for k in range(len(s.chunks))]
    assert all(refs_of), "both chunks carry an image"
    # (chunk, refs) per single-chunk forward: images, the image resumed across the chunk boundary, text right after an
    # image replay (the same positions without refs), images again, text again.
    forwards = [(0, refs_of[0]), (1, refs_of[1]), (0, []), (1, refs_of[1]), (1, []), (0, refs_of[0])]

    # Persistent buffers first (the traced splice's, the ids the capture reads), as TtMediaPrefillRuntime.compile
    # orders them ahead of the shared compile's warm passes and capture.
    traced_model = bare_transformer(mesh_device, embed, s.reader)
    traced_model.enable_traced_media(chunk_size)
    ids = ttnn.to_device(_chunk_ids(mesh_device, s, s.chunks[0]), mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    runtime = object.__new__(TtMediaPrefillRuntime)
    runtime.model, runtime.media_embedding_reader = traced_model, s.reader

    # The eager splice of every forward, before the capture, so its own buffers are not allocated while a trace is live.
    eager_model = bare_transformer(mesh_device, embed, s.reader)
    eager = []
    for k, refs in forwards:
        eager_ids = ttnn.to_device(
            _chunk_ids(mesh_device, s, s.chunks[k]), mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        h = ttnn.unsqueeze_to_4D(embed(eager_ids))
        out = eager_model._splice_media(h, [s.chunks[k]], refs)
        eager.append(_chip_major(mesh_device, out, s))
        if out is not h:
            ttnn.deallocate(h)
        ttnn.deallocate(out)
        ttnn.deallocate(eager_ids)

    def forward():  # what TtPrefillTransformer.forward records on a traced first rank: embed, then the splice
        return traced_model._splice_traced(ttnn.unsqueeze_to_4D(embed(ids)))

    ttnn.deallocate(forward())  # warm: compiles every program the capture records
    ttnn.synchronize_device(mesh_device)
    programs = mesh_device.num_program_cache_entries()
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    out = forward()
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    assert mesh_device.num_program_cache_entries() == programs, "the capture compiled a program"

    try:
        for f, ((k, refs), want_eager) in enumerate(zip(forwards, eager)):
            chunk = s.chunks[k]
            ttnn.copy_host_to_device_tensor(_chunk_ids(mesh_device, s, chunk), ids, cq_id=0)
            runtime._stage_traced_media(traced_model.traced_media, [chunk], refs)  # prefill_chunk's staging
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)
            got = _chip_major(mesh_device, out, s)
            assert torch.equal(got.view(torch.int16), want_eager.view(torch.int16)), f"forward {f}: traced != eager"
            positions = chip_major_positions([chunk], s.sp, s.chunk_local)
            if refs:
                want = s.want[positions]
            else:  # the token embeddings, image placeholders included: nothing of the last replay's images is left
                want = s.table[s.seq[positions].long()]
            assert torch.equal(got.view(torch.int16), want.view(torch.int16)), f"forward {f}: (chunk {k}, refs {refs})"
        assert mesh_device.num_program_cache_entries() == programs, "a replay compiled a program"
        assert traced_model.media_failures == {}
    finally:
        ttnn.release_trace(mesh_device, tid)
        traced_model.release_traced_media()  # after the trace that reads its buffers
        ttnn.deallocate(out)
        ttnn.deallocate(ids)
