# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Bit-exact image splice on Mistral Large 4's first rank, against a torch reference. No encoder, no checkpoint.

The splice runs as TtPrefillTransformer runs it (ByPositionMediaSplicing._splice_media on a transformer with just its
embedding: fetch, plan, KimiMediaSplice), at Mistral Large 4's hidden size (6144) over a small random
vocabulary. Two readers:
  * the stub reader (PREFILL_MEDIA_STUB_EMBEDDINGS=1's): every position a ref covers takes the stub's rows;
  * fixed stored values in the Pixtral layout (mistral_large_4_media.py): the result must equal the model's own
    [IMG]-only masked_scatter, [IMG_BREAK] / [IMG_END] keeping their token embedding.

Hardware:
  * ``1x1``: one Blackhole p150 (no fabric).
        pytest models/demos/deepseek_v3_d_p/tests/test_mistral_large_4_media_splice.py -k 1x1
  * ``4x4``: one 4x4 Galaxy tray half, the model's stage mesh (SP 4 on axis 0, TP 4 on the ring), at the manifest's
    2560-token chunks; a 55x55-token image (1540 px, the largest) crosses the boundary of two chunks.
        models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh -- \\
            models/demos/deepseek_v3_d_p/tests/test_mistral_large_4_media_splice.py -k 4x4

test_mistral_large_4_media_host.py runs host_setup and the host emulation of the same splice without a device.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ttnn
from models.demos.common.prefill.media.stub_keys import stub_media_key
from models.demos.common.prefill.media.stub_reader import StubEmbeddingReader
from models.demos.common.prefill.prefill_chunk import MediaRef, PrefillChunk, validate_media_refs
from models.demos.common.prefill.runners.runner_utils import SP_AXIS, TP_AXIS
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params
from models.demos.deepseek_v3_d_p.tests.mistral_large_4_media import (
    IMG_BREAK,
    IMG_END,
    MAX_IMAGE_TOKENS_A_SIDE,
    DictReader,
    chip_major_positions,
    hf_reference,
    pixtral_image_tokens,
    pixtral_stored_rows,
    stored_value,
)
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import mesh_shard_dims
from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding
from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer
from models.experimental.kimi_k3_moonvit_v2.service import format as media_format
from models.experimental.kimi_k3_moonvit_v2.service.format import embeddings

HIDDEN = MistralLarge4Config.EMB_SIZE  # 6144
VOCAB = 64  # small: the splice reads no vocabulary row past the image token ids
CASES = {
    # mesh: (chunk size, the images as (first position, rows, cols), two chunks of one slot)
    (1, 1): (256, [(20, 4, 6), (200, 3, 30)]),  # the second (93 positions) crosses the chunk boundary at 256
    (4, 4): (2560, [(8, 2, 3), (2000, MAX_IMAGE_TOKENS_A_SIDE, MAX_IMAGE_TOKENS_A_SIDE)]),  # 3080 positions
}


def host_setup(mesh_shape, pixtral: bool) -> SimpleNamespace:
    """Everything a case builds before device work: two chunks of slot 0, the images in the Pixtral layout, one ref per
    (chunk, image) it overlaps naming the whole image, the reader, the table, and the expected embedding."""
    sp = mesh_shape[SP_AXIS]
    chunk, images = CASES[tuple(mesh_shape)]
    chunk_local = chunk // sp
    torch.manual_seed(5)
    table = (torch.randn(VOCAB, HIDDEN) * 0.02).to(torch.bfloat16)
    g = torch.Generator().manual_seed(6)
    seq = torch.randint(IMG_END + 1, VOCAB, (2 * chunk,), generator=g)
    chunks = [PrefillChunk(0, 0, chunk), PrefillChunk(0, chunk, 2 * chunk)]
    stub = StubEmbeddingReader(media_format, HIDDEN)
    values, refs, features = {}, [], []
    for i, (start, rows, cols) in enumerate(images):
        span = rows * (cols + 1)
        seq[start : start + span] = torch.tensor(pixtral_image_tokens(rows, cols))
        if pixtral:
            key = bytes([i + 1]) * 32
            image = (torch.randn(rows * cols, HIDDEN, generator=g) * 0.02).to(torch.bfloat16)
            features.append(image)
            values[key] = stored_value(pixtral_stored_rows(image, rows, cols, table))
        else:
            key = stub_media_key(span, i)
        for k, c in enumerate(chunks):
            if start < c.actual_end and start + span > c.actual_start:
                refs.append(MediaRef(k, start, start + span, key))
    refs.sort(key=lambda r: (r.chunk_index, r.start_pos))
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
    ],
    indirect=True,
)
def test_mistral_large_4_embed_splice_is_bit_exact(mesh_device, pixtral):
    mesh_shape = tuple(mesh_device.shape)
    s = host_setup(mesh_shape, pixtral)
    assert int((s.seq == IMG_BREAK).sum()) and int((s.seq == IMG_END).sum()) == len({r.media_key for r in s.refs})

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
