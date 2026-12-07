# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""4x4 bit-exact splice on both SP axes. Galaxy / manual only: not in the bh_p150 CI command.

A 4x4 stage can carry SP on either mesh axis, TP taking the other (``PREFILL_SP_AXIS``):
kimi_k3_1.json uses axis 0, kimi_k3_1_packed.json (the base of kimi_k3_1_media.json) and
run_4x4_stage_tests.sh use axis 1, so this runs both. One image crosses the boundary between two
chunks. For each axis the id block and the embedding are sharded that way, the ids read back
chip-major are checked against the refs, and the gathered hidden is compared as four TP slices.
The splice runs no collective, so the 4x4 block's [LINE, RING] fabric serves either axis.

On one 4x4 block of a Galaxy (the script narrows the mesh to [4, 4]):

    models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh -- \\
        models/demos/deepseek_v3_d_p/tests/kimi_k3/test_media_splice_4x4.py -v
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ttnn
from models.demos.common.prefill.media.stub_keys import stub_media_key
from models.demos.common.prefill.prefill_chunk import MediaRef, PrefillChunk, validate_media_refs
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params
from models.demos.deepseek_v3_d_p.tests.kimi_k3.media_helpers import (
    assert_chip_major_placeholders,
    chip_major_ids,
    chip_major_positions,
)
from models.demos.deepseek_v3_d_p.tt.kimi_k3.media_splice import kimi_media_splice
from models.demos.deepseek_v3_d_p.tt.kimi_k3.media_stub_reader import StubEmbeddingReader
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import mesh_shard_dims
from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding
from models.experimental.kimi_k3_moonvit_v2.service.format import embeddings

MESH = (4, 4)
SP_AXES = (0, 1)
VOCAB, HIDDEN, CHUNK_LOCAL = 64, 128, 32
PLACEHOLDER = 17


def composer_dims(sp_axis: int) -> tuple:
    """ConcatMesh2dToTensor dims for [1, 1, seq, hidden/tp]: seq (2) over the SP axis, hidden (3) over TP."""
    dims = [None, None]
    dims[sp_axis], dims[1 - sp_axis] = 2, 3
    return tuple(dims)


def host_setup(sp_axis: int) -> SimpleNamespace:
    """Everything the 4x4 test builds before device work: two chunks of one slot, one image crossing the chunk
    boundary at 128, the refs (checked with validate_media_refs, as the runner does), and the chip-major ids.
    test_media_splice_host.py runs this on both SP axes without a device."""
    tp_axis = 1 - sp_axis
    sp, tp = MESH[sp_axis], MESH[tp_axis]
    chunk = sp * CHUNK_LOCAL
    assert (sp, tp) == (4, 4) and chunk == 128
    assert HIDDEN != VOCAB and HIDDEN % tp == 0
    torch.manual_seed(2)
    table = (torch.randn(VOCAB, HIDDEN) * 0.02).to(torch.bfloat16)
    g = torch.Generator().manual_seed(3)
    seq = torch.randint(1, VOCAB, (chunk * 2,), generator=g)
    seq[seq == PLACEHOLDER] = PLACEHOLDER + 1  # the image positions are the only placeholders
    # One 20-token image at [120, 140): 8 tokens in chunk 0, 12 in chunk 1. Each chunk's ref names the whole image.
    lo, hi = 120, 140
    seq[lo:hi] = PLACEHOLDER
    key = stub_media_key(hi - lo, 0)
    refs = [MediaRef(0, lo, hi, key), MediaRef(1, lo, hi, key)]
    chunks = [PrefillChunk(0, 0, chunk), PrefillChunk(0, chunk, chunk * 2)]
    validate_media_refs(refs, chunks)
    # Natural order is not chip-major. Build chip-major ids the same way the plan's positions read them.
    positions = chip_major_positions(chunks, sp, CHUNK_LOCAL)
    chip = seq[positions.reshape(-1)].reshape(sp, -1).to(torch.int64)
    assert_chip_major_placeholders(chip, chunks, refs, placeholder_id=PLACEHOLDER)
    return SimpleNamespace(
        sp=sp,
        tp=tp,
        tp_axis=tp_axis,
        table=table,
        seq=seq,
        lo=lo,
        hi=hi,
        key=key,
        refs=refs,
        chunks=chunks,
        positions=positions,
        chip=chip,
    )


@pytest.mark.parametrize("sp_axis", SP_AXES, ids=[f"sp{a}" for a in SP_AXES])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            MESH,
            torus_x_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=MESH, topology="mesh-4x4"),
            id="4x4",
        )
    ],
    indirect=True,
)
def test_kimi_embed_splice_on_4x4_is_bit_exact(mesh_device, sp_axis):
    s = host_setup(sp_axis)
    sp, tp, tp_axis, chip, chunks, refs, positions = s.sp, s.tp, s.tp_axis, s.chip, s.chunks, s.refs, s.positions
    reader = StubEmbeddingReader(HIDDEN)

    embed = TtParallelEmbedding(
        mesh_device, vocab_size=VOCAB, emb_dim=HIDDEN, torch_weight=s.table, sp_axis=sp_axis, tp_axis=tp_axis
    )
    ids = ttnn.from_torch(
        chip.to(torch.int32).reshape(sp, 1, -1),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH, dims=mesh_shard_dims(0, sp_axis)),
    )
    # The ids read back from the device, chip-major, are the placeholder where each ref covers them.
    assert torch.equal(chip_major_ids(mesh_device, ids, sp_axis), chip)
    assert_chip_major_placeholders(chip_major_ids(mesh_device, ids, sp_axis), chunks, refs, placeholder_id=PLACEHOLDER)

    hidden = ttnn.unsqueeze_to_4D(embed(ids))
    splice = kimi_media_splice(
        mesh_device,
        hidden=HIDDEN,
        sp=sp,
        s_total=hidden.shape[2] * sp,
        mesh_shape=MESH,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        reader=reader,
    )
    assert splice.stage(chunks, refs)
    hidden = splice.apply(hidden)
    got = ttnn.to_torch(
        hidden,
        mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=MESH, dims=composer_dims(sp_axis)),
    )
    got = got.reshape(sp * CHUNK_LOCAL * 2, HIDDEN).to(torch.bfloat16)
    bits = np.copy(embeddings(reader.fetch(s.key), HIDDEN))
    image = torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16)
    natural = s.table[s.seq.long()].clone()
    natural[s.lo : s.hi] = image
    # Chip-major rows back to natural order, then compare each TP slice.
    back = torch.empty_like(natural)
    for r in range(sp):
        for i, pos in enumerate(positions[r].tolist()):
            back[pos] = got[r * (CHUNK_LOCAL * 2) + i]
    cols = HIDDEN // tp
    for t in range(tp):
        sl = slice(t * cols, (t + 1) * cols)
        assert torch.equal(back[:, sl].view(torch.int16), natural[:, sl].view(torch.int16)), f"TP slice {t}"
    ttnn.deallocate(hidden)
    ttnn.deallocate(ids)
