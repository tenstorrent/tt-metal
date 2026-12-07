# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Single-card bit-exact check: Kimi's 1D embed plus the image splice, against a torch reference.

One mesh, several cases in one test so the card is opened once. Hidden is not the vocab size.
No encoder and no checkpoint. One Blackhole p150 (1x1, no fabric).

    pytest models/demos/deepseek_v3_d_p/tests/kimi_k3/test_media_splice.py
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import ttnn
from models.demos.common.prefill.media.stub_keys import stub_media_key
from models.demos.common.prefill.prefill_chunk import MediaRef, PrefillChunk, validate_media_refs
from models.demos.deepseek_v3_d_p.tests.kimi_k3.media_helpers import assert_placeholder_positions, chip_major_ids
from models.demos.deepseek_v3_d_p.tt.kimi_k3.media_splice import kimi_media_splice
from models.demos.deepseek_v3_d_p.tt.kimi_k3.media_stub_reader import StubEmbeddingReader
from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding
from models.experimental.kimi_k3_moonvit_v2.service.format import embeddings

VOCAB, HIDDEN, CHUNK = 128, 96, 64
PLACEHOLDER = 17


def _device_tokens(mesh_device, tokens: torch.Tensor) -> ttnn.Tensor:
    rows = tokens.to(torch.int32).reshape(1, 1, -1)
    return ttnn.from_torch(
        rows,
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, None)),
    )


def _bf16_rows(reader, key: bytes) -> torch.Tensor:
    bits = np.copy(embeddings(reader.fetch(key), HIDDEN))
    return torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16)


def _run(mesh_device, embed, reader, table, tokens, refs, chunks):
    validate_media_refs(refs, chunks)
    assert_placeholder_positions(tokens.tolist(), refs, chunks, placeholder_id=PLACEHOLDER)
    want = table[tokens.long()].clone()
    seen = set()
    for ref in refs:
        if ref.media_key in seen:
            continue
        seen.add(ref.media_key)
        rows = _bf16_rows(reader, ref.media_key)
        lo, hi = max(ref.start_pos, 0), min(ref.end_pos, len(tokens))
        want[lo:hi] = rows[lo - ref.start_pos : lo - ref.start_pos + (hi - lo)]
    ids = _device_tokens(mesh_device, tokens.to(torch.int32))
    # One SP rank, so the id block reads back in natural order.
    assert torch.equal(chip_major_ids(mesh_device, ids, 0), tokens.reshape(1, -1).long())
    hidden = ttnn.unsqueeze_to_4D(embed(ids))
    if refs:
        splice = kimi_media_splice(
            mesh_device,
            hidden=HIDDEN,
            sp=1,
            s_total=hidden.shape[2],
            mesh_shape=(1, 1),
            sp_axis=0,
            tp_axis=1,
            reader=reader,
        )
        assert splice.stage(chunks, refs)
        hidden = splice.apply(hidden)
    got = ttnn.to_torch(hidden, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
    got = got.reshape(len(tokens), HIDDEN).to(torch.bfloat16)
    ttnn.deallocate(hidden)
    ttnn.deallocate(ids)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [{"fabric_config": None}], indirect=True)
def test_kimi_embed_splice_matches_torch(mesh_device):
    torch.manual_seed(0)
    assert HIDDEN != VOCAB
    table = (torch.randn(VOCAB, HIDDEN) * 0.02).to(torch.bfloat16)
    reader = StubEmbeddingReader(HIDDEN)
    embed = TtParallelEmbedding(mesh_device, vocab_size=VOCAB, emb_dim=HIDDEN, torch_weight=table, sp_axis=0, tp_axis=1)
    g = torch.Generator().manual_seed(1)

    def tokens_of(n, spans):
        ids = torch.randint(1, VOCAB, (n,), generator=g)
        refs = []
        for i, (start, count) in enumerate(spans):
            ids[start : start + count] = PLACEHOLDER
            refs.append(MediaRef(0, start, start + count, stub_media_key(count, i)))
        return ids, refs

    text, refs = tokens_of(CHUNK, [])
    _run(mesh_device, embed, reader, table, text, [], [PrefillChunk(0, 0, CHUNK)])

    one, refs = tokens_of(CHUNK, [(8, 16), (40, 12)])
    _run(mesh_device, embed, reader, table, one, refs, [PrefillChunk(0, 0, CHUNK)])

    # One image from token 50 through 78, across two 64-token chunks. Both refs name the whole image.
    span_n = 28
    key = stub_media_key(span_n, 7)
    seq = torch.randint(1, VOCAB, (CHUNK * 2,), generator=g)
    seq[50:78] = PLACEHOLDER
    span_refs = [MediaRef(0, 50, 78, key), MediaRef(1, 50, 78, key)]
    chunks = [PrefillChunk(0, 0, CHUNK), PrefillChunk(0, CHUNK, CHUNK * 2)]
    _run(mesh_device, embed, reader, table, seq, span_refs, chunks)
