# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""What a text-only traced replay pays for the splice, and what the second capture costs.

One chip's worth of kimi_k3_1_media.json: 2560 positions, hidden/tp = 7168/4 = 1792, table height 2592
(about 9.3 MB). Two captures of embed, one with MediaSplice.apply and one without. Replaying both on a
forward with no image is the splice's cost on a text-only trace. The byte and time gap between the
captures is option A's extra trace memory and capture time (PREFILL_MEDIA_DUAL_TRACE).

Option B, a fused in-place splice that returns immediately when the image count is zero, is not
implemented. It would remove the second capture. The numbers here are what decides whether A stays on.

Not in the bh_p150 unit leg (that budget stays 2 minutes). Run on a LoudBox, from TT_METAL_HOME:

    pytest models/demos/deepseek_v3_d_p/tests/kimi_k3/test_media_splice_trace_cost.py -v
"""

from __future__ import annotations

import statistics
import time

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.media.splice import fixed_table_height
from models.demos.common.prefill.media.stub_keys import stub_media_key
from models.demos.common.prefill.prefill_chunk import MediaRef, PrefillChunk
from models.demos.deepseek_v3_d_p.tt.kimi_k3.media_splice import kimi_media_splice
from models.demos.deepseek_v3_d_p.tt.kimi_k3.media_stub_reader import StubEmbeddingReader
from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding
from models.experimental.kimi_k3_moonvit_v2.service.format import embeddings

# One chip of the media manifest: SP group 4, TP group 4, four 2560-token chunks, hidden 7168.
S_LOCAL = 2560
HIDDEN = 7168 // 4
N_CHUNKS = 4
CHUNK_LOCAL = S_LOCAL // N_CHUNKS
VOCAB = 64
PLACEHOLDER = 17
TRACE_REGION_SIZE = 128 * 1024 * 1024
REPLAYS = 5


def _trace_bytes(mesh_device) -> int:
    region = ttnn.get_memory_view(mesh_device, ttnn.BufferType.TRACE)
    return region.total_bytes_allocated_per_bank * region.num_banks


def _median_replay_s(mesh_device, tid: int) -> float:
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    samples = []
    for _ in range(REPLAYS):
        t0 = time.perf_counter()
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples)


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize(
    "device_params", [{"fabric_config": None, "trace_region_size": TRACE_REGION_SIZE}], indirect=True
)
def test_text_only_trace_splice_cost(mesh_device):
    """Log the text-only splice cost and option A's extra trace memory and capture time. One image replay
    must still match torch, so a broken splice cannot report a tidy number."""
    assert fixed_table_height(S_LOCAL) == 2592
    mesh_device.enable_program_cache()
    torch.manual_seed(0)
    table = (torch.randn(VOCAB, HIDDEN) * 0.02).to(torch.bfloat16)
    reader = StubEmbeddingReader(HIDDEN)
    embed = TtParallelEmbedding(mesh_device, vocab_size=VOCAB, emb_dim=HIDDEN, torch_weight=table, sp_axis=0, tp_axis=1)
    splice = kimi_media_splice(
        mesh_device,
        hidden=HIDDEN,
        sp=1,
        s_total=S_LOCAL,
        mesh_shape=(1, 1),
        sp_axis=0,
        tp_axis=1,
        reader=reader,
    )
    ids = ttnn.from_torch(
        torch.ones(1, 1, S_LOCAL, dtype=torch.int32),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(1, 1), dims=(0, None)),
    )

    def forward(with_splice: bool):
        emb = ttnn.unsqueeze_to_4D(embed(ids))
        if not with_splice:
            return emb
        out = splice.apply(emb)
        ttnn.deallocate(emb)
        return out

    ttnn.deallocate(forward(True))
    ttnn.deallocate(forward(False))
    ttnn.synchronize_device(mesh_device)
    programs = mesh_device.num_program_cache_entries()

    def capture(with_splice: bool):
        before = _trace_bytes(mesh_device)
        t0 = time.perf_counter()
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        out = forward(with_splice)
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        ttnn.synchronize_device(mesh_device)
        return tid, out, time.perf_counter() - t0, _trace_bytes(mesh_device) - before

    try:
        with_tid, with_out, with_capture_s, with_bytes = capture(True)
        without_tid, without_out, without_capture_s, without_bytes = capture(False)
        assert mesh_device.num_program_cache_entries() == programs, "a capture compiled a program"

        with_s = _median_replay_s(mesh_device, with_tid)
        without_s = _median_replay_s(mesh_device, without_tid)
        got_with = ttnn.to_torch(with_out, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
        got_without = ttnn.to_torch(without_out, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
        want = table[1].to(torch.bfloat16).view(torch.int16).expand(S_LOCAL, HIDDEN)
        assert torch.equal(got_with.reshape(S_LOCAL, HIDDEN).view(torch.int16), want)
        assert torch.equal(got_without.reshape(S_LOCAL, HIDDEN).view(torch.int16), want)

        chunks = [PrefillChunk(0, k * CHUNK_LOCAL, (k + 1) * CHUNK_LOCAL) for k in range(N_CHUNKS)]
        ref = MediaRef(0, 8, 40, stub_media_key(32, 0))
        assert splice.stage(chunks, [ref])
        ttnn.execute_trace(mesh_device, with_tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        got = ttnn.to_torch(with_out, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
        got = got.reshape(S_LOCAL, HIDDEN).to(torch.bfloat16)
        bits = np.copy(embeddings(reader.fetch(ref.media_key), HIDDEN))
        rows = torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16)
        assert torch.equal(got[8:40].view(torch.int16), rows.view(torch.int16))
        assert torch.equal(got[:8].view(torch.int16), want[:8])

        table_mb = splice.height * HIDDEN * 2 / 1e6
        logger.info(
            f"[media trace cost] one chip of the media manifest: s_local={S_LOCAL}, hidden/tp={HIDDEN}, "
            f"table {splice.height} rows, {table_mb:.2f} MB"
        )
        logger.info(
            f"[media trace cost] text-only replay with splice {1e3 * with_s:.3f} ms, "
            f"without splice {1e3 * without_s:.3f} ms, "
            f"splice cost {1e3 * (with_s - without_s):.3f} ms (median of {REPLAYS})"
        )
        logger.info(
            f"[media trace cost] option A extra capture {without_capture_s:.3f} s "
            f"(with-splice capture {with_capture_s:.3f} s), "
            f"extra trace memory {without_bytes / 2**20:.2f} MB "
            f"(with-splice capture {with_bytes / 2**20:.2f} MB). "
            "Option B (one fused op that returns immediately when the image count is zero) would drop this."
        )
    finally:
        for tid in (locals().get("with_tid"), locals().get("without_tid")):
            if tid is not None:
                ttnn.release_trace(mesh_device, tid)
        splice.release()
        ttnn.deallocate(ids)
