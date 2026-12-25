# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Packed (multi-chunk) prefill forwards for Kimi-K3.1, on synthetic weights.

K3.1 is K3 with Gated DSA on its full-attention layers, so a packed forward runs each DSA layer's attention once per
chunk with that chunk's own indexer: the chunk's index keys go to its slot of the index cache, and its top-k runs
over its own slot's prefix. Nothing indexer-related crosses chunks, layers or pipeline ranks: K3.1 has no
`indexer_types`, so every DSA layer owns its indexer (passes_indexer_indices is False). These tests are the K3.1
counterparts of `test_k3_prefill_multiuser.py`, with the index cache compared beside the KV cache and the KDA carries.

* test_k31_packed_forward_matches_one_chunk_forwards: the K3 packed schedule (partial chunks, one user's consecutive
  chunks in one forward, users at different depths, empty tail chunks) against each chunk alone in its own forward on
  the same model, then against a model built for one chunk per forward. Plain residual stream: bit-exact output, KV,
  index cache and KDA carries. AttnRes: PCC bars (it rounds a row by its position in the call; see the K3 test).
* test_k31_packed_traced_matches_eager: the same schedule through TtKimiK3Runtime.prefill_forward with use_trace
  (one capture per real-chunk count, every chunk position's slot and bounds read on device; a forward with an empty
  tail replays the capture in which that tail skips its attention) must leave the caches and carries the eager
  packed forward leaves, bit for bit. Every forward with an empty tail replays its own capture, and no capture or
  replay compiles a program.
* test_k31_packed_pipeline_matches_one_rank: the K3.1 runtime split over two pipeline ranks on one mesh (layers 0-11
  and 12-15, two DSA layers each side), packed activations handed rank to rank and D2H acks from rank 0, must match
  one rank (plain residual, eager: bit-exact), and traced must match eager on both ranks (bit-exact), at two and at
  four chunks per forward; the handoff rank 0 sends for a forward with an empty tail is compared too. No indexer
  indices cross the boundary.
* test_k31_packed_traced_media_matches_eager: the traced-against-eager check with images spliced on the first rank
  (KimiMediaSplice, stub image rows): images inside a chunk, across a chunk boundary inside one forward and across
  two forwards (the second resumes mid-image), in a partial chunk, filling a whole chunk, and text-only forwards in
  between. Traced media must leave the caches and carries eager media leaves, bit for bit, and differ from a text-only
  eager run of the same tokens (the image rows reached the model).
* test_k31_single_chunk_traced_media_matches_eager: the same check at one chunk per forward (kimi_k3_1.json's shape
  with media on), through prefill_chunk: the first rank's received metadata carries the media ref slots after the
  chunk record, and the single capture splices what was staged before each replay.
* test_k31_single_chunk_traced_video_matches_eager: the single-chunk check with a video's segments, stub values with
  video headers, every ref slot in use.
* test_k31_real_moe_packed_traced_matches_eager: the traced-against-eager check on layers 0-4 with the model's own
  LatentMoE (the MoE block) on random weights, on the 4x4 stage, at two and at four chunks per forward. Four
  2,560-token chunks are the production forward: 2,560 MoE rows per SP chip, all of them real in one forward of the
  schedule. Partial forwards also run against a full-loop control.
* test_k31_real_moe_packed_eager_warmup: a fresh eager runtime with one MoE layer, before any trace warmup.

Synthetic weights. Tests outside the real MoE cases use the dense-FFN stand-in from synthetic.py.
"""

import gc

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.media.stub_keys import stub_media_key
from models.demos.common.prefill.media.stub_reader import StubEmbeddingReader
from models.demos.common.prefill.prefill_chunk import (
    INVALID_SLOT,
    MediaRef,
    PrefillChunk,
    pack_forward_metadata,
    packed_forward_capabilities,
    packed_forward_refusals,
    validate_chunks,
)
from models.demos.deepseek_v3_d_p.reference.kimi_k3_1_config import KimiK31Config
from models.demos.deepseek_v3_d_p.tests.kda.utils import read_slab_layer
from models.demos.deepseek_v3_d_p.tests.kimi_k3.synthetic import (
    CACHE_LEN,
    DENSE_FFN_CONFIG,
    build_stack,
    hf_config,
    placements,
    release,
    run_params,
    stage_layout,
    synthetic_state_dict,
    token_ids,
    use_synthetic_moe,
    window,
)
from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_k3_prefill_multiuser import _PlainK3Runtime, _read_d2h_records
from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import deallocate_state
from models.demos.deepseek_v3_d_p.tt.kimi_k3.residual import PlainResidualStream
from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import mesh_shard_dims
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import MoEBlock, to_mesh_order
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import TtMoEBlockFfn, release_blocks
from models.demos.deepseek_v3_d_p.tt.runners.adapters.kimi_k3_1 import KimiK31Adapter
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntimeConfig
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat
from models.demos.deepseek_v3_d_p.utils.test_utils import gather_cache_natural
from models.experimental.kimi_k3_moonvit_v2.service import format as media_format
from tt_py_test_utils_common.utils_for_testing import comp_pcc

# Layers 0-7: KDA 0-2 and 4-6, DSA 3 and 7 (two DSA layers, so the index cache has two layer slots per user).
NUM_LAYERS = 8
FORWARD_CHUNKS = 2
# The K3 test's bars, which K3.1 shares: AttnRes rounds a row by its position in the call (packed output >= 0.995,
# state >= 0.998); a model built for one chunk per forward runs every matmul on fewer rows (>= 0.99).
PACKED_OUTPUT_PCC = 0.995
PACKED_STATE_PCC = 0.998
SINGLE_MODEL_OUTPUT_PCC = 0.99
DISTINCT_USERS_MAX_PCC = 0.99
TRACE_REGION_SIZE = 256 * 1024 * 1024
SINGLE_CHUNK_MEDIA_MAX_REFS = 40
# The model's L1_SMALL plus 512 B, as in the K3 test: the packed test builds a packed model and then a one-chunk model
# on one device, and the eager pipeline test one rank and then two, and at the model's own size the later builds ran
# out of L1_SMALL for an all-gather's global semaphores (galaxy 8x4, jobs 220836 and 221293), though the earlier
# models were freed.
PACKED_TEST_L1_SMALL_SIZE = KimiK31Config.L1_SMALL_SIZE + 512
# A pipeline split lands on an AttnRes block edge (a multiple of 12); layers 0-11 and 12-15 hold DSA layers 3, 7, 11
# and 15.
PIPELINE_LAYERS = 16
PIPELINE_SPLIT = 12
# The real-MoE stack: layers 0-3 hold every K3.1 layer kind (0 KDA + dense FFN, 1-2 KDA + MoE, 3 DSA + MoE). Layer 4
# (KDA + MoE) is there for its carries: they are the compared state that the DSA layer's MoE output reaches (the
# last layer's MoE output reaches none: the comparison reads caches and carries, not the stack's output).
REAL_MOE_LAYERS = 5
# The real-MoE test's mesh: the 4x4 stage only (production packs four chunks on it), opened as a mesh that runs the
# MoE block (its fabric payload).
REAL_MOE_PLACEMENTS = [
    p for p in placements(moe_block=True, trace_region_size=TRACE_REGION_SIZE) if tuple(p.values[0]) == (4, 4)
]


def _schedule(mesh_device):
    """(user lengths, forwards): the K3 packed schedule at the mesh layout's chunk (`stage_layout`: 8x4 or a 4x4
    stage). User u lives in slot u. Starts are chunk-aligned (no rotated token layout) and 32-aligned (KDA); ends are
    not."""
    C = stage_layout(mesh_device).chunk
    lengths = [3 * C, C + 704, 896, 2 * C]
    E = PrefillChunk(0, 0, 0)
    forwards = [
        [PrefillChunk(0, 0, C), PrefillChunk(1, 0, C)],
        [PrefillChunk(0, C, 2 * C), E],
        [PrefillChunk(3, 0, C), PrefillChunk(3, C, 2 * C)],
        [PrefillChunk(2, 0, 896), PrefillChunk(0, 2 * C, 3 * C)],
        [PrefillChunk(1, C, C + 704), E],
    ]
    return lengths, forwards


def _schedule4(mesh_device):
    """(user lengths, forwards) at four chunks per forward, the production shape: forwards with 3, 1, 2, 4, 1, 3, 2
    and 1 real chunks, so every partial capture replays two or three times, with other captures in between, and one
    zero block fills up to three empty positions of a forward. The last forward is a partial chunk alone."""
    C = stage_layout(mesh_device).chunk
    lengths = [6 * C, C + 704, C + 896, 6 * C + 1344]
    E = PrefillChunk(0, 0, 0)
    forwards = [
        [PrefillChunk(0, 0, C), PrefillChunk(1, 0, C), PrefillChunk(2, 0, C), E],
        [PrefillChunk(0, C, 2 * C), E, E, E],
        [PrefillChunk(3, 0, C), PrefillChunk(3, C, 2 * C), E, E],
        [
            PrefillChunk(0, 2 * C, 3 * C),
            PrefillChunk(1, C, C + 704),
            PrefillChunk(2, C, C + 896),
            PrefillChunk(3, 2 * C, 3 * C),
        ],
        [PrefillChunk(0, 3 * C, 4 * C), E, E, E],
        [PrefillChunk(3, 3 * C, 4 * C), PrefillChunk(3, 4 * C, 5 * C), PrefillChunk(0, 4 * C, 5 * C), E],
        [PrefillChunk(0, 5 * C, 6 * C), PrefillChunk(3, 5 * C, 6 * C), E, E],
        [PrefillChunk(3, 6 * C, 6 * C + 1344), E, E, E],
    ]
    return lengths, forwards


def _schedule1(mesh_device):
    """(user lengths, forwards) at one chunk per forward: two users' chunks interleaved, the last one partial."""
    C = stage_layout(mesh_device).chunk
    lengths = [2 * C, C + 704]
    forwards = [
        [PrefillChunk(0, 0, C)],
        [PrefillChunk(1, 0, C)],
        [PrefillChunk(0, C, 2 * C)],
        [PrefillChunk(1, C, C + 704)],
    ]
    return lengths, forwards


def _schedule1_media(mesh_device):
    """Media items for `_schedule1`, as (user, start, tokens, seed): one crossing user 0's chunk boundary (forward 0
    holds its head, forward 2 resumes it partway) and one inside user 1's first chunk. Forward 3 is text-only after
    a forward with media."""
    C = stage_layout(mesh_device).chunk
    return [(0, C - 96, 256, 0), (1, 64, 200, 1)]


def _schedule1_video(mesh_device):
    """A video for `_schedule1`, as (user, start, tokens, seed): user 0's two chunks filled with segments, each its
    timestamp's text tokens then its pads, SINGLE_CHUNK_MEDIA_MAX_REFS of them a chunk at 2560 positions a chunk
    (MoonViT's 64-position segment: 7 text tokens, 57 pads). User 1 stays text-only, so its forwards follow a forward
    that staged a full set of refs."""
    C = stage_layout(mesh_device).chunk
    period = max(5, -(-C // SINGLE_CHUNK_MEDIA_MAX_REFS))
    text = max(2, 7 * period // 64)
    blocks = [(0, lo + text, period - text, 100 + i) for i, lo in enumerate(range(0, 2 * C - period + 1, period))]
    per_chunk = max(sum(lo < k * C + C and lo + n > k * C for _, lo, n, _ in blocks) for k in range(2))
    assert per_chunk <= SINGLE_CHUNK_MEDIA_MAX_REFS, per_chunk
    assert C != 2560 or per_chunk == SINGLE_CHUNK_MEDIA_MAX_REFS, per_chunk
    return blocks


def _received_metadata(mesh_device, chunks, refs):
    """The first rank's H2D metadata for a forward: its chunk records followed by SINGLE_CHUNK_MEDIA_MAX_REFS ref
    slots."""
    words = torch.frombuffer(
        bytearray(pack_forward_metadata(chunks, len(chunks), refs, SINGLE_CHUNK_MEDIA_MAX_REFS)), dtype=torch.int32
    )
    return ttnn.from_torch(
        words.reshape(1, 1, 1, -1),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _schedule4_full(mesh_device):
    """`_schedule4` behind one forward of four full chunks, one per user (every user's chunks move one chunk on):
    the forward in which every MoE row is real. Forwards with 4, 3, 1, 2, 4, 1, 3, 2 and 1 real chunks."""
    C = stage_layout(mesh_device).chunk
    lengths, forwards = _schedule4(mesh_device)
    later = [
        [c if c.is_empty else PrefillChunk(c.slot_id, c.actual_start + C, c.actual_end + C) for c in chunks]
        for chunks in forwards
    ]
    # Replay the two-chunk trace with a ragged first chunk followed by a full one.
    # This is user 0's final chunk. Dropping its padding must not shift user 3's rows.
    lengths[0] -= C - 705
    later[-2][0] = PrefillChunk(0, 6 * C, 6 * C + 705)
    return [n + C for n in lengths], [[PrefillChunk(u, 0, C) for u in range(len(lengths))]] + later


def _streams(num_users, length):
    return [torch.tensor(token_ids(length, seed=100 + u)) for u in range(num_users)]


def _chunk_tokens(chunks, streams, user_of, chunk_len):
    """Each chunk's natural-order tokens, a partial or empty chunk padded with token 0 to ``chunk_len``."""
    out = []
    for c in chunks:
        real = [] if c.is_empty else streams[user_of(c.slot_id)][c.actual_start : c.actual_end].tolist()
        out.append(real + [0] * (chunk_len - len(real)))
    return out


def _upload(mesh_device, chunks, streams, user_of):
    """A forward's tokens in the packed per-chip layout (every start here is chunk-aligned, so no rotation): chip c's
    rows are slice c of every chunk, in chunk order. SP-sharded on the layout's SP axis."""
    layout = stage_layout(mesh_device)
    sp = mesh_device.shape[layout.sp_axis]
    per_chip = [[] for _ in range(sp)]
    for tokens in _chunk_tokens(chunks, streams, user_of, layout.chunk):
        s = layout.chunk // sp
        for c in range(sp):
            per_chip[c] += tokens[c * s : (c + 1) * s]
    return ttnn.from_torch(
        torch.tensor(per_chip, dtype=torch.int64).reshape(sp, 1, -1),
        device=mesh_device,
        dtype=ttnn.uint32,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(
            mesh_device, mesh_shape=tuple(mesh_device.shape), dims=mesh_shard_dims(0, layout.sp_axis)
        ),
    )


def _host(mesh_device, out):
    """A `[1, 1, n * chunk / sp, emb / tp]` output as host `[n * chunk, emb]`, chip-major rows."""
    layout = stage_layout(mesh_device)
    dims = [None, None]
    dims[layout.sp_axis], dims[layout.tp_axis] = 2, 3
    host = ttnn.to_torch(
        out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims)
    ).to(torch.float32)
    return host[0, 0]


def _chunk_rows(hidden, k, n, chunk, sp, chunk_len):
    """Chunk k's real rows out of a forward's chip-major output (chunk-aligned start: chip c holds positions
    [c * s, (c + 1) * s) of the chunk, s = chunk_len / sp)."""
    s = chunk_len // sp
    rows = []
    for c in range(sp):
        for r in range(s):
            if chunk.actual_start + c * s + r < chunk.actual_end:
                rows.append(hidden[(c * n + k) * s + r])
    return torch.stack(rows)


def _handoff_real_rows(mesh_device, handoff, chunks):
    """The real rows of a packed handoff (`[1, planes, n * chunk / sp, emb / tp]`: the live stream and the sealed
    AttnRes snapshots) on the host, every plane, chunk by chunk."""
    layout = stage_layout(mesh_device)
    dims = [None, None]
    dims[layout.sp_axis], dims[layout.tp_axis] = 2, 3
    host = ttnn.to_torch(
        handoff, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims)
    )[0]
    sp, n = mesh_device.shape[layout.sp_axis], len(chunks)
    return torch.cat(
        [
            _chunk_rows(plane, k, n, c, sp, layout.chunk)
            for plane in host
            for k, c in enumerate(chunks)
            if not c.is_empty
        ]
    ).to(torch.float32)


def _forward(model, caches, mesh_device, chunks, streams, user_of=lambda s: s):
    """One forward of ``chunks`` on a stack; host output. One chunk on a one-chunk model takes the regular path."""
    tokens = _upload(mesh_device, chunks, streams, user_of)
    chunk_len = stage_layout(mesh_device).chunk
    if len(chunks) == 1 and model.forward_chunks == 1:
        c = chunks[0]
        out = model.forward(
            tokens,
            caches.kvpe,
            index_kv_cache=caches.index,
            actual_isl=chunk_len,
            actual_start=c.actual_start,
            actual_end=c.actual_end,
            cache_user_id=c.slot_id,
        )
    else:
        out = model.forward(tokens, caches.kvpe, index_kv_cache=caches.index, actual_isl=chunk_len, chunks=chunks)
    ttnn.synchronize_device(mesh_device)
    ttnn.deallocate(tokens)
    if out is None:
        return None
    host = _host(mesh_device, out)
    ttnn.deallocate(out)
    return host


def _pcc(a, b):
    return float(comp_pcc(a, b)[1])


def _state(mesh_device, schedule, first_layer_idx, num_layers, caches, slots):
    """{(global layer, kind): [per-slot host tensor]}: each KDA layer's two carries, each DSA layer's KV and index
    keys. Cache layer slots are user-major (slot * num_mla_layers + rank-local MLA index)."""
    state = {}
    for layer in schedule.rank_kda_layer_ids():
        per = []
        for s in slots:
            carry = read_slab_layer(mesh_device, caches.kda_states, s, layer)
            try:
                per.append(tuple(_flat(t) for t in (carry.recurrent, carry.convolution)))
            finally:
                deallocate_state(carry)
        state[(layer, "kda_recurrent")] = [p[0] for p in per]
        state[(layer, "kda_convolution")] = [p[1] for p in per]
    n_mla = schedule.num_mla_layers
    mla = [l for l in schedule.mla_layer_ids if first_layer_idx <= l < first_layer_idx + num_layers]
    assert len(mla) == n_mla, (mla, n_mla)
    for kind, cache in (("kvpe", caches.kvpe), ("index", caches.index)):
        rows, _ = gather_cache_natural(cache, mesh_device, tp_shard_kv=True, sp_axis=stage_layout(mesh_device).sp_axis)
        for local, layer in enumerate(mla):
            state[(layer, kind)] = [rows[s * n_mla + local] for s in slots]
    return state


def _flat(tensor):
    return torch.cat([ttnn.to_torch(t).flatten().to(torch.float32) for t in ttnn.get_device_tensors(tensor)])


def _compare(label, state, pairs, *, exact, threshold=PACKED_STATE_PCC):
    """Every (reference slot index, slot index under test) pair of every state entry. Returns the failures."""
    failures = []
    for (layer, kind), per_slot in sorted(state.items()):
        for ref, got in pairs:
            want, have = per_slot[ref], per_slot[got]
            diff = (want - have).abs().max().item()
            pcc = _pcc(want, have)
            logger.info(f"[{label}] {kind} layer {layer} slot {got} vs {ref}: max|diff| {diff:.3e} PCC {pcc:.6f}")
            if (exact and diff != 0) or (not exact and pcc < threshold):
                failures.append(f"{kind} layer {layer} slot {got} vs {ref}: max|diff| {diff:.3e} PCC {pcc:.6f}")
    return failures


def _plain(hidden, block_residual=None):
    return PlainResidualStream(hidden)


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    "mesh_device, device_params",
    placements(l1_small_size=PACKED_TEST_L1_SMALL_SIZE),
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("residual", ["plain", "attnres"])
def test_k31_packed_forward_matches_one_chunk_forwards(mesh_device, device_params, residual):
    """Packed forwards (slots 0..3) against each chunk alone in its own packed forward (slots 4..7), then against a
    model built for one chunk per forward. Plain residual: bit-exact. AttnRes: PCC bars."""
    exact = residual == "plain"
    factory = _plain if exact else None
    lengths, forwards = _schedule(mesh_device)
    num_users = len(lengths)
    num_slots = 2 * num_users
    layout = stage_layout(mesh_device)
    sp, chunk_len = mesh_device.shape[layout.sp_axis], layout.chunk
    for chunks in forwards:
        validate_chunks(
            chunks, chunk_size=chunk_len, forward_chunks=FORWARD_CHUNKS, num_users=num_slots, max_seq_len=CACHE_LEN
        )
    mesh_device.enable_program_cache()
    state_dict = synthetic_state_dict(0, NUM_LAYERS)
    streams = _streams(num_users, max(lengths))
    user_of = lambda s: s % num_users
    empty = PrefillChunk(0, 0, 0)

    model, caches = build_stack(
        mesh_device,
        state_dict,
        0,
        NUM_LAYERS,
        num_users=num_slots,
        forward_chunks=FORWARD_CHUNKS,
        residual_factory=factory,
    )
    failures, alone = [], {}
    try:
        assert caches.index is not None, "K3.1 allocates a DSA index cache"
        packed = {}
        for f, chunks in enumerate(forwards):
            logger.info(f"[packed] forward {f}: {chunks}")
            hidden = _forward(model, caches, mesh_device, chunks, streams, user_of)
            for k, c in enumerate(chunks):
                if not c.is_empty:
                    packed[(c.slot_id, c.actual_start)] = _chunk_rows(hidden, k, FORWARD_CHUNKS, c, sp, chunk_len)

        for chunks in forwards:
            for c in chunks:
                if c.is_empty:
                    continue
                ref_chunk = PrefillChunk(c.slot_id + num_users, c.actual_start, c.actual_end)
                hidden = _forward(
                    model, caches, mesh_device, [ref_chunk] + [empty] * (FORWARD_CHUNKS - 1), streams, user_of
                )
                ref = _chunk_rows(hidden, 0, FORWARD_CHUNKS, ref_chunk, sp, chunk_len)
                alone[(c.slot_id, c.actual_start)] = ref
                got = packed[(c.slot_id, c.actual_start)]
                diff, pcc = (ref - got).abs().max().item(), _pcc(ref, got)
                logger.info(f"[packed] {residual} {c} output PCC {pcc:.6f} max|diff| {diff:.3e}")
                if exact and diff != 0:
                    failures.append(f"{c} output not bit-exact (max|diff| {diff:.3e})")
                elif pcc < PACKED_OUTPUT_PCC:
                    failures.append(f"{c} output PCC {pcc:.6f} < {PACKED_OUTPUT_PCC}")

        state = _state(mesh_device, model.schedule, 0, NUM_LAYERS, caches, range(num_slots))
        failures += _compare(f"packed-{residual}", state, [(u + num_users, u) for u in range(num_users)], exact=exact)
        # Two users' index keys must differ: catches a comparison that reads one slot twice.
        index_layer = max(l for l, kind in state if kind == "index")
        cross = _pcc(state[(index_layer, "index")][0], state[(index_layer, "index")][3])
        assert cross < DISTINCT_USERS_MAX_PCC, f"users A and D hold the same index keys (PCC {cross:.6f})"
    finally:
        release(model, caches)
    del model, caches
    gc.collect()

    single, single_caches = build_stack(
        mesh_device, state_dict, 0, NUM_LAYERS, num_users=num_users, forward_chunks=1, residual_factory=factory
    )
    try:
        for chunks in forwards:
            for c in chunks:
                if c.is_empty:
                    continue
                hidden = _forward(single, single_caches, mesh_device, [c], streams, user_of)
                ref = _chunk_rows(hidden, 0, 1, c, sp, chunk_len)
                pcc = _pcc(ref, alone[(c.slot_id, c.actual_start)])
                logger.info(f"[single] {residual} {c} output PCC {pcc:.6f}")
                if pcc < SINGLE_MODEL_OUTPUT_PCC:
                    failures.append(f"{c} output PCC {pcc:.6f} vs forward_chunks=1 < {SINGLE_MODEL_OUTPUT_PCC}")
    finally:
        release(single, single_caches)
    assert not failures, f"[packed] {len(failures)} mismatch(es):\n" + "\n".join(failures)


def _rt_config(
    mesh_device,
    device_params,
    first,
    n,
    total,
    num_users,
    use_trace,
    forward_chunks=FORWARD_CHUNKS,
    model_cfg=DENSE_FFN_CONFIG,
    media_max_refs=0,
):
    layout = stage_layout(mesh_device)
    return TtPrefillRuntimeConfig(
        num_layers=n,
        max_seq_len=CACHE_LEN,
        mesh_shape=tuple(mesh_device.shape),
        sp_axis=layout.sp_axis,
        tp_axis=layout.tp_axis,
        chunk_size=layout.chunk,
        forward_tokens_budget=forward_chunks * layout.chunk,
        num_users=num_users,
        num_links=1,
        topology=per_axis_topology(device_params["fabric_config"]),
        capacity_factor=2,
        gate_fallback_mode=GateComputeMode.DEVICE_FP32,
        model_cfg=model_cfg,
        routing_use_l1_small_for_semaphores=True,
        weight_cache_path=None,
        kv_only_last_layer=False,
        use_trace=use_trace,
        tp_shard_kv=True,
        sparse_kv_cache_format=MlaKvCacheFormat.SCALED_FP8,
        first_layer_idx=first,
        is_first_rank=first == 0,
        is_last_rank=first + n == total,
        media_max_refs=media_max_refs,
    )


def _runtime(
    mesh_device,
    device_params,
    state_dict,
    first,
    n,
    total,
    num_users,
    use_trace,
    runtime_cls=TtKimiK3Runtime,
    forward_chunks=FORWARD_CHUNKS,
    model_cfg=DENSE_FFN_CONFIG,
    media_embedding_reader=None,
    media_max_refs=0,
):
    """A K3.1 runtime over layers [first, first + n) of a ``total``-layer synthetic model, and its caches from the
    serving allocator (the index and KV caches with the traced scratch slot, the KDA slabs at num_users).
    ``model_cfg``: the dense-FFN stand-in, or KimiK31Config for the model's MoE on the state dict's synthetic MoE
    weights (synthetic_state_dict's moe_chips). ``media_embedding_reader``: the first rank's image rows, if any."""
    rt = runtime_cls(
        mesh_device,
        hf_config(),
        window(state_dict, first, n),
        _rt_config(
            mesh_device, device_params, first, n, total, num_users, use_trace, forward_chunks, model_cfg, media_max_refs
        ),
        **({"media_embedding_reader": media_embedding_reader} if media_embedding_reader is not None else {}),
    )
    if model_cfg is not DENSE_FFN_CONFIG:
        use_synthetic_moe(rt.model, window(state_dict, first, n)["layers"])
    params = run_params(
        mesh_device,
        first,
        n,
        is_first_rank=first == 0,
        is_last_rank=first + n == total,
        num_users=num_users,
        forward_chunks=forward_chunks,
        use_trace=use_trace,
    )
    caches = KimiK31Adapter().allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config(), params=params)
    assert params.num_users + (1 if use_trace and forward_chunks > 1 else 0) == rt.config.cache_num_users
    return rt, caches


def _release_runtimes(pairs):
    """Every runtime's traces before any sub-device manager (the models share one mesh here), then the slabs."""
    for rt, _ in pairs:
        rt.release_captures()
    for rt, caches in pairs:
        rt.release_trace()  # also the model's sub-device managers
        if caches.kda_states is not None:
            caches.kda_states.deallocate()


def _count_replays(rt):
    """Wrap every capture's replay with a counter: {real-chunk count (F for the full capture): replays}."""
    counts = {}

    def counting(controller, real):
        replay = controller.replay

        def wrapped(*args, **kwargs):
            counts[real] = counts.get(real, 0) + 1
            return replay(*args, **kwargs)

        controller.replay = wrapped

    counting(rt._controller, rt.config.forward_chunks)
    for real, controller in rt._controllers_by_real_count.items():
        counting(controller, real)
    return counts


def _expected_replays(forwards):
    want = {}
    for chunks in forwards:
        real = sum(not c.is_empty for c in chunks)
        want[real] = want.get(real, 0) + 1
    return want


def _assert_skip_captures(rt):
    """K3.1 declares packed_trace_skips_empty_positions: one capture per real-chunk count 1..F-1 beside the full one,
    none of which compiled a program (compile() warmed each)."""
    full = rt.config.forward_chunks
    assert type(rt.model).packed_trace_skips_empty_positions
    assert sorted(rt._controllers_by_real_count) == list(range(1, full)), rt._controllers_by_real_count
    assert sorted(rt.capture_new_programs) == list(range(1, full + 1)), f"captures: {rt.capture_new_programs}"
    assert all(n == 0 for n in rt.capture_new_programs.values()), f"captures compiled: {rt.capture_new_programs}"


def _count_moe_picks(monkeypatch):
    """Wrap the MoE block FFN to read, after every eager packed MoE call, how many (row, expert) picks its planner
    counted: each chip's own experts' slice of the head's per-expert counts, summed over the mesh. A list of (chunks, picks)
    per MoE call. For a block that runs its forward in one call (`_assert_moe_runs_in_one_call`): with splits the
    head's counts hold the last split only."""
    calls = []
    call = TtMoEBlockFfn.__call__

    def counting(self, x, *args, chunks=None, forward_chunks=None, **kwargs):
        assert chunks is not None, "this hook reads eager packed forwards only"
        assert forward_chunks == len(chunks)
        y = call(self, x, *args, chunks=chunks, forward_chunks=forward_chunks, **kwargs)
        chips = self.mesh.get_num_devices()
        sp = tuple(self.mesh.shape)[self.options.sp_axis]
        chunk = stage_layout(self.mesh).chunk
        assert x.shape[-2] * sp == chunk * kwargs["residual_chunks"]
        block = self._block(chunk * forward_chunks, forward_chunks)
        assert block.splits == 1, f"layer {self.layer_idx}: the MoE block ran as {block.splits} splits"
        active = kwargs["active_chunks"]
        head = block.last_head
        assert head.active_blocks * forward_chunks == active * head.row_blocks
        if forward_chunks == 4:
            # Two and four live chunks use pairs. Odd prefixes need single-chunk blocks.
            group = 2 if active % 2 == 0 else 1
            assert (head.row_blocks, head.active_blocks) == (forward_chunks // group, active // group)
        epc = self.dims.num_experts // chips
        # Device i holds the block's chip order[i] (the identity with SP on axis 0), experts
        # [order[i] * epc, (order[i] + 1) * epc).
        order = to_mesh_order(list(range(chips)), self.mesh.shape, self.options.sp_axis)
        total = 0
        for i, d in enumerate(ttnn.get_device_tensors(block.last_head.counts)):
            total += int(ttnn.to_torch(d).reshape(-1)[order[i] * epc : (order[i] + 1) * epc].to(torch.int64).sum())
        calls.append((active, total))
        return y

    monkeypatch.setattr(TtMoEBlockFfn, "__call__", counting)
    return calls


def _assert_partial_moe_matches_full(model, caches, mesh_device, streams, monkeypatch):
    """Check the MoE loop bound and the AttnRes width independently after a longer replay."""
    assert model._compact_attn_res
    layout = stage_layout(mesh_device)
    sp = mesh_device.shape[layout.sp_axis]
    capacity = model.forward_chunks
    call = MoEBlock.__call__

    def run_all_blocks(self, x, weights, **kwargs):
        # Keep the shorter launch's grouping so only the loop limit changes.
        kwargs["live_chunks"] = capacity
        kwargs["allow_grouping"] = capacity == 4 and active == 2
        return call(self, x, weights, **kwargs)

    for active in reversed(range(1, capacity)):
        chunks = [PrefillChunk(0, 0, 705)]
        chunks.extend(PrefillChunk(i, 0, layout.chunk) for i in range(1, active))
        chunks += [PrefillChunk(0, 0, 0)] * (capacity - active)
        # All runs start at zero, resetting the slots' carries.
        small = _forward(model, caches, mesh_device, chunks, streams)
        with monkeypatch.context() as patch:
            patch.setattr(MoEBlock, "__call__", run_all_blocks)
            full = _forward(model, caches, mesh_device, chunks, streams)
        with monkeypatch.context() as patch:
            patch.setattr(model, "_compact_attn_res", False)
            wide = _forward(model, caches, mesh_device, chunks, streams)
        for k, chunk in enumerate(chunks[:active]):
            a, b = (_chunk_rows(out, k, capacity, chunk, sp, layout.chunk) for out in (small, full))
            assert torch.isfinite(a).all() and torch.equal(a, b), f"{active} active chunks, chunk {k} vs full loop"
            # AttnRes rounds differently across batch shapes, as in the one-chunk comparison above.
            ref = _chunk_rows(wide, k, capacity, chunk, sp, layout.chunk)
            assert torch.isfinite(ref).all()
            pcc = _pcc(a, ref)
            logger.info(f"[AttnRes] {active} active chunks, chunk {k} vs full width PCC {pcc:.8f}")
            assert pcc >= PACKED_OUTPUT_PCC, f"{active} active chunks, chunk {k} vs full width PCC {pcc}"


def _assert_moe_runs_in_one_call(model, mesh_device, forward_chunks):
    """Every MoE layer's block (built at the stack's first forward) runs a whole forward in one call. A forward that
    does not fit the block's L1 runs as splits instead, which works but reads every routed expert's weights once per
    split: at the production forward that is a regression to fail on, not a warning in the log."""
    layout = stage_layout(mesh_device)
    tokens = forward_chunks * layout.chunk
    for layer in model.layers:
        if getattr(layer, "moe_block", False):
            assert len(layer.ffn._by_block) == len(layer.ffn._heads) == len(layer.ffn._routed_w) == 1
            block = layer.ffn._block(tokens, forward_chunks)
            assert block.row_blocks == forward_chunks
            assert block.splits == 1, (
                f"layer {layer.layer_idx}: the MoE block does not fit a forward of {forward_chunks} chunks "
                f"({tokens // mesh_device.shape[layout.sp_axis]} rows per SP chip) in one call; it runs as "
                f"{block.splits} splits of {tokens // block.splits} tokens (see the MoEBlock PERFORMANCE WARNING)"
            )


def _schedule4_images(mesh_device):
    """Images for `_schedule4`, as (user, start, tokens, seed) in the user's own positions: one inside user 1's first
    chunk; one crossing user 0's first chunk boundary, which forwards 0 and 1 hold (forward 1 resumes it mid-image);
    one in user 2's partial second chunk; one filling user 3's first chunk and one crossing its second chunk boundary
    (forwards 2 and 3); and one in user 0's fifth chunk after a text-only forward of user 0 (forward 4)."""
    C = stage_layout(mesh_device).chunk
    return [
        (0, C - 96, 288, 0),
        (1, 64, 200, 1),
        (2, C + 96, 512, 2),
        (3, 0, C, 3),
        (3, 2 * C - 64, 160, 4),
        (0, 4 * C + 32, 48, 5),
    ]


def _media_refs(chunks, images, user_of):
    """MediaRefs of a forward: one per chunk an image overlaps, in chunk then position order (validate_media_refs)."""
    refs = []
    for k, c in enumerate(chunks):
        if c.is_empty:
            continue
        for user, lo, n, seed in sorted(images, key=lambda im: im[1]):
            if user == user_of(c.slot_id) and lo < c.actual_end and lo + n > c.actual_start:
                refs.append(MediaRef(k, lo, lo + n, stub_media_key(n, seed)))
    return tuple(refs)


def _traced_matches_eager(
    mesh_device, device_params, schedule, num_layers, model_cfg, monkeypatch=None, images=None, media_kind="image"
):
    """Traced packed forwards into slots 0..3, then the eager packed forward of the same chunks on the same model
    into slots 4..7: every forward replays its own capture, no replay compiles a program, and the KV, index cache
    and KDA carries are equal bit for bit.

    ``schedule``: `_schedule`, `_schedule4`, `_schedule4_full`, or `_schedule1` (one chunk per forward: prefill_chunk
    and the single capture, each traced forward given its received metadata with the ref slots after the chunk record,
    the eager ones model.forward with the chunk's host bounds). ``model_cfg`` KimiK31Config (with
    ``monkeypatch``): the model's MoE on synthetic weights. Its block must then run every forward in one call (no
    splits), and each eager forward's MoE calls must count exactly its real rows' picks (real rows x
    NUM_EXPERTS_PER_TOKEN): a routed pad or empty-position row, or a dropped real row, changes the total.

    ``images`` (`_schedule4_images`, `_schedule1_media`): splice stub image rows on the first rank, traced (staged
    before each replay) and eager alike (KimiMediaSplice), then also run the eager forwards text-only into slots
    8..11: each user with an image must hold KV that differs from its text-only run. ``media_kind`` is the kind the
    stub values' headers name."""
    real_moe = model_cfg is not DENSE_FFN_CONFIG
    media = images is not None
    lengths, forwards = schedule(mesh_device)
    forward_chunks = len(forwards[0])
    packed = forward_chunks > 1
    chunk_len = stage_layout(mesh_device).chunk
    num_users = len(lengths)
    num_slots = (3 if media else 2) * num_users
    reader = StubEmbeddingReader(media_format, hf_config().hidden_size, kind=media_kind) if media else None

    def refs_of(chunks, user_of):
        return {"media_refs": _media_refs(chunks, images, user_of)} if media else {}

    mesh_device.enable_program_cache()
    state_dict = synthetic_state_dict(0, num_layers, moe_chips=mesh_device.get_num_devices() if real_moe else None)
    streams = _streams(num_users, max(lengths))
    rt, caches = _runtime(
        mesh_device,
        device_params,
        state_dict,
        0,
        num_layers,
        num_layers,
        num_slots,
        True,
        forward_chunks=forward_chunks,
        model_cfg=model_cfg,
        media_embedding_reader=reader,
        media_max_refs=SINGLE_CHUNK_MEDIA_MAX_REFS if media and not packed else 0,
    )
    try:
        model = rt.model
        moe_layers = sum(bool(getattr(layer, "moe_block", False)) for layer in model.layers)
        assert moe_layers == (num_layers - KimiK31Config.NUM_DENSE_LAYERS if real_moe else 0), moe_layers
        rt.compile(caches)
        if real_moe:
            _assert_moe_runs_in_one_call(model, mesh_device, forward_chunks)
        if media:
            assert model.traced_media is not None, "compile() allocated no traced media buffers"
        rt.capture_trace(caches)
        if packed:
            _assert_skip_captures(rt)
            replays = _count_replays(rt)
        programs = mesh_device.num_program_cache_entries()

        def forward_input(chunks, user_of):
            tokens = _chunk_tokens(chunks, streams, user_of, chunk_len)
            if not packed:
                return rt.make_chunk_input(tokens[0])
            return rt.make_forward_input(tokens, [c.actual_start for c in chunks])

        def eager_forward(chunks, user_of, **refs):
            bounds = (
                dict(chunks=chunks)
                if packed
                else dict(
                    actual_start=chunks[0].actual_start,
                    actual_end=chunks[0].actual_end,
                    cache_user_id=chunks[0].slot_id,
                )
            )
            inp = forward_input(chunks, user_of)
            out = model.forward(inp, caches.kvpe, index_kv_cache=caches.index, actual_isl=chunk_len, **bounds, **refs)
            ttnn.deallocate(inp)
            if out is not None:
                ttnn.deallocate(out)

        for f, chunks in enumerate(forwards):
            logger.info(f"[traced] forward {f}: {chunks}")
            refs = refs_of(chunks, lambda s: s)
            if packed:
                rt.prefill_forward(forward_input(chunks, lambda s: s), caches, chunks, **refs)
            else:
                (c,) = chunks
                rt.prefill_chunk(
                    forward_input(chunks, lambda s: s),
                    caches,
                    slot_id=c.slot_id,
                    actual_start=c.actual_start,
                    actual_end=c.actual_end,
                    metadata_msg=_received_metadata(mesh_device, chunks, refs.get("media_refs", ())),
                    **refs,
                )
        ttnn.synchronize_device(mesh_device)
        if packed:
            assert replays == _expected_replays(forwards), f"replays by real-chunk count {replays}"
        assert mesh_device.num_program_cache_entries() == programs, "a traced forward compiled a program"

        picks = _count_moe_picks(monkeypatch) if real_moe else []
        failures = []
        for f, chunks in enumerate(forwards):
            ref = [
                c if c.is_empty else PrefillChunk(c.slot_id + num_users, c.actual_start, c.actual_end) for c in chunks
            ]
            del picks[:]
            eager_forward(ref, lambda s: s - num_users, **refs_of(ref, lambda s: s - num_users))
            if real_moe:
                active = sum(not c.is_empty for c in chunks)
                want = (
                    active,
                    sum(c.actual_end - c.actual_start for c in chunks) * KimiK31Config.NUM_EXPERTS_PER_TOKEN,
                )
                logger.info(f"[moe picks] eager forward {f}: (chunks, picks) per MoE call {picks}, want {want}")
                assert len(picks) == moe_layers, f"eager forward {f}: {len(picks)} MoE calls, {moe_layers} MoE layers"
                if picks != [want] * moe_layers:
                    failures.append(f"eager forward {f}: MoE picks per call {picks}, want {want}")
        if real_moe:
            monkeypatch.undo()
        if media:  # the text-only control: the same tokens, eager, no images, slots 2U..3U-1
            for chunks in forwards:
                text = [
                    c if c.is_empty else PrefillChunk(c.slot_id + 2 * num_users, c.actual_start, c.actual_end)
                    for c in chunks
                ]
                eager_forward(text, lambda s: s - 2 * num_users)
        ttnn.synchronize_device(mesh_device)

        state = _state(mesh_device, model.schedule, 0, num_layers, caches, range(num_slots))
        failures += _compare("traced", state, [(u + num_users, u) for u in range(num_users)], exact=True)
        if media:
            kv_layer = min(l for l, kind in state if kind == "kvpe")
            for u in sorted({im[0] for im in images}):
                with_images, text_only = state[(kv_layer, "kvpe")][u], state[(kv_layer, "kvpe")][u + 2 * num_users]
                if torch.equal(with_images, text_only):
                    failures.append(f"user {u}: traced media KV equals its text-only KV (layer {kv_layer})")
        if real_moe:
            # Two users' KV must differ: catches a comparison that reads one slot twice.
            kv_layer = max(l for l, kind in state if kind == "kvpe")
            cross = _pcc(state[(kv_layer, "kvpe")][0], state[(kv_layer, "kvpe")][3])
            assert cross < DISTINCT_USERS_MAX_PCC, f"users A and D hold the same KV (PCC {cross:.6f})"
        assert not failures, f"[traced] {len(failures)} mismatch(es):\n" + "\n".join(failures)
        if real_moe:
            _assert_partial_moe_matches_full(model, caches, mesh_device, streams, monkeypatch)
    finally:
        _release_runtimes([(rt, caches)])
        if real_moe:
            release_blocks(mesh_device)


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    "mesh_device, device_params",
    placements(trace_region_size=TRACE_REGION_SIZE),
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("forward_chunks", [2, 4], ids=["2-chunks", "4-chunks"])
def test_k31_packed_traced_matches_eager(mesh_device, device_params, forward_chunks):
    """Traced packed forwards (slots 0..3) must leave the KV, index cache and KDA carries the eager packed forward of
    the same chunks on the same model leaves (slots 4..7), bit for bit. Four chunks per forward is the production
    shape: every partial capture (1, 2 and 3 real chunks) replays."""
    schedule = _schedule if forward_chunks == 2 else _schedule4
    _traced_matches_eager(mesh_device, device_params, schedule, NUM_LAYERS, DENSE_FFN_CONFIG)


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    "mesh_device, device_params",
    placements(trace_region_size=TRACE_REGION_SIZE),
    indirect=["mesh_device", "device_params"],
)
def test_k31_packed_traced_media_matches_eager(mesh_device, device_params):
    """test_k31_packed_traced_matches_eager at four chunks per forward (kimi_k3_1_media.json's shape) with images
    (`_schedule4_images`) spliced on the first rank: traced media (one capture per real-chunk count, the splice staged
    into persistent buffers before each replay) must leave the KV, index cache and KDA carries eager media leaves, bit
    for bit, with no replay compiling a program; and every user with an image must hold KV that differs from a
    text-only run of the same tokens."""
    _traced_matches_eager(
        mesh_device, device_params, _schedule4, NUM_LAYERS, DENSE_FFN_CONFIG, images=_schedule4_images(mesh_device)
    )


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    "mesh_device, device_params",
    placements(trace_region_size=TRACE_REGION_SIZE),
    indirect=["mesh_device", "device_params"],
)
def test_k31_single_chunk_traced_media_matches_eager(mesh_device, device_params):
    """test_k31_packed_traced_media_matches_eager at one chunk per forward (`_schedule1`, `_schedule1_media`): the
    single capture, through prefill_chunk with the received metadata's ref slots after the chunk record, must leave
    the KV, index cache and KDA carries eager media leaves, bit for bit, with no replay compiling a program; and
    every user with media must hold KV that differs from a text-only run of the same tokens."""
    _traced_matches_eager(
        mesh_device, device_params, _schedule1, NUM_LAYERS, DENSE_FFN_CONFIG, images=_schedule1_media(mesh_device)
    )


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    "mesh_device, device_params",
    placements(trace_region_size=TRACE_REGION_SIZE),
    indirect=["mesh_device", "device_params"],
)
def test_k31_single_chunk_traced_video_matches_eager(mesh_device, device_params):
    """test_k31_single_chunk_traced_media_matches_eager with a video's segments (`_schedule1_video`): every ref slot
    of the received metadata in use in each of user 0's forwards, then text-only forwards that must clear them. The
    stub values carry video headers, which the image-only decode refuses."""
    _traced_matches_eager(
        mesh_device,
        device_params,
        _schedule1,
        NUM_LAYERS,
        DENSE_FFN_CONFIG,
        images=_schedule1_video(mesh_device),
        media_kind="video",
    )


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device, device_params", REAL_MOE_PLACEMENTS, indirect=["mesh_device", "device_params"])
@pytest.mark.parametrize("forward_chunks", [2, 4], ids=["2-chunks", "4-chunks"])
def test_k31_real_moe_packed_traced_matches_eager(mesh_device, device_params, forward_chunks, monkeypatch):
    """test_k31_packed_traced_matches_eager with the model's own LatentMoE (the MoE block, random weights: see
    synthetic_moe_weights) on layers 0-4, on the 4x4 stage: bit for bit as well. The MoE block's combine sums in
    whole steps of its snap (2^-14), so its output does not depend on the order rows arrive in, and its planner reads
    the same chunk bounds traced (the forward's metadata words on device) and eager (the chunks).

    Two chunks per forward are 1,280 MoE rows per SP chip, four are 2,560: the production forward, whose schedule
    (`_schedule4_full`) has a forward with all four chunks full. The MoE block must run each forward in one call: a
    block that needs splits to fit its L1 fails the test, and one that does not fit at all raises from its plan
    (MoEBlock: "... does not fit in one call") at the stack's first forward, inside compile()."""
    schedule = _schedule if forward_chunks == 2 else _schedule4_full
    _traced_matches_eager(mesh_device, device_params, schedule, REAL_MOE_LAYERS, KimiK31Config, monkeypatch)


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("mesh_device, device_params", REAL_MOE_PLACEMENTS, indirect=["mesh_device", "device_params"])
@pytest.mark.parametrize("forward_chunks", [3, 4])
def test_k31_real_moe_packed_eager_warmup(mesh_device, device_params, forward_chunks, monkeypatch):
    """Warm the full pack first, as eager serving does, then use all occupancies without compiling on demand."""
    mesh_device.enable_program_cache()
    chunk = stage_layout(mesh_device).chunk
    sd = synthetic_state_dict(0, 2, moe_chips=mesh_device.get_num_devices())
    rt, caches = _runtime(
        mesh_device,
        device_params,
        sd,
        0,
        2,
        2,
        forward_chunks,
        False,
        forward_chunks=forward_chunks,
        model_cfg=KimiK31Config,
    )
    try:
        rt.compile(caches)
        _assert_moe_runs_in_one_call(rt.model, mesh_device, forward_chunks)
        programs = mesh_device.num_program_cache_entries()
        streams = _streams(forward_chunks, chunk)
        picks = _count_moe_picks(monkeypatch)
        full_chunks = [(chunk,) * n for n in range(1, forward_chunks + 1)]
        for sizes in [(705, chunk), (1344,), *full_chunks, (1,)]:
            chunks = [PrefillChunk(i, 0, size) for i, size in enumerate(sizes)]
            chunks += [PrefillChunk(0, 0, 0)] * (forward_chunks - len(sizes))
            tokens = _chunk_tokens(chunks, streams, lambda s: s, chunk)
            picks.clear()
            rt.prefill_forward(rt.make_forward_input(tokens, [0] * forward_chunks), caches, chunks)
            assert picks == [(len(sizes), sum(sizes) * KimiK31Config.NUM_EXPERTS_PER_TOKEN)]
        ttnn.synchronize_device(mesh_device)
        assert mesh_device.num_program_cache_entries() == programs, "an eager request compiled a program"
        monkeypatch.undo()  # The full-loop control deliberately overrides the live block count.
        _assert_partial_moe_matches_full(rt.model, caches, mesh_device, streams, monkeypatch)
    finally:
        _release_runtimes([(rt, caches)])
        release_blocks(mesh_device)


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    "mesh_device, device_params",
    placements(l1_small_size=PACKED_TEST_L1_SMALL_SIZE, trace_region_size=TRACE_REGION_SIZE),
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize(
    "traced, residual, forward_chunks, force_fallback",
    [(False, "plain", 2, False), (True, "attnres", 2, False), (True, "attnres", 4, False), (True, "attnres", 4, True)],
    ids=["eager-plain", "traced", "traced-4-chunks", "traced-fallback"],
)
def test_k31_packed_pipeline_matches_one_rank(
    mesh_device, device_params, traced, residual, forward_chunks, force_fallback, monkeypatch
):
    """Packed forwards over two pipeline ranks (layers 0-11, 12-15) with D2H acks from rank 0.

    Eager on the plain residual stream: every layer's KV, index keys and KDA carries on both ranks bit-exact against
    one rank holding all 16 layers (run first and released before the ranks are built). Traced (AttnRes), at two
    chunks per forward and at the production four: the ranks' replays into slots 0..3 bit-exact against the same two
    models run eagerly into slots 4..7, and so are the real rows of the handoff rank 0 sends for the first forward
    with one real chunk (its empty tail skips its attention). The ranks pass no indexer indices: each DSA layer runs
    its own indexer, so the runner's PP split needs no supports_packed_forward_indexer_indices.

    The fallback receiver also runs a full-width eager reference with clean padding in slots 8..11. Its
    state must match exactly. Across AttnRes widths use the same PCC check as the one-chunk comparison."""
    lengths, forwards = (_schedule if forward_chunks == 2 else _schedule4)(mesh_device)
    num_users = len(lengths)
    num_slots = num_users * (2 if traced else 1)
    mesh_device.enable_program_cache()
    state_dict = synthetic_state_dict(0, PIPELINE_LAYERS)
    streams = _streams(num_users, max(lengths))
    runtime_cls = _PlainK3Runtime if residual == "plain" else TtKimiK3Runtime
    user_of = lambda s: s % num_users

    adapter = KimiK31Adapter()
    assert not adapter.passes_indexer_indices
    assert (
        packed_forward_refusals(
            forward_chunks, indexer_indices=adapter.passes_indexer_indices, **packed_forward_capabilities(adapter)
        )
        == []
    )

    def tokens(rt, chunks):
        return rt.make_forward_input(
            _chunk_tokens(chunks, streams, user_of, stage_layout(mesh_device).chunk), [c.actual_start for c in chunks]
        )

    ref_state = None
    if not traced:
        ref = _runtime(
            mesh_device,
            device_params,
            state_dict,
            0,
            PIPELINE_LAYERS,
            PIPELINE_LAYERS,
            num_slots,
            False,
            runtime_cls,
            forward_chunks,
        )
        try:
            ref[0].compile(ref[1])
            for chunks in forwards:
                ref[0].prefill_forward(tokens(ref[0], chunks), ref[1], chunks)
            ttnn.synchronize_device(mesh_device)
            ref_state = _state(mesh_device, ref[0].model.schedule, 0, PIPELINE_LAYERS, ref[1], range(num_users))
        finally:
            _release_runtimes([ref])
        del ref
        gc.collect()

    split = [(0, PIPELINE_SPLIT), (PIPELINE_SPLIT, PIPELINE_LAYERS - PIPELINE_SPLIT)]
    ranks = [
        _runtime(
            mesh_device,
            device_params,
            state_dict,
            first,
            n,
            PIPELINE_LAYERS,
            num_slots + num_users if force_fallback and first else num_slots,
            traced,
            runtime_cls,
            forward_chunks,
        )
        for first, n in split
    ]
    # The first forward with one real chunk: its traced handoff is compared with the eager one below.
    handoff_forward = next(f for f, chunks in enumerate(forwards) if sum(not c.is_empty for c in chunks) == 1)
    traced_handoff = None
    d2h = ttnn.D2HStreamService(
        mesh_device,
        global_spec=None,
        fifo_size_bytes=16 * 1024,
        worker_cores=ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0)),
        metadata_size_bytes=12,
        metadata_ring=True,
    )
    try:
        if force_fallback:
            # A receiver short of trace space runs its full trace even on a partial handoff.
            monkeypatch.setattr(ranks[1][0], "_real_counts_with_empty_tail", lambda: [])
        for rt, caches in ranks:
            assert not rt.forwards_indexer_indices, "a K3.1 rank passes no indexer indices"
            rt.compile(caches)
        acks_per_chunk = ranks[0][0]._packed_ack_count()
        if traced:
            ranks[0][0].set_d2h_ack_service(d2h)
            for rt, caches in ranks:
                rt.capture_trace(caches)
                if force_fallback and rt is ranks[1][0]:
                    assert not rt._controllers_by_real_count
                else:
                    _assert_skip_captures(rt)
            replays = [_count_replays(rt) for rt, _ in ranks]
            warm = _read_d2h_records(d2h, ranks[0][0].warmup_ack_count())
            logger.info(f"[pipeline] drained {len(warm)} warm-up D2H records")
            assert set(warm) == {(INVALID_SLOT, 0, 0)}, f"warm-up D2H records name a chunk: {set(warm)}"

        (rt0, caches0), (rt1, caches1) = ranks
        compiled = [0, 0]  # programs compiled inside each rank's prefill_forward (traced: none may)
        for f, chunks in enumerate(forwards):
            logger.info(f"[pipeline {'traced' if traced else 'eager'}] forward {f}: {chunks}")
            inp = tokens(rt0, chunks)
            programs = mesh_device.num_program_cache_entries()
            out = rt0.prefill_forward(inp, caches0, chunks, d2h_service=d2h)
            compiled[0] += mesh_device.num_program_cache_entries() - programs
            if traced and f == handoff_forward:
                traced_handoff = _handoff_real_rows(mesh_device, out, chunks)
                # D2D transfers only the live prefix of each plane. Replace the
                # rest with unrelated values to mimic an earlier, longer input.
                rows = out.shape[2] // forward_chunks
                prefix = ttnn.slice(out, [0, 0, 0, 0], [1, out.shape[1], rows, out.shape[3]])
                act = ttnn.pad(prefix, [(0, 0), (0, 0), (0, out.shape[2] - rows), (0, 0)], 7.0)
                ttnn.deallocate(prefix)
            else:
                act = ttnn.clone(out)
            if not traced:
                ttnn.deallocate(out)
            programs = mesh_device.num_program_cache_entries()
            assert rt1.prefill_forward(act, caches1, chunks) is None
            compiled[1] += mesh_device.num_program_cache_entries() - programs
            # Layer by layer in pack order. Empty positions send none: they skip attention, traced too.
            want = [
                (c.slot_id, c.actual_start, c.actual_end)
                for _ in range(acks_per_chunk)
                for c in chunks
                if not c.is_empty
            ]
            got = _read_d2h_records(d2h, len(want))
            assert got == want, f"forward {f}: D2H records {got} != {want}"

        if traced:
            expected = _expected_replays(forwards)
            receiver = {forward_chunks: len(forwards)} if force_fallback else expected
            assert replays == [expected, receiver], f"replays by real-chunk count per rank {replays}"
            assert compiled == [0, 0], f"traced forwards compiled programs, per rank: {compiled}"
            for f, chunks in enumerate(forwards):
                shifted = [
                    c if c.is_empty else PrefillChunk(c.slot_id + num_users, c.actual_start, c.actual_end)
                    for c in chunks
                ]
                inp = tokens(rt0, shifted)
                h = rt0.model.forward_packed(inp, caches0.kvpe, shifted, index_kv_cache=caches0.index)
                ttnn.deallocate(inp)
                if f == handoff_forward:
                    diff = (traced_handoff - _handoff_real_rows(mesh_device, h, shifted)).abs().max().item()
                    logger.info(f"[pipeline-traced] forward {f} ({chunks[0]}, empty tail): handoff diff {diff:.3e}")
                    assert diff == 0, f"forward {f}: the traced handoff's real rows differ from eager's by {diff:.3e}"
                if force_fallback:
                    wide = [
                        c if c.is_empty else PrefillChunk(c.slot_id + num_slots, c.actual_start, c.actual_end)
                        for c in chunks
                    ]
                    with monkeypatch.context() as patch:
                        patch.setattr(rt1.model, "_compact_attn_res", False)
                        wide_out = rt1.model.forward_packed(h, caches1.kvpe, wide, index_kv_cache=caches1.index)
                        if wide_out is not None:
                            ttnn.deallocate(wide_out)
                out = rt1.model.forward_packed(h, caches1.kvpe, shifted, index_kv_cache=caches1.index)
                ttnn.deallocate(h)
                if out is not None:
                    ttnn.deallocate(out)
        ttnn.synchronize_device(mesh_device)

        failures = []
        for (rt, caches), (first, n) in zip(ranks, split):
            fallback = force_fallback and rt is rt1
            slots = num_slots + num_users if fallback else num_slots
            state = _state(mesh_device, rt.model.schedule, first, n, caches, range(slots))
            if traced:
                if fallback:
                    failures += _compare(
                        "fallback vs clean full width",
                        state,
                        [(u + num_slots, u) for u in range(num_users)],
                        exact=True,
                    )
                failures += _compare(
                    f"pipeline-traced rank@{first}",
                    state,
                    [(u + num_users, u) for u in range(num_users)],
                    exact=not fallback,
                )
                continue
            for key, per_slot in sorted(state.items()):
                for u in range(num_users):
                    want, got = ref_state[key][u], per_slot[u]
                    diff = (want - got).abs().max().item()
                    logger.info(f"[pipeline] {key} slot {u}: max|diff| {diff:.3e}")
                    if diff != 0:
                        failures.append(f"{key} slot {u}: max|diff| {diff:.3e} PCC {_pcc(want, got):.6f}")
        assert not failures, f"[pipeline] {len(failures)} mismatch(es):\n" + "\n".join(failures)
    finally:
        _release_runtimes(ranks)
        d2h = None
