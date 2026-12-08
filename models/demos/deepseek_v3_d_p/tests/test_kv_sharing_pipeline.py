# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""KV sharing across pipeline stages (tt/mla/kv_sharing.py), on a reduced synthetic stack.

Six dense GLM-5.3 layers on the scaled-FP8 cache Mistral Large 4 serves from, each layer with its own indexer, and a
KV-sharing schedule laid on top: layers 2, 4 and 5 attend to layer 1's KV. The stack runs undivided and split into
three stages [0, 3) [3, 4) [4, 6) on one 4x4 mesh, the split handing the activation and the packed KV record stage to
stage as the runner's D2D sockets would (the same per-chip tensors):

- stage 0 holds the source (layer 1) and a consumer on the same stage (layer 2), and sends the record;
- stage 1 holds no consumer and passes the record on;
- stage 2 holds two consumers and only takes the record.

Over several forwards (two users, full and partial chunks, an empty chunk position in a packed forward), what must
hold, bit for bit:

- every global layer's slot of the split == the undivided stack's: the relayed record is the record computed in place;
- every consumer's slot == the source's slot, in both.

Rows: packed forwards (two chunk positions per forward) and one-chunk forwards (TtPrefillTransformer.forward); and
through TtPrefillRuntime, eager and traced, the record crossing as a boundary tail (``tails=`` in,
``outbound_tail_tensors`` out) as the runner hands it over.
"""

import copy

import pytest
import torch
from loguru import logger
from ttnn.device import is_blackhole

import ttnn
from models.demos.common.prefill.chunk_layout import pack_forward_tokens
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config, glm_5_3_hf_config
from models.demos.deepseek_v3_d_p.tests.glm_synthetic_weights import glm_random_transformer_state_dict
from models.demos.deepseek_v3_d_p.tests.test_mla_kv_sharing import DEVICE_PARAMS
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import mesh_shard_dims
from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import MlaKvCaches
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime, TtPrefillRuntimeConfig
from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import (
    MlaKvCacheFormat,
    init_kvpe_cache,
    init_mla_kv_cache,
    striped_cache_to_host,
)

SP_AXIS, TP_AXIS = 0, 1
NUM_LAYERS = 6
SCHEDULE = [0, 1, 1, 3, 1, 1]  # layers 2, 4, 5 attend to layer 1's KV
SOURCE, CONSUMERS = 1, (2, 4, 5)
SPLIT = [(0, 3), (3, 1), (4, 2)]
CHUNK = 1024
CACHE_SEQ = 3 * CHUNK
NUM_USERS = 2
LENGTHS = [3 * CHUNK - 512, 2 * CHUNK - 512]  # user 0: two full chunks and a partial; user 1: a full and a partial
E = PrefillChunk(0, 0, 0)
FORWARDS = [
    [PrefillChunk(0, 0, CHUNK), PrefillChunk(1, 0, CHUNK)],
    [PrefillChunk(0, CHUNK, 2 * CHUNK), PrefillChunk(1, CHUNK, LENGTHS[1])],
    [PrefillChunk(0, 2 * CHUNK, LENGTHS[0]), E],
]


class _DenseGLM53Config(GLM53Config):
    NUM_DENSE_LAYERS = NUM_LAYERS


def _config():
    config = copy.deepcopy(glm_5_3_hf_config())
    config.num_hidden_layers = NUM_LAYERS
    config.first_k_dense_replace = NUM_LAYERS
    config.indexer_types = None  # every layer runs its own indexer
    config.kv_source_layers = list(SCHEDULE)
    config.max_seq_len = CACHE_SEQ
    return config


def _caches(config, mesh_device, num_layers, num_slots=NUM_USERS):
    mesh_shape = list(mesh_device.shape)
    kvpe = init_mla_kv_cache(
        cache_format=MlaKvCacheFormat.SCALED_FP8,
        hf_config=config,
        mesh_device=mesh_device,
        seq_len=CACHE_SEQ,
        mesh_shape=mesh_shape,
        sp_axis=SP_AXIS,
        tp_axis=TP_AXIS,
        num_kvpe_cache_layers=num_layers,
        num_users=num_slots,
    )
    index = init_kvpe_cache(
        kvpe_cache_head_dim=config.index_head_dim,
        mesh_device=mesh_device,
        seq_len=CACHE_SEQ,
        mesh_shape=mesh_shape,
        sp_axis=SP_AXIS,
        tp_axis=TP_AXIS,
        num_kvpe_cache_layers=num_layers,
        num_users=num_slots,
        dtype=ttnn.bfloat8_b,
    )
    return kvpe, index


def _tokens(mesh_device, chunks, ids):
    """A forward's tokens in the packed per-chip layout (pack_forward_tokens), SP-sharded."""
    sp = mesh_device.shape[SP_AXIS]
    per_chunk = []
    for c in chunks:
        real = [] if c.is_empty else ids[c.slot_id][c.actual_start : c.actual_end].tolist()
        per_chunk.append(real + [0] * (CHUNK - len(real)))
    packed = pack_forward_tokens(per_chunk, [c.actual_start for c in chunks], sp)
    return ttnn.from_torch(
        torch.tensor(packed, dtype=torch.int64).reshape(sp, 1, len(chunks) * CHUNK // sp),
        device=mesh_device,
        dtype=ttnn.uint32,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(
            mesh_device, mesh_shape=tuple(mesh_device.shape), dims=mesh_shard_dims(0, SP_AXIS)
        ),
    )


def _slots(kvpe, mesh_device, num_layers):
    """[user][local layer] -> that slot's stored rows as raw bytes, all chips' stripes in order (users 0..NUM_USERS-1;
    a traced runtime's scratch slot after them is not compared)."""
    rows = striped_cache_to_host(kvpe.storage, mesh_device, SP_AXIS).view(torch.uint8)
    return [[rows[u * num_layers + l] for l in range(num_layers)] for u in range(NUM_USERS)]


def _calls(chunks, packed):
    """The model calls one forward of ``chunks`` takes: one packed call, or one per non-empty chunk."""
    if packed:
        return [dict(chunks=chunks)]
    return [
        dict(actual_start=c.actual_start, actual_end=c.actual_end, cache_user_id=c.slot_id, _chunks=[c])
        for c in chunks
        if not c.is_empty
    ]


@pytest.mark.parametrize(
    "mesh_device,device_params",
    [
        pytest.param(
            (4, 4),
            DEVICE_PARAMS,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-x-4x4-sp0",
        ),
    ],
    indirect=True,
)
@pytest.mark.parametrize("packed", [True, False], ids=["packed", "one-chunk"])
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(0)
def test_kv_record_relayed_across_stages_matches_one_stage(mesh_device, device_params, packed):
    config = _config()
    topology = per_axis_topology(device_params["fabric_config"])
    state_dict = glm_random_transformer_state_dict(config, _DenseGLM53Config, NUM_LAYERS)

    def build(first, n):
        return TtPrefillTransformer(
            mesh_device,
            config,
            _DenseGLM53Config,
            {
                "embed_weight": state_dict["embed_weight"],
                "layers": [dict(l) for l in state_dict["layers"][first : first + n]],
            },
            num_layers=n,
            seq_len=CHUNK,
            topology=topology,
            sp_axis=SP_AXIS,
            tp_axis=TP_AXIS,
            is_chunked=True,
            slot_num=NUM_USERS,
            max_seq_len=CACHE_SEQ,
            tp_shard_kv=True,
            first_layer_idx=first,
            is_first_rank=first == 0,
            is_last_rank=first + n == NUM_LAYERS,
            sparse_kv_cache_format=MlaKvCacheFormat.SCALED_FP8,
            forward_chunks=2 if packed else 1,
        )

    whole = build(0, NUM_LAYERS)
    stages = [build(first, n) for first, n in SPLIT]
    del state_dict
    assert not whole.receives_kv_record and not whole.forwards_kv_record
    assert [(s.receives_kv_record, s.forwards_kv_record) for s in stages] == [
        (False, True),
        (True, True),
        (True, False),
    ]
    whole_caches = _caches(config, mesh_device, NUM_LAYERS)
    stage_caches = [_caches(config, mesh_device, n) for _, n in SPLIT]
    ids = [
        torch.randint(0, config.vocab_size, (CACHE_SEQ,), generator=torch.Generator().manual_seed(7 + u))
        for u in range(NUM_USERS)
    ]

    for f, chunks in enumerate(FORWARDS):
        logger.info(f"[kv-share pipeline {'packed' if packed else 'one-chunk'}] forward {f}: {chunks}")
        for call in _calls(chunks, packed):
            call_chunks = call.pop("_chunks", chunks)
            common = dict(actual_isl=CHUNK, **call)
            x = _tokens(mesh_device, call_chunks, ids)
            whole.forward(x, whole_caches[0], index_kv_cache=whole_caches[1], **common)
            h, seed = x, None
            for stage, (kvpe, index) in zip(stages, stage_caches):
                out = stage.forward(h, kvpe, index_kv_cache=index, seed_kv_record=seed, **common)
                record = stage.last_kv_record
                assert (record is not None) == stage.forwards_kv_record
                # What the D2D sockets deliver: copies of the stage's per-chip activation and packed record. A stage
                # with no source passes on the seed it was given, so copy before freeing the inputs.
                sent_h = None if out is None else ttnn.clone(out)
                sent_seed = None if record is None else ttnn.clone(record)
                for t in (h, seed):
                    if t is not None:
                        ttnn.deallocate(t)
                h, seed = sent_h, sent_seed
            assert h is None and seed is None
    ttnn.synchronize_device(mesh_device)
    _assert_split_matches_whole(mesh_device, whole_caches[0], [kvpe for kvpe, _ in stage_caches])


def _assert_split_matches_whole(mesh_device, whole_kvpe, stage_kvpes):
    want = _slots(whole_kvpe, mesh_device, NUM_LAYERS)
    failures = []
    for u in range(NUM_USERS):
        for c in CONSUMERS:
            if not torch.equal(want[u][c], want[u][SOURCE]):
                failures.append(f"one stage: user {u} consumer {c} slot != source slot")
        assert want[u][SOURCE].count_nonzero() > 0, f"user {u}: the source slot is empty"
    for (first, n), kvpe in zip(SPLIT, stage_kvpes):
        got = _slots(kvpe, mesh_device, n)
        for u in range(NUM_USERS):
            for l in range(n):
                if not torch.equal(got[u][l], want[u][first + l]):
                    diff = (got[u][l] != want[u][first + l]).sum().item()
                    failures.append(f"split: user {u} layer {first + l}: {diff} bytes differ from one stage")
    logger.info(f"[kv-share pipeline] {len(failures)} failures")
    assert not failures, "\n".join(failures)


TRACE_DEVICE_PARAMS = {**DEVICE_PARAMS, "trace_region_size": 256 * 1024 * 1024}


@pytest.mark.parametrize(
    "mesh_device,device_params",
    [
        pytest.param(
            (4, 4),
            TRACE_DEVICE_PARAMS,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-x-4x4-sp0",
        ),
    ],
    indirect=True,
)
@pytest.mark.parametrize("traced", [False, True], ids=["eager", "traced"])
@pytest.mark.parametrize("forward_chunks", [2, 1], ids=["packed", "one-chunk"])
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(0)
def test_kv_record_tail_across_runtimes_matches_one_runtime(mesh_device, device_params, traced, forward_chunks):
    """The same split through TtPrefillRuntime: the record is a boundary tail, given as ``tails=`` and left in
    ``outbound_tail_tensors``. Packed: prefill_forward per forward. One-chunk (forward_tokens_budget = chunk, the path
    an adapter without supports_packed_forward serves): prefill_chunk per non-empty chunk. Traced: every runtime
    replays its captures (packed: one per real-chunk count), the record staged into the persistent seed before each
    replay and read from the persistent outgoing tail after; on the stage with no source that tail is the seed."""
    packed = forward_chunks > 1
    config = _config()
    topology = per_axis_topology(device_params["fabric_config"])
    state_dict = glm_random_transformer_state_dict(config, _DenseGLM53Config, NUM_LAYERS)
    mesh_device.enable_program_cache()

    def build(first, n):
        rt_config = TtPrefillRuntimeConfig(
            num_layers=n,
            max_seq_len=CACHE_SEQ,
            mesh_shape=tuple(mesh_device.shape),
            chunk_size=CHUNK,
            forward_tokens_budget=forward_chunks * CHUNK,
            num_users=NUM_USERS,
            sp_axis=SP_AXIS,
            tp_axis=TP_AXIS,
            topology=topology,
            model_cfg=_DenseGLM53Config,
            sparse_kv_cache_format=MlaKvCacheFormat.SCALED_FP8,
            use_trace=traced,
            tp_shard_kv=True,
            first_layer_idx=first,
            is_first_rank=first == 0,
            is_last_rank=first + n == NUM_LAYERS,
        )
        layers = {
            "embed_weight": state_dict["embed_weight"],
            "layers": [dict(l) for l in state_dict["layers"][first : first + n]],
        }
        return TtPrefillRuntime(mesh_device, config, layers, rt_config)

    whole = build(0, NUM_LAYERS)
    stages = [build(first, n) for first, n in SPLIT]
    del state_dict
    assert not whole.inbound_tails and not whole.outbound_tails
    assert [(s.inbound_tails, s.outbound_tails) for s in stages] == [
        ([], ["kv_record"]),
        (["kv_record"], ["kv_record"]),
        (["kv_record"], []),
    ]
    whole_caches = MlaKvCaches(*_caches(config, mesh_device, NUM_LAYERS, whole.config.cache_num_users))
    stage_caches = [
        MlaKvCaches(*_caches(config, mesh_device, n, s.config.cache_num_users)) for (_, n), s in zip(SPLIT, stages)
    ]
    ids = [
        torch.randint(0, config.vocab_size, (CACHE_SEQ,), generator=torch.Generator().manual_seed(7 + u))
        for u in range(NUM_USERS)
    ]

    def tokens(runtime, chunks):
        toks = []
        for c in chunks:
            real = [] if c.is_empty else ids[c.slot_id][c.actual_start : c.actual_end].tolist()
            toks.append(real + [0] * (CHUNK - len(real)))
        if packed:
            return runtime.make_forward_input(toks, [c.actual_start for c in chunks])
        (chunk_tokens,) = toks
        return runtime.make_chunk_input(chunk_tokens)

    def run(runtime, x, caches, chunks, tails):
        if packed:
            return runtime.prefill_forward(x, caches, chunks, tails=tails)
        (c,) = chunks
        if not traced:
            return runtime.prefill_chunk(x, caches, c.slot_id, c.actual_start, c.actual_end, tails=tails)
        # The chunk's packed (slot, start, end) record the traced path reads on device; in serving it comes off the
        # H2D / D2D socket, and prefill_chunk copies it into its persistent buffer.
        msg = ttnn.from_torch(
            torch.tensor([c.slot_id, c.actual_start, c.actual_end], dtype=torch.int64).reshape(1, 1, 1, 3),
            device=mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        out = runtime.prefill_chunk(x, caches, c.slot_id, c.actual_start, c.actual_end, metadata_msg=msg, tails=tails)
        ttnn.deallocate(msg)
        return out

    def calls(chunks):
        return [chunks] if packed else [[c] for c in chunks if not c.is_empty]

    try:
        for r, caches in zip([whole, *stages], [whole_caches, *stage_caches]):
            r.compile(caches)
        for r, caches in zip([whole, *stages], [whole_caches, *stage_caches]):
            r.capture_trace(caches)  # no-op when eager
        mode = f"{'traced' if traced else 'eager'} {'packed' if packed else 'one-chunk'}"
        for f, chunks in [(f, call) for f, forward in enumerate(FORWARDS) for call in calls(forward)]:
            logger.info(f"[kv-share runtimes {mode}] forward {f}: {chunks}")
            assert run(whole, tokens(whole, chunks), whole_caches, chunks, []) is None
            h, tails = tokens(stages[0], chunks), []
            for stage, caches in zip(stages, stage_caches):
                out = run(stage, h, caches, chunks, tails)
                sent = stage.outbound_tail_tensors
                assert len(sent) == len(stage.outbound_tails) and all(t is not None for t in sent)
                # What the D2D sockets deliver: copies of the per-chip activation and record. The runtime frees
                # what it was given; an eager stage's outputs are the caller's to free once sent, a traced stage's
                # are its persistent buffers.
                h = None if out is None else ttnn.clone(out)
                tails = [ttnn.clone(t) for t in sent]
                if not traced:
                    for t in [out, *sent]:
                        if t is not None:
                            ttnn.deallocate(t)
            assert h is None and tails == []
        ttnn.synchronize_device(mesh_device)
        _assert_split_matches_whole(mesh_device, whole_caches.kvpe, [c.kvpe for c in stage_caches])
    finally:
        # Every runtime's captures first: each is released under the sub-device managers it was captured with, which
        # the runtimes on this one mesh share and the first release_trace() removes (release_captures()).
        for r in [whole, *stages]:
            r.release_captures()
        for r in [whole, *stages]:
            r.release_trace()
