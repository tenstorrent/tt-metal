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

Rows: packed forwards (two chunk positions per forward) and one-chunk forwards (TtPrefillTransformer.forward).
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
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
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


def _caches(config, mesh_device, num_layers):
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
        num_users=NUM_USERS,
    )
    index = init_kvpe_cache(
        kvpe_cache_head_dim=config.index_head_dim,
        mesh_device=mesh_device,
        seq_len=CACHE_SEQ,
        mesh_shape=mesh_shape,
        sp_axis=SP_AXIS,
        tp_axis=TP_AXIS,
        num_kvpe_cache_layers=num_layers,
        num_users=NUM_USERS,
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
    """[user][local layer] -> that slot's stored rows as raw bytes, all chips' stripes in order."""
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

    want = _slots(whole_caches[0], mesh_device, NUM_LAYERS)
    failures = []
    for u in range(NUM_USERS):
        for c in CONSUMERS:
            if not torch.equal(want[u][c], want[u][SOURCE]):
                failures.append(f"one stage: user {u} consumer {c} slot != source slot")
        assert want[u][SOURCE].count_nonzero() > 0, f"user {u}: the source slot is empty"
    for (first, n), (kvpe, _) in zip(SPLIT, stage_caches):
        got = _slots(kvpe, mesh_device, n)
        for u in range(NUM_USERS):
            for l in range(n):
                if not torch.equal(got[u][l], want[u][first + l]):
                    diff = (got[u][l] != want[u][first + l]).sum().item()
                    failures.append(f"split: user {u} layer {first + l}: {diff} bytes differ from one stage")
    logger.info(f"[kv-share pipeline] {len(failures)} failures")
    assert not failures, "\n".join(failures)
