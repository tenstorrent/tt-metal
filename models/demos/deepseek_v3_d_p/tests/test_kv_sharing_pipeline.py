# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""KV sharing across pipeline stages (tt/mla/kv_sharing.py), on a reduced synthetic stack.

Six dense GLM-5.3 layers on the scaled-FP8 cache Mistral Large 4 serves from, each layer with its own indexer, and a
KV-sharing schedule laid on top: layers 2, 4 and 5 attend to layer 1's KV. The stack runs undivided and split into
three stages [0, 3) [3, 4) [4, 6) on one 4x4 mesh through TtPrefillRuntime, the split handing the activation and the KV
record stage to stage as the runner's D2D sockets would (the same per-chip tensors): the record is a boundary tail,
given as ``tails=`` and left in ``outbound_tail_tensors``.

- stage 0 holds the source (layer 1) and a consumer on the same stage (layer 2), and sends the record;
- stage 1 holds no consumer and passes the record on;
- stage 2 holds two consumers and only takes the record.

Over several chunks (two users, full and partial chunks), one chunk a forward (a model with KV sharing has no packed
forward), what must hold, bit for bit:

- every global layer's slot of the split == the undivided stack's: the relayed record is the record computed in place;
- every consumer's slot == the source's slot, in both.

Rows: eager and traced (every runtime replays its capture, the record staged into the persistent seed before each
replay and read from the persistent outgoing tail after; on the stage with no source that tail is the seed).
"""

import copy

import pytest
import torch
from loguru import logger
from ttnn.device import is_blackhole

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config, glm_5_3_hf_config
from models.demos.deepseek_v3_d_p.tests.glm_synthetic_weights import glm_random_transformer_state_dict
from models.demos.deepseek_v3_d_p.tests.test_mla_kv_sharing import DEVICE_PARAMS
from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import MlaKvCaches
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime, TtPrefillRuntimeConfig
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
# In serving order: the users' chunks interleaved, as the scheduler hands them out.
CHUNKS = [
    PrefillChunk(0, 0, CHUNK),
    PrefillChunk(1, 0, CHUNK),
    PrefillChunk(0, CHUNK, 2 * CHUNK),
    PrefillChunk(1, CHUNK, LENGTHS[1]),
    PrefillChunk(0, 2 * CHUNK, LENGTHS[0]),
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


def _slots(kvpe, mesh_device, num_layers):
    """[user][local layer] -> that slot's stored rows as raw bytes, all chips' stripes in order (users 0..NUM_USERS-1;
    a traced runtime's scratch slot after them is not compared)."""
    rows = striped_cache_to_host(kvpe.storage, mesh_device, SP_AXIS).view(torch.uint8)
    return [[rows[u * num_layers + l] for l in range(num_layers)] for u in range(NUM_USERS)]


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
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(0)
def test_kv_record_tail_across_runtimes_matches_one_runtime(mesh_device, device_params, traced):
    """prefill_chunk per non-empty chunk (forward_tokens_budget = chunk, the path an adapter without
    supports_packed_forward serves), the split against one runtime of the whole stack."""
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
            forward_tokens_budget=CHUNK,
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

    def tokens(runtime, c):
        real = ids[c.slot_id][c.actual_start : c.actual_end].tolist()
        return runtime.make_chunk_input(real + [0] * (CHUNK - len(real)))

    def run(runtime, x, caches, c, tails):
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

    try:
        for r, caches in zip([whole, *stages], [whole_caches, *stage_caches]):
            r.compile(caches)
        for r, caches in zip([whole, *stages], [whole_caches, *stage_caches]):
            r.capture_trace(caches)  # no-op when eager
        mode = "traced" if traced else "eager"
        for c in CHUNKS:
            logger.info(f"[kv-share runtimes {mode}] {c}")
            assert run(whole, tokens(whole, c), whole_caches, c, []) is None
            h, tails = tokens(stages[0], c), []
            for stage, caches in zip(stages, stage_caches):
                out = run(stage, h, caches, c, tails)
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
