# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttMLA KV sharing on device (tt/mla/kv_sharing.py): a layer that attends to another layer's KV.

Per chunk, three layers run on the same hidden state, each into its own slot of one shared KV cache:

- the *source* (another layer attends to its KV) packs its chunk's KV record, writes its slot from it and leaves the
  record in ``last_kv_record``;
- the *consumer* has no KV stem: it writes the source's record into its own slot and attends over that slot;
- the *twin* is the consumer's layer built as an ordinary KV owner whose KV branch weights are the source's.

What must hold, bit for bit, after every chunk (two chunks, the second partial):

- consumer slot == source slot: the record is written as it is;
- twin slot == source slot, and consumer output == twin output: attending to a relayed record is the same
  computation as computing that KV in place. The consumer's own (unused) KV branch weights differ from the source's,
  so a consumer that ran its own stem would fail the output comparison.

Rows: Mistral Large 4's attention without its indexer (direct Q, NoPE layers 35 -> 39, the bfloat8 TILE cache, TP-deduped
as ML4 binds it), and a sparse GLM-5.3 layer with a kv_source schedule laid on top, on the scaled-FP8 cache Mistral
Large 4 serves from (the record is the packed 656-byte row).
"""

import copy

import pytest
import torch
from loguru import logger
from ttnn.device import is_blackhole

import ttnn
from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import random_mla_weights
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import glm_5_3_hf_config
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params
from models.demos.deepseek_v3_d_p.tests.test_mla import _ML4_FABRIC_PAYLOAD, direct_q_config_weights
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.rope import RotarySetup
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import (
    MlaKvCacheFormat,
    init_kvpe_cache,
    init_mla_kv_cache,
    striped_cache_to_host,
)

SP_AXIS, TP_AXIS = 0, 1
CHUNK = 1024  # a multiple of sp * tp * 32 = 512, as the TP-deduped write needs
CHUNK_VALID = [1024, 512]  # a full chunk, then a half-padded one that attends to the first through the cache
CACHE_SEQ = 2 * CHUNK
SOURCE_SLOT, CONSUMER_SLOT, TWIN_SLOT = 0, 1, 2
NUM_SLOTS = 3

DEVICE_PARAMS = torus_x_device_params(
    fabric_payload_size=_ML4_FABRIC_PAYLOAD,
    l1_small_size=MistralLarge4Config.L1_SMALL_SIZE,
    trace_region_size=16 * 1024 * 1024,
)


def _ml4_dense_case():
    """ML4 layers 35 (source) and 39 (consumer), NoPE, direct Q, dense; the twin is layer 39 owning its KV."""
    config, consumer = direct_q_config_weights("reduced", 39)
    _, source = direct_q_config_weights("reduced", 35)
    # direct_q_config_weights seeds every layer alike; give the source other values, so the consumer's own (unused)
    # KV branch weights differ from the record's.
    source = {name: (w.float() * 1.5 + 0.001).to(w.dtype) for name, w in source.items()}
    assert config.kv_source_layers[39] == 35 and not config.no_rope_layers[39] and not config.no_rope_layers[35]
    twin_config = copy.copy(config)
    twin_config.kv_source_layers = [i for i in range(config.num_hidden_layers)]
    twin = dict(consumer)
    twin["kv_a_proj_with_mqa.weight"] = source["kv_a_proj_with_mqa.weight"]
    twin["kv_a_layernorm.weight"] = source["kv_a_layernorm.weight"]
    return dict(
        config=config,
        twin_config=twin_config,
        layers=(35, 39, 39),
        weights=(source, consumer, twin),
        has_indexer=False,
        cache_format=MlaKvCacheFormat.BFP8_TILE,
    )


def _glm_sparse_case():
    """GLM-5.3's sparse layer on the scaled-FP8 cache with a schedule laid on top: layer 1 attends to layer 0's KV;
    layer 2 is the twin (layer 1's weights, layer 0's KV branch). indexer_types is dropped so each layer runs its own
    indexer into its own index-key slot."""
    config = glm_5_3_hf_config()
    config.indexer_types = None
    config.kv_source_layers = [0, 0] + list(range(2, config.num_hidden_layers))
    source, consumer = random_mla_weights(config, seed=11), random_mla_weights(config, seed=12)
    twin = dict(consumer)
    twin["kv_a_proj_with_mqa.weight"] = source["kv_a_proj_with_mqa.weight"]
    twin["kv_a_layernorm.weight"] = source["kv_a_layernorm.weight"]
    return dict(
        config=config,
        twin_config=config,  # layer 2 owns its KV in this schedule
        layers=(0, 1, 2),
        weights=(source, consumer, twin),
        has_indexer=True,
        cache_format=MlaKvCacheFormat.SCALED_FP8,
    )


CASES = {"ml4-dense": _ml4_dense_case, "glm-sparse-scaled-fp8": _glm_sparse_case}


def _cache_rows(cache, mesh_device) -> torch.Tensor:
    """Every slot's stored rows, all chips' stripes in order: [slots, seq_len_cache, row]. Scaled FP8 rows as raw
    bytes; bfloat8 decoded, which is exact and one-to-one per block."""
    rows = striped_cache_to_host(cache.storage, mesh_device, SP_AXIS)
    return rows.view(torch.uint8) if rows.dtype == torch.float8_e4m3fn else rows


def _host(t, mesh_device):
    dims = [None, None]
    dims[TP_AXIS], dims[SP_AXIS] = -1, -2
    return ttnn.to_torch(
        t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=dims, mesh_shape=mesh_device.shape)
    ).to(torch.bfloat16)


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
@pytest.mark.parametrize("case", list(CASES))
# kv-only: the consumer as a stage's last layer under kv_only_last_layer (ML4's layer 71 is a consumer) writes the
# record and stops before attention (_forward_kv_only).
@pytest.mark.parametrize("kv_only", [False, True], ids=["full", "kv-only"])
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(0)
def test_mla_kv_consumer_slot_is_the_source_slot(mesh_device, device_params, case, kv_only):
    spec = CASES[case]()
    config = spec["config"]
    config.max_seq_len = CACHE_SEQ
    spec["twin_config"].max_seq_len = CACHE_SEQ
    mesh_shape = tuple(mesh_device.shape)
    topology = per_axis_topology(device_params["fabric_config"])

    def build(layer_cfg, layer_idx, weights):
        return ttMLA(
            layer_cfg,
            weights,
            mesh_device,
            layer_idx=layer_idx,
            seq_len=CACHE_SEQ,
            sp_axis=SP_AXIS,
            tp_axis=TP_AXIS,
            topology=topology,
            is_chunked=True,
            active_seq_len=CHUNK,
            layer_num=NUM_SLOTS,
            tp_shard_kv=True,
            has_indexer=spec["has_indexer"],
            sparse_kv_cache_format=spec["cache_format"],
        )

    source_l, consumer_l, twin_l = spec["layers"]
    source_w, consumer_w, twin_w = spec["weights"]
    source = build(config, source_l, source_w)
    consumer = build(config, consumer_l, consumer_w)
    twin = build(spec["twin_config"], twin_l, twin_w)
    assert source.is_kv_source and source._owns_kv
    assert not consumer._owns_kv and not consumer.is_kv_source
    assert twin._owns_kv and not twin.is_kv_source

    cache = init_mla_kv_cache(
        cache_format=spec["cache_format"],
        hf_config=config,
        mesh_device=mesh_device,
        seq_len=CACHE_SEQ,
        mesh_shape=mesh_shape,
        sp_axis=SP_AXIS,
        num_kvpe_cache_layers=NUM_SLOTS,
        tp_axis=TP_AXIS,
    )
    index_cache = None
    if spec["has_indexer"]:
        index_cache = init_kvpe_cache(
            kvpe_cache_head_dim=config.index_head_dim,
            mesh_device=mesh_device,
            seq_len=CACHE_SEQ,
            mesh_shape=mesh_shape,
            sp_axis=SP_AXIS,
            num_kvpe_cache_layers=NUM_SLOTS,
            dtype=ttnn.bfloat8_b,
            tp_axis=TP_AXIS,
        )
    rope = RotarySetup(config, mesh_device, sp_axis=SP_AXIS).get_rope_tensors_indexed(
        cache_seq_len_global=CACHE_SEQ, chunk_size_global=CHUNK
    )

    torch.manual_seed(7)
    dims = [None, None]
    dims[TP_AXIS], dims[SP_AXIS] = -1, -2
    start = 0
    for k, valid in enumerate(CHUNK_VALID):
        hidden = torch.zeros(1, 1, CHUNK, config.hidden_size, dtype=torch.bfloat16)
        hidden[..., :valid, :] = torch.randn(valid, config.hidden_size, dtype=torch.bfloat16)
        tt_hidden = ttnn.from_torch(
            hidden,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=dims),
        )
        common = dict(
            rope_tensors=rope,
            kvpe_cache=cache,
            actual_start=start,
            actual_end=start + valid,
            index_kv_cache=index_cache,
        )
        out_source = source.forward(tt_hidden, cache_layer_idx=SOURCE_SLOT, **common)
        record = source.last_kv_record
        assert record is not None, "the source left no KV record"
        out_consumer = consumer.forward(
            tt_hidden, cache_layer_idx=CONSUMER_SLOT, kv_record=record, force_kv_only=kv_only, **common
        )
        assert (out_consumer is None) == kv_only
        out_twin = twin.forward(tt_hidden, cache_layer_idx=TWIN_SLOT, **common)
        assert twin.last_kv_record is None and consumer.last_kv_record is None
        ttnn.synchronize_device(mesh_device)

        rows = _cache_rows(cache, mesh_device)
        src, con, twn = rows[SOURCE_SLOT], rows[CONSUMER_SLOT], rows[TWIN_SLOT]
        assert torch.equal(src, con), f"chunk {k}: consumer slot != source slot"
        assert torch.equal(src, twn), f"chunk {k}: twin slot != source slot"
        assert src.count_nonzero() > 0, f"chunk {k}: the source slot is empty"
        if not kv_only:
            got, want = _host(out_consumer, mesh_device), _host(out_twin, mesh_device)
            assert torch.isfinite(got).all(), f"chunk {k}: non-finite consumer output"
            assert torch.equal(
                got, want
            ), f"chunk {k}: consumer output != twin output (max abs diff {(got.float() - want.float()).abs().max()})"
        logger.info(
            f"[{case} {'kv-only' if kv_only else 'full'}] chunk {k} (valid {valid}): consumer == twin == source slot "
            f"({src.count_nonzero()} nonzero); source output finite "
            f"{bool(torch.isfinite(_host(out_source, mesh_device)).all())}"
        )
        for t in (out_source, out_consumer, out_twin, record, tt_hidden):
            if t is not None:
                ttnn.deallocate(t)
        start += valid
