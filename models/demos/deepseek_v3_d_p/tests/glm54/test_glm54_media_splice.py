# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 media splice on device: the first rank's runtime (layer 0 of the tier-1 reduced stack, random weights) takes
a chunk with one image of random bf16 rows, stored as the media module stores them (glm53_flash/multimodal/format.py;
the module's encode against the tower is test_glm54_media.py's). The hidden state its layers get must equal the host
embedding with the image rows written over the image positions (HF's masked_scatter), bit for bit. The chunk is the
request's second, so the refs' absolute positions differ from the chunk's rows, and the image straddles the two SP
chips' halves of it."""

import numpy as np
import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.prefill_chunk import MediaRef
from models.demos.common.prefill.runners.runner_utils import SP_AXIS, TP_AXIS
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import pass_schedule
from models.demos.deepseek_v3_d_p.reference.glm_5_4.synthetic_gates import synthetic_gates
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import fabric2d_device_params, model_fabric_payload
from models.demos.deepseek_v3_d_p.tests.glm54_weights import GLM54ReducedConfig, glm54_moe_impl, glm54_reduced_config
from models.demos.deepseek_v3_d_p.tests.glm_synthetic_weights import glm_random_transformer_state_dict
from models.demos.deepseek_v3_d_p.tt.glm54.runtime import TtGlm54Runtime, TtGlm54RuntimeConfig
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3 import GLM53Adapter
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter
from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import MlaKvCaches
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer
from models.demos.deepseek_v3_d_p.utils.chunk_config import PREFILL_CHUNK_TOKENS_PER_CHIP
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat, init_kvpe_cache, init_mla_kv_cache
from models.demos.glm53_flash.multimodal import format as media_format
from models.demos.glm53_flash.tt.mm_inputs import IMAGE_TOKEN_ID

SP = 2
CHUNK = PREFILL_CHUNK_TOKENS_PER_CHIP * SP
SEQ = 32 * CHUNK  # a multiple of the chunk and of 8192 (KV slots start on DRAM bank 0)
FORMAT = MlaKvCacheFormat.SCALED_FP8
KEY = bytes(range(32))
N = 256  # image tokens: a 448x448 image's


class _Store:
    """An in-memory media embedding store: the encoded values by media key."""

    def __init__(self, values: dict):
        self.values = values

    def fetch_batch(self, requests):
        return [memoryview(self.values[r.media_key]) for r in requests]

    def close(self):
        pass


def _runtime(mesh_device, device_params, config, state_dict, reader):
    rs = pass_schedule(config).rank_slice(0, 1)  # G0: layer 0, the prelude's dense layer with a full indexer
    rt_config = TtGlm54RuntimeConfig(
        num_layers=rs.num_layers,
        max_seq_len=SEQ,
        mesh_shape=tuple(mesh_device.shape),
        sp_axis=SP_AXIS,
        tp_axis=TP_AXIS,
        chunk_size=CHUNK,
        num_users=1,
        num_links=1,
        topology=per_axis_topology(device_params["fabric_config"]),
        capacity_factor=8,
        gate_fallback_mode=GateComputeMode.DEVICE_FP32,
        model_cfg=GLM54ReducedConfig,
        moe_impl=glm54_moe_impl(),
        routing_use_l1_small_for_semaphores=GLM53Adapter.routing_use_l1_small_for_semaphores,
        sparse_kv_cache_format=FORMAT,
        tp_shard_kv=True,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=False,
        loop_passes=rs.loop_passes,
        loop_gates=synthetic_gates(config.hidden_size, config.loop_count, seed=0),
    )
    rt = TtGlm54Runtime(mesh_device, config, state_dict, rt_config, media_embedding_reader=reader)
    cache = dict(mesh_device=mesh_device, seq_len=SEQ, mesh_shape=list(mesh_device.shape), sp_axis=SP_AXIS)
    caches = MlaKvCaches(
        kvpe=init_mla_kv_cache(
            cache_format=FORMAT,
            hf_config=config,
            tp_axis=TP_AXIS,
            num_kvpe_cache_layers=1,
            num_users=rt_config.cache_num_users,
            **cache,
        ),
        index=init_kvpe_cache(
            kvpe_cache_head_dim=config.index_head_dim,
            tp_axis=TP_AXIS,
            num_kvpe_cache_layers=1,
            num_users=rt_config.cache_num_users,
            dtype=ttnn.bfloat8_b,
            **cache,
        ),
    )
    rt.compile(caches)  # warms the splice too (TtGlm54Runtime._warm_media)
    return rt, caches


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (2, 4),
            fabric2d_device_params(
                fabric_payload_size=model_fabric_payload("glm_5_4"), l1_small_size=GLM54Adapter.l1_small_size
            ),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 4), topology="mesh-2x4"),
            id="fabric2d-2x4",
        )
    ],
    indirect=True,
)
@pytest.mark.timeout(0)
def test_glm54_splices_the_towers_rows(mesh_device, device_params, monkeypatch):
    if not is_blackhole():
        pytest.skip("GLM DSA ops (indexer / sparse SDPA) are Blackhole-only")
    value = memoryview(bytearray(media_format.stored_nbytes(N, 6144)))
    media_format.Header(media_format.MediaKind.IMAGE).write(value)
    rows = torch.randn(N, 6144, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    media_format.embeddings(value, 6144)[:] = rows.view(torch.int16).numpy().view(np.uint16)

    config = glm54_reduced_config(SEQ)
    state_dict = glm_random_transformer_state_dict(config, GLM54ReducedConfig, 1, seed=0)
    rt, caches = _runtime(mesh_device, device_params, config, state_dict, _Store({KEY: value}))

    start = CHUNK // SP - N // 2  # across the SP boundary
    ids = torch.randint(0, IMAGE_TOKEN_ID, (CHUNK,), generator=torch.Generator().manual_seed(0))
    ids[start : start + N] = IMAGE_TOKEN_ID
    want = state_dict["embed_weight"][ids].float()
    want[ids == IMAGE_TOKEN_ID] = rows.float()  # HF: inputs_embeds.masked_scatter(image_mask, image_embeds)

    got = []
    forward = TtPrefillTransformer.forward

    def tap(self, token_ids, *args, input_is_embedded=False, **kwargs):
        if input_is_embedded:
            composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=(-2, -1), mesh_shape=(SP, 4))
            h = ttnn.to_torch(token_ids, mesh_composer=composer)
            got.append(h.reshape(-1, h.shape[-1]).float())
        return forward(self, token_ids, *args, input_is_embedded=input_is_embedded, **kwargs)

    monkeypatch.setattr(TtPrefillTransformer, "forward", tap)
    ref = MediaRef(0, CHUNK + start, CHUNK + start + N, KEY)
    rt.prefill_chunk(rt.make_chunk_input(ids.tolist()), caches, 0, CHUNK, 2 * CHUNK, media_refs=[ref])
    ttnn.synchronize_device(mesh_device)
    rt.release_trace()
    rt.model.release_sub_device_managers()

    assert len(got) == 1 and torch.equal(got[0], want)
