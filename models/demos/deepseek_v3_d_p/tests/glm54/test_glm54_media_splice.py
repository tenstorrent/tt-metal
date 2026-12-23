# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 media splice on device: the first rank's runtime (layer 0 of the tier-1 reduced stack, random weights) takes
a request's three chunks, with three images of random bf16 rows stored as the media module stores them
(glm53_flash/multimodal/format.py; the module's encode against the tower is test_glm54_media.py's). One image starts at
position 0, one straddles the two SP chips' halves of the second chunk, and the last crosses into the third, so two
forwards splice it; the request ends with it, so the third chunk is partial. The hidden state the layers get must equal
the host embedding with the image rows written over the image positions (HF's masked_scatter), bit for bit, and serving
must compile no program that compile() did not. With MTP, the MTP union must still hold the token embeddings after the
layers ran, including the second chunk's lookahead, which falls on two images. With mtp_media_rows the union takes the
image rows instead: its splice is called directly, since only a last rank (whose MTP layer needs real weights) gets the
union in its forward."""

import numpy as np
import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.prefill_chunk import MediaRef, PrefillChunk
from models.demos.common.prefill.runners.runner_utils import MTP_PAD_TOKEN_ID, SP_AXIS, TP_AXIS, num_mtp_tokens
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import pass_schedule
from models.demos.deepseek_v3_d_p.reference.glm_5_4.synthetic_gates import synthetic_gates
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import fabric2d_device_params, model_fabric_payload
from models.demos.deepseek_v3_d_p.tests.glm54_weights import GLM54ReducedConfig, glm54_moe_impl, glm54_reduced_config
from models.demos.deepseek_v3_d_p.tests.glm_synthetic_weights import glm_random_transformer_state_dict
from models.demos.deepseek_v3_d_p.tt.glm54.runtime import TtGlm54Runtime, TtGlm54RuntimeConfig
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode
from models.demos.deepseek_v3_d_p.tt.mtp_prefill.device_windows import MTPUnionEmbedding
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
KEYS = tuple(bytes([k]) * 32 for k in (1, 2, 3))
N = 256  # image tokens: a 448x448 image's
END = 2 * CHUNK + N // 2


class _Store:
    """An in-memory media embedding store: the encoded values by media key."""

    def __init__(self, values: dict):
        self.values = values

    def fetch_batch(self, requests):
        return [memoryview(self.values[r.media_key]) for r in requests]

    def close(self):
        pass


def _runtime(mesh_device, device_params, config, state_dict, reader, mtp_levels):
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
        mtp_levels=mtp_levels,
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
    rt.model.mtp_media_rows = bool(mtp_levels)  # warm the MTP splices too; this non-last rank gets no union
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
@pytest.mark.parametrize("mtp_levels", [0, 1], ids=["trunk", "mtp1"])
@pytest.mark.timeout(900)
def test_glm54_splices_the_towers_rows(mesh_device, device_params, monkeypatch, mtp_levels):
    if not is_blackhole():
        pytest.skip("GLM DSA ops (indexer / sparse SDPA) are Blackhole-only")
    config = glm54_reduced_config(SEQ)
    hidden = config.hidden_size
    values, rows = {}, {}
    for seed, key in enumerate(KEYS, 1):
        rows[key] = torch.randn(N, hidden, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)
        values[key] = memoryview(bytearray(media_format.stored_nbytes(N, hidden)))
        media_format.Header(media_format.MediaKind.IMAGE).write(values[key])
        media_format.embeddings(values[key], hidden)[:] = rows[key].view(torch.int16).numpy().view(np.uint16)

    state_dict = glm_random_transformer_state_dict(config, GLM54ReducedConfig, 1, seed=0)
    rt, caches = _runtime(mesh_device, device_params, config, state_dict, _Store(values), mtp_levels)
    programs = mesh_device.num_program_cache_entries()

    refs = [
        MediaRef(0, 0, N, KEYS[0]),
        MediaRef(0, CHUNK + CHUNK // SP - N // 2, CHUNK + CHUNK // SP + N // 2, KEYS[1]),
        MediaRef(0, 2 * CHUNK - N // 2, 2 * CHUNK + N // 2, KEYS[2]),
    ]
    ids = torch.randint(0, IMAGE_TOKEN_ID, (3 * CHUNK,), generator=torch.Generator().manual_seed(0))
    ids[END:] = 0
    want = state_dict["embed_weight"][ids].float()
    for ref in refs:
        ids[ref.start_pos : ref.end_pos] = IMAGE_TOKEN_ID
        want[ref.start_pos : ref.end_pos] = rows[ref.media_key].float()  # HF: masked_scatter(image_mask, image_embeds)
    n_mtp = num_mtp_tokens(mtp_levels)
    mtp_ids = torch.cat([ids[:END], torch.full((3 * CHUNK + n_mtp - END,), MTP_PAD_TOKEN_ID)])

    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=(-2, -1), mesh_shape=(SP, 4))

    def rows_of(t):
        h = ttnn.to_torch(t, mesh_composer=composer)
        return h.reshape(-1, h.shape[-1]).float()

    got, unions, mtp_rows = [], [], []
    forward, from_ids = TtPrefillTransformer.forward, MTPUnionEmbedding.from_ids

    def tap(self, token_ids, *args, input_is_embedded=False, **kwargs):
        if input_is_embedded:
            got.append(rows_of(token_ids))
        out = forward(self, token_ids, *args, input_is_embedded=input_is_embedded, **kwargs)
        if unions:
            mtp_rows.append([rows_of(part) for part in unions.pop().parts])
        return out

    monkeypatch.setattr(TtPrefillTransformer, "forward", tap)
    monkeypatch.setattr(MTPUnionEmbedding, "from_ids", lambda *a, **kw: unions.append(from_ids(*a, **kw)) or unions[-1])
    chunks = [(start, min(start + CHUNK, END)) for start in (0, CHUNK, 2 * CHUNK)]
    refs_in = lambda start, end: [r for r in refs if r.start_pos < end and r.end_pos > start]
    spliced = []
    try:
        for start, end in chunks:
            chunk_ids = ids[start : start + CHUNK].tolist()
            mtp = {}
            if mtp_levels:
                mtp["mtp_tokens"] = rt.make_mtp_tokens_input(mtp_ids[start : start + CHUNK + n_mtp].tolist())
            rt.prefill_chunk(
                rt.make_chunk_input(chunk_ids), caches, 0, start, end, media_refs=refs_in(start, end), **mtp
            )
        for start, end in chunks if mtp_levels else ():
            union = from_ids(
                rt.make_chunk_input(ids[start : start + CHUNK].tolist()),
                rt.make_mtp_tokens_input(mtp_ids[start : start + CHUNK + n_mtp].tolist()),
                rt.model.mtp_embed_ids,
                num_levels=mtp_levels,
            )
            provided = mtp_levels if end == start + CHUNK else 0
            chunk = [PrefillChunk(0, start, end)]
            rt.model._splice_media(union.trunk, chunk, refs_in(start, end), union=union, provided_levels=provided)
            spliced.append([rows_of(part) for part in union.parts])
        ttnn.synchronize_device(mesh_device)
        served = mesh_device.num_program_cache_entries()
    finally:
        rt.release_trace()
        rt.model.release_sub_device_managers()

    assert len(got) == 3
    assert torch.equal(got[0], want[:CHUNK]), "first chunk: the image at position 0"
    assert torch.equal(got[1], want[CHUNK : 2 * CHUNK]), "second chunk: the straddling image, the last image's head"
    assert torch.equal(got[2], want[2 * CHUNK :]), "partial last chunk: the last image's tail, then pad"
    assert served == programs, "serving compiled a program that compile() did not"
    if not mtp_levels:
        return
    for union_rows, rows, what in (
        (mtp_rows, state_dict["embed_weight"][ids].float(), "tokens"),
        (spliced, want, "images"),
    ):
        assert len(union_rows) == 3
        for (start, _), (trunk, lookahead) in zip(chunks, union_rows):
            assert torch.equal(trunk, rows[start : start + CHUNK]), f"{what}, chunk at {start}: MTP trunk"
            for c in range(SP):
                pos = start + (c + 1) * (CHUNK // SP)  # chip c's first lookahead slot (prepare_prefill_mtp_tokens)
                if pos < END:
                    assert torch.equal(
                        lookahead[c * n_mtp], rows[pos]
                    ), f"{what}, chunk at {start}: chip {c}'s lookahead"
