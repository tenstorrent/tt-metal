# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 media splice on device: the first rank's runtime (layer 0 of the tier-1 reduced stack, random weights) takes
a request's three chunks, with three images of random bf16 rows stored as the media module stores them
(glm53_flash/multimodal/format.py; the module's encode against the tower is test_glm54_media.py's). One image starts at
position 0, one straddles the two SP chips' halves of the second chunk, and the last crosses into the third, so two
forwards splice it; the request ends with it, so the third chunk is partial. The hidden state the layers get must equal
the host embedding with the image rows written over the image positions (HF's masked_scatter), bit for bit, and serving
must compile no program that compile() did not. With MTP, the MTP union must still hold the token embeddings after the
layers ran, including the second chunk's lookahead, which falls on two images.

Traced, the runtime stages each chunk's rows before its replay: layer 0's output must equal the eager runtime's, bit for
bit, for the three chunks and for a text-only chunk after them, which must not get the last chunk's rows; with MTP the
union must still hold the token embeddings after each replay.

Both runs also take M-RoPE positions: each chunk's offset as the engine computes it, and the images' grids (8x32, 16x16,
32x8) from their stored values. After each chunk the layer's rotary tables must hold HF's positions, and HF's text
positions again for the text-only chunk."""

import numpy as np
import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.prefill_chunk import MediaRef
from models.demos.common.prefill.runners.runner_utils import MTP_PAD_TOKEN_ID, SP_AXIS, TP_AXIS, num_mtp_tokens
from models.demos.deepseek_v3_d_p.reference.glm_5_4.mrope import MediaSpan, frequencies, position_ids
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import pass_schedule
from models.demos.deepseek_v3_d_p.reference.glm_5_4.synthetic_gates import synthetic_gates
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import fabric2d_device_params, model_fabric_payload
from models.demos.deepseek_v3_d_p.tests.glm54_weights import GLM54ReducedConfig, glm54_moe_impl, glm54_reduced_config
from models.demos.deepseek_v3_d_p.tests.glm_synthetic_weights import glm_random_transformer_state_dict
from models.demos.deepseek_v3_d_p.tt.glm54.mrope import MediaGrid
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
GRIDS = ((8, 32), (16, 16), (32, 8))
N = 256  # image tokens: a 448x448 image's
END = 2 * CHUNK + N // 2
STARTS = (0, CHUNK, 2 * CHUNK)


class _Store:
    """An in-memory media embedding store: the encoded values by media key."""

    def __init__(self, values: dict):
        self.values = values

    def fetch_batch(self, requests):
        return [memoryview(self.values[r.media_key]) for r in requests]

    def close(self):
        pass


def _runtime(mesh_device, device_params, config, state_dict, reader, mtp_levels, use_trace=False):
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
        use_trace=use_trace,
        media_max_refs=len(KEYS),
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
    if use_trace:
        rt.capture_trace(caches)
    return rt, caches


def _request(hidden):
    """The three images' rows, their values as the media module stores them, the refs and the request's token ids."""
    values, rows = {}, {}
    for seed, (key, grid) in enumerate(zip(KEYS, GRIDS), 1):
        rows[key] = torch.randn(N, hidden, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)
        values[key] = memoryview(bytearray(media_format.stored_nbytes(N, hidden)))
        media_format.Header(media_format.MediaKind.IMAGE, grid).write(values[key])
        media_format.embeddings(values[key], hidden)[:] = rows[key].view(torch.int16).numpy().view(np.uint16)
    refs = [
        MediaRef(0, 0, N, KEYS[0]),
        MediaRef(0, CHUNK + CHUNK // SP - N // 2, CHUNK + CHUNK // SP + N // 2, KEYS[1]),
        MediaRef(0, 2 * CHUNK - N // 2, 2 * CHUNK + N // 2, KEYS[2]),
    ]
    ids = _text_ids(seed=0)
    for ref in refs:
        ids[ref.start_pos : ref.end_pos] = IMAGE_TOKEN_ID
    return rows, values, refs, ids


def _text_ids(seed):
    ids = torch.randint(0, IMAGE_TOKEN_ID, (3 * CHUNK,), generator=torch.Generator().manual_seed(seed))
    ids[END:] = 0
    return ids


def _rows_of(mesh_device):
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=(-2, -1), mesh_shape=(SP, 4))

    def rows_of(t):
        h = ttnn.to_torch(t, mesh_composer=composer)
        return h.reshape(-1, h.shape[-1]).float()

    return rows_of


def _tap_forward(monkeypatch, rows_of):
    """The rows each forward's layers get, and, with MTP, its union's rows after the layers ran."""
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
    return got, mtp_rows


def _mtp_input(rt, ids, mtp_levels, start):
    """prefill_chunk's MTP lookahead for the chunk at ``start``: none without MTP."""
    if not mtp_levels:
        return {}
    n_mtp = num_mtp_tokens(mtp_levels)
    mtp_ids = torch.cat([ids[:END], torch.full((3 * CHUNK + n_mtp - END,), MTP_PAD_TOKEN_ID)])
    return {"mtp_tokens": rt.make_mtp_tokens_input(mtp_ids[start : start + CHUNK + n_mtp].tolist())}


def _check_mtp_unions(mtp_rows, ids, embed, mtp_levels):
    """MTP's union keeps the token embeddings after the layers ran: its trunk, and each chip's first lookahead slot,
    two of them on images."""
    n_mtp = num_mtp_tokens(mtp_levels)
    assert len(mtp_rows) == 3
    for start, (trunk, lookahead) in zip(STARTS, mtp_rows):
        assert torch.equal(trunk, embed[ids[start : start + CHUNK]]), f"chunk at {start}: MTP trunk"
        for c in range(SP):
            pos = start + (c + 1) * (CHUNK // SP)  # chip c's first lookahead slot (prepare_prefill_mtp_tokens)
            if pos < END:
                assert torch.equal(lookahead[c * n_mtp], embed[ids[pos]]), f"chunk at {start}: chip {c}'s lookahead"


MESH_2X4 = pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (2, 4),
            fabric2d_device_params(
                fabric_payload_size=model_fabric_payload("glm_5_4"),
                l1_small_size=GLM54Adapter.l1_small_size,
                trace_region_size=64 * 1024 * 1024,
            ),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 4), topology="mesh-2x4"),
            id="fabric2d-2x4",
        )
    ],
    indirect=True,
)
MTP_LEVELS = pytest.mark.parametrize("mtp_levels", [0, 1], ids=["trunk", "mtp1"])


@MESH_2X4
@MTP_LEVELS
@pytest.mark.timeout(900)
def test_glm54_splices_the_towers_rows(mesh_device, device_params, monkeypatch, mtp_levels):
    if not is_blackhole():
        pytest.skip("GLM DSA ops (indexer / sparse SDPA) are Blackhole-only")
    config = glm54_reduced_config(SEQ)
    rows, values, refs, ids = _request(config.hidden_size)
    state_dict = glm_random_transformer_state_dict(config, GLM54ReducedConfig, 1, seed=0)
    rt, caches = _runtime(mesh_device, device_params, config, state_dict, _Store(values), mtp_levels)
    programs = mesh_device.num_program_cache_entries()

    want = state_dict["embed_weight"][ids].float()
    for ref in refs:
        want[ref.start_pos : ref.end_pos] = rows[ref.media_key].float()  # HF: masked_scatter(image_mask, image_embeds)
    rows_of = _rows_of(mesh_device)
    got, mtp_rows = _tap_forward(monkeypatch, rows_of)
    try:
        for start in STARTS:
            end = min(start + CHUNK, END)
            chunk_refs = [r for r in refs if r.start_pos < end and r.end_pos > start]
            chunk_ids = ids[start : start + CHUNK].tolist()
            mtp = _mtp_input(rt, ids, mtp_levels, start)
            rt.prefill_chunk(rt.make_chunk_input(chunk_ids), caches, 0, start, end, media_refs=chunk_refs, **mtp)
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
    if mtp_levels:
        _check_mtp_unions(mtp_rows, ids, state_dict["embed_weight"].float(), mtp_levels)


@MESH_2X4
@MTP_LEVELS
@pytest.mark.timeout(900)
def test_glm54_traced_splice_matches_eager(mesh_device, device_params, monkeypatch, mtp_levels):
    if not is_blackhole():
        pytest.skip("GLM DSA ops (indexer / sparse SDPA) are Blackhole-only")
    config = glm54_reduced_config(SEQ)
    _, values, refs, ids = _request(config.hidden_size)
    grids = [MediaGrid(r.start_pos, *g) for r, g in zip(refs, GRIDS)]
    media = frequencies(position_ids(END, [MediaSpan(g.start, g.end, g.height, g.width) for g in grids])[0])
    text = _text_ids(seed=1)
    schedule = [(ids, start, refs, media) for start in STARTS] + [(text, 0, [], frequencies(position_ids(END, [])[0]))]
    state_dict = glm_random_transformer_state_dict(config, GLM54ReducedConfig, 1, seed=0)
    rows_of = _rows_of(mesh_device)
    unions = []
    out = {}
    for use_trace in (False, True):
        if use_trace and mtp_levels:
            # The captured forward's union, kept allocated: each replay rebuilds it in place.
            from_ids = MTPUnionEmbedding.from_ids
            monkeypatch.setattr(MTPUnionEmbedding, "deallocate", lambda self: None)
            monkeypatch.setattr(
                MTPUnionEmbedding, "from_ids", lambda *a, **kw: unions.append(from_ids(*a, **kw)) or unions[-1]
            )
        rt, caches = _runtime(mesh_device, device_params, config, state_dict, _Store(values), mtp_levels, use_trace)
        programs = mesh_device.num_program_cache_entries()
        out[use_trace], mtp_rows, h = [], [], None
        try:
            for tokens, start, request_refs, phases in schedule:
                end = min(start + CHUNK, END)
                chunk_refs = [r for r in request_refs if r.start_pos < end and r.end_pos > start]
                offset = sum(g.offset for g in grids if g.end <= start) if request_refs else 0
                record = {"metadata_msg": rt._warm_metadata_msg((0, start, end))} if use_trace else {}
                h = rt.prefill_chunk(
                    rt.make_chunk_input(tokens[start : start + CHUNK].tolist()),
                    caches,
                    0,
                    start,
                    end,
                    media_refs=chunk_refs,
                    rope_offset=offset,
                    **_mtp_input(rt, tokens, mtp_levels, start),
                    **record,
                )
                if use_trace:
                    ttnn.deallocate(record["metadata_msg"])
                for got, want in zip(_rotations(rt, start, end), (phases.real, phases.imag)):
                    want = want[start:end].repeat_interleave(2, dim=-1)
                    torch.testing.assert_close(got, want.expand_as(got), atol=0.004, rtol=0, msg=f"chunk at {start}")
                out[use_trace].append(rows_of(h[0] if isinstance(h, list) else h)[: end - start])
                if unions:
                    mtp_rows.append([rows_of(part) for part in unions[-1].parts])
            ttnn.synchronize_device(mesh_device)
            served = mesh_device.num_program_cache_entries()
        finally:
            rt.release_trace()
            rt.model.release_sub_device_managers()
            del rt, caches, h  # the traced runtime is built and captured on a mesh without the eager one
        if use_trace:
            assert served == programs, "a replay compiled a program"

    for k, (eager, traced) in enumerate(zip(out[False], out[True])):
        assert torch.equal(traced, eager), f"chunk {k}: traced layer 0 output differs from eager"
    if mtp_levels:
        _check_mtp_unions(mtp_rows[:3], ids, state_dict["embed_weight"].float(), mtp_levels)


def _rotations(rt, start, end):
    """The layer's rotary rows of the chunk [start, end), each TP replica's in token order (test_glm54_stage_device)."""
    local, out = CHUNK // SP, []
    for key in ("cos_matrix", "sin_matrix"):
        t = rt.model.indexed_rope[key]
        whole = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(t.device(), dim=0))
        chips = torch.chunk(whole, t.device().get_num_devices(), dim=0)
        rows = torch.stack([x.reshape(-1, 64)[start // SP : start // SP + local] for x in chips])
        out.append(rows.view(SP, -1, local, 64).transpose(0, 1).flatten(1, 2)[:, : end - start].float())
    return out
