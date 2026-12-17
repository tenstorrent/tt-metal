# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host tests of the PUP tt-d-gen prefill runner pieces (no device): config, GDN Snapshot geometry and host decoders,
the KV chunk address table (the prefill <-> decode contract), media from stored values, the runtime's host staging
helpers, adapter descriptors."""

import types

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen36.tt.runners import gdn_state as gs
from models.demos.blackhole.qwen36.tt.runners import kv_table
from models.demos.blackhole.qwen36.tt.runners import media as pm
from models.demos.blackhole.qwen36.tt.runners.config import DEFAULT_CONFIG, PupPrefillConfig
from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import assemble_convolution, convolution_segment_to_torch
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import kda_chunk_n_tokens, kda_segment_bytes, kda_window

R = gs.gdn_geometry()  # the decode ring's form on a (1, 4) column: what the table publishes
HK, HV, D = 16, 32, 128  # Qwen3.5-9B's GDN key / value heads and head dim


# --- config -------------------------------------------------------------------------------------------------------


def test_config_serving_and_validation(expect_error):
    c = DEFAULT_CONFIG.with_serving(num_users=1, max_seq_len=8192)
    assert (c.num_users, c.max_seq_len, c.chunk_size, c.blocks_per_slot) == (1, 8192, 4096, 128)
    assert DEFAULT_CONFIG.with_serving() == DEFAULT_CONFIG
    with expect_error(ValueError, "one slot"):
        DEFAULT_CONFIG.with_serving(num_users=4)
    with expect_error(ValueError, "chunk_size 8192 > max_seq_len 4096"):
        PupPrefillConfig(chunk_size=8192, max_seq_len=4096)
    with expect_error(ValueError, "buckets / prefix_align"):
        PupPrefillConfig(buckets=(100,))
    with expect_error(ValueError, "prefix_max: whole blocks"):
        PupPrefillConfig(prefix_max=8192)


def test_manifest_matches_the_config():
    import json
    from pathlib import Path

    from models.demos.blackhole.qwen36.tt.runners import adapter

    env = json.loads((Path(adapter.__file__).parent / "manifests" / "qwen35_9b_pup.json").read_text())["env"]
    assert env["PREFILL_MODEL"] == "qwen35_9b_pup"
    c = DEFAULT_CONFIG.with_serving(
        num_users=env["PREFILL_NUM_USERS"], max_seq_len=env["PREFILL_MAX_SEQ_LEN"], chunk_size=env["PREFILL_CHUNK_SIZE"]
    )
    assert (int(env["PREFILL_SP"]), int(env["PREFILL_TP"])) == (1, c.tp)
    # main's column prefill profile (Ring CCLs, transposed AGMM grids) runs only on the 1D ring fabric
    assert env["PREFILL_FABRIC_MODE"] == "1d_ring"


# --- the runtime's host helpers -----------------------------------------------------------------------------------


def test_system_turn_boundary():
    """The snapshot boundary: the system turn (through the first <|im_end|>, or the whole chunk when the cut falls inside
    it) floored to 128 and at most L - 3; no snapshot below 128, above prefix_max, or with an image token before it."""
    from models.demos.blackhole.qwen36.tt.runners.runtime import prefix_len

    P = lambda ids, end=7: prefix_len(ids, end_token=end, align=128, max_len=1024, image_token=9)  # noqa: E731
    ids = torch.zeros(1, 900, dtype=torch.int32)
    ids[0, 600] = 7  # system turn = [0, 601)
    assert P(ids) == 512
    ids2 = ids.clone()
    ids2[0, 700] = 7  # only the first <|im_end|> counts
    assert P(ids2) == 512
    ids3 = ids.clone()
    ids3[0, 100] = 9  # an image inside the system turn: no snapshot
    assert P(ids3) == 0
    tail = torch.zeros(1, 513, dtype=torch.int32)
    tail[0, 511] = 7  # P = 512 would leave a 1-token tail: the prefix stops at the 128 below
    assert P(tail) == 384
    cut = torch.zeros(1, 704, dtype=torch.int32)  # the engine's cut falls inside a 715-token system turn
    assert P(cut) == 640
    short = torch.zeros(1, 300, dtype=torch.int32)
    short[0, 100] = 7
    assert P(short) == 0  # < 128
    assert P(ids, end=None) == 0


def test_gdn_masks(expect_error):
    from models.demos.blackhole.qwen36.tt.column_prefill import gdn_masks_torch

    bg, sel = gdn_masks_torch(128, 100)
    assert tuple(bg.shape) == (1, 128, 1) and bg.sum() == 100 and bg[0, 99, 0] == 1 and bg[0, 100, 0] == 0
    assert tuple(sel.shape) == (1, 3, 128)
    assert [int(sel[0, j].argmax()) for j in range(3)] == [97, 98, 99] and sel.sum() == 3
    with expect_error(AssertionError, r"\(3, 2, 128\)"):
        gdn_masks_torch(128, 2)  # the resumed row needs K - 1 real rows


def test_row_table():
    """The slot's blocks up to the last real one, then the trash block; the chunk table is the tail's blocks."""
    from models.demos.blackhole.qwen36.tt.runners.runtime import TtQwen35PupPrefillRuntime

    rt = object.__new__(TtQwen35PupPrefillRuntime)
    rt.block, rt.blocks_per_slot, rt.trash = 64, 64, 64
    rt.buf_blocks = -(-(64 + 3584 // 64) // 32) * 32
    assert rt.buf_blocks == 128 and TtQwen35PupPrefillRuntime.paged_cache_blocks(DEFAULT_CONFIG) == 96
    full, chunk = rt._row_table(P=640, n=1000, Tb=1024)  # tail [640, 1640): blocks 10..25 real
    assert tuple(full.shape) == (1, 128)
    assert full[0, :26].tolist() == list(range(26)) and (full[0, 26:] == 64).all()
    assert chunk.tolist() == [list(range(10, 26))]
    _, chunk = rt._row_table(P=0, n=100, Tb=384)  # two real blocks, four padded
    assert chunk[0].tolist() == [0, 1, 64, 64, 64, 64]


# --- GDN Snapshot: the decode ring's form (tt-blaze blaze_models/qwen35_9b/cache_migration.py) -----------------


def test_ring_form_geometry():
    """The ring runs one q / k head per value head: a KDA state of 32 heads, 192 conv chunks a layer, window
    lcm(128, 192) * 32 = 12288 with strides 96 / 64, the numbers the ring's table publishes."""
    assert R.recurrent_shape == (1, 8, 128, 128) and R.convolution_width == 3 * 1024
    assert R.recurrent_segments_per_layer == 128 and R.convolution_segments_per_layer == 192
    assert R.recurrent_shards_per_layer == 32 and R.convolution_shards_per_layer == 48
    assert kda_window(R) == 12288
    assert kda_chunk_n_tokens(R, "kda_recurrent") == 96 and kda_chunk_n_tokens(R, "kda_convolution") == 64
    assert kda_segment_bytes(R, "kda_recurrent") == 16384 and kda_segment_bytes(R, "kda_convolution") == 384
    # ring numbering: conv segment (branch * 32 + g) * 2 + half, g = 8c + h, in every branch
    for branch in range(3):
        for c in range(4):
            for h in range(8):
                for half in range(2):
                    assert R.convolution_segment(branch, c, h, half) == (branch * 32 + 8 * c + h) * 2 + half


def _native_rows(hf, c):
    """Chip c's native conv row: [q heads 4c.. 4c+3 | k heads 4c.. | v heads 8c.. 8c+7] of HF's [q | k | v]."""
    parts = []
    for base, n in ((0, 4), (HK, 4), (2 * HK, 8)):
        a = (base + c * n) * D
        parts.append(hf[:, a : a + n * D])
    return torch.cat(parts, dim=1)


def test_ring_form_conv_segments_hold_the_key_head_of_each_value_head():
    """Native [3, 2048] rows per chip -> ring-form slab -> segments: q / k of value head g = HF key head g // 2."""
    hf = torch.randn(3, (2 * HK + HV) * D).to(torch.bfloat16)
    segments = {}
    for c in range(4):
        slab = gs.native_convolution_to_slab_rows(_native_rows(hf, c), R)
        assert tuple(slab.shape) == (48, 192)
        for branch in range(3):
            for h in range(8):
                for half in range(2):
                    raw = slab[R.convolution_stored_page(branch, h, half)].contiguous().view(torch.int16)
                    seg = R.convolution_segment(branch, c, h, half)
                    segments[seg] = convolution_segment_to_torch(raw.numpy().tobytes(), R)
    assert len(segments) == 192
    for seg, rect in segments.items():
        branch, c, h, half = R.decompose_convolution(seg)
        g = 8 * c + h
        src_head = (branch * HK + g // 2) if branch < 2 else (2 * HK + g)
        a = src_head * D + half * 64
        assert torch.equal(rect, hf[:, a : a + 64]), (branch, g, half)
    out = gs.per_value_head_to_native(assemble_convolution(segments, R), R, HK)
    assert torch.equal(out, hf)
    st = gs.hf_conv_state(out)
    assert tuple(st.shape) == (8192, 4) and torch.equal(st[:, 3], hf[2]) and not st[:, 0].any()


def test_k_interleaved_order_is_the_ring_head_perm():
    """The published K is in the ring's interleaved-pair RoPE order: ring dim 2j = HF dim j, 2j + 1 = HF dim 32 + j
    for j < 32, the rest unchanged (tt-blaze ``blaze.weights.qwen35_9b.rope.head_perm``)."""
    perm = kv_table.interleaved_k_perm()
    assert perm[:6].tolist() == [0, 32, 1, 33, 2, 34] and perm[62:66].tolist() == [31, 63, 64, 65]
    assert perm[64:].tolist() == list(range(64, 256))
    k = torch.randn(2, 3, 256)
    assert torch.equal(kv_table.rotate_half_to_interleaved_host(k), k[..., perm])


# --- KV chunk address table: the prefill <-> decode contract ------------------------------------------------------


class _Rec:
    """A stand-in for ttnn.experimental.disaggregation recording the table (the KDA walk reads ttnn's own)."""

    KvChunkTensorType = ttnn.experimental.disaggregation.KvChunkTensorType

    class KvChunkAddressTableConfig:
        tensor_type = ttnn.experimental.disaggregation.KvChunkTensorType.Kv

    class KvCacheLocation:
        pass

    class KvChunkAddressTable:
        def __init__(self, configs):
            self.configs, self.groups, self.entries, self.hosts = configs, [], {}, {}

        def add_device_group(self, members):
            self.groups.append(list(members))
            return len(self.groups) - 1

        def set_fabric_node_host(self, fid, host_name):
            self.hosts[(fid.mesh_id, fid.chip_id)] = host_name

        def set(self, layer, position, slot, loc, config_id):
            key = (config_id, layer, position, slot)
            assert key not in self.entries, f"duplicate entry {key}"
            self.entries[key] = (loc.noc_addr, loc.size_bytes, loc.device_group_index)


@pytest.fixture(autouse=True)
def _fake_location(monkeypatch):
    """The KDA walk builds ttnn's KvCacheLocation, whose group index must be a real table's (as KDA's own test)."""
    monkeypatch.setattr(
        ttnn.experimental.disaggregation,
        "KvCacheLocation",
        lambda: types.SimpleNamespace(noc_addr=None, size_bytes=None, device_group_index=None),
    )


def _fid(chip):
    return types.SimpleNamespace(mesh_id=0, chip_id=chip)


ATTN = tuple(range(3, 32, 4))
GDN = tuple(i for i in range(32) if i not in ATTN)
BASES = {"k": 1 << 20, "v": 2 << 20, "gdn_recurrent": 3 << 20, "gdn_convolution": 4 << 20}
COUNTS = {"k": 8, "v": 8, "gdn_recurrent": 24, "gdn_convolution": 24}


def _build(num_users=2, max_seq_len=256):
    fnids = [[_fid(c) for c in range(4)]]
    layouts = [
        [dict(first_layer=0, count=COUNTS[k], base_addr=BASES[k], num_banks=8, host_tag=0x1B, fnids=fnids)]
        for k in kv_table.KINDS
    ]
    return kv_table.build_table(
        stage_layouts=layouts,
        num_users=num_users,
        max_seq_len=max_seq_len,
        head_dim=256,
        num_kv_heads=4,
        attn_layer_ids=ATTN,
        gdn_layer_ids=GDN,
        num_model_layers=32,
        geometry=R,
        disagg=_Rec,
    )


def test_table_configs_are_the_decode_contract():
    """Exactly configs 00..09 (decode publishes the same set; one published on one side only fails the migration):
    00-03 K and 04-07 V by KV head (Kv, 32-token chunks, 8704 B), 08 GDN recurrent (Snapshot, stride 96, 16384 B),
    09 GDN conv (Snapshot, stride 64, 384 B), one 12288-position window."""
    t = _build()
    assert sorted(t.configs) == [f"{i:02d}" for i in range(10)]
    kinds = ttnn.experimental.disaggregation.KvChunkTensorType
    for i in range(8):
        cfg = t.configs[f"{i:02d}"]
        assert (cfg.tensor_type, cfg.chunk_n_tokens, cfg.chunk_size_bytes, cfg.max_sequence_length) == (
            kinds.Kv,
            32,
            8704,
            256,
        )
    expect = {"08": (96, 16384), "09": (64, 384)}
    for name, (stride, size) in expect.items():
        cfg = t.configs[name]
        assert (cfg.tensor_type, cfg.chunk_n_tokens, cfg.chunk_size_bytes, cfg.max_sequence_length) == (
            kinds.Snapshot,
            stride,
            size,
            12288,
        )
    for cfg in t.configs.values():
        assert cfg.num_layers == 32 and cfg.num_slots == 2
    assert {k[0] for k in t.entries} == set(range(10))
    assert set(t.hosts.values()) == {"host-0000001b"}  # the gathered layout's host tag, as every other model


def test_no_slot_record_config():
    """Config 10 (the per-slot M-RoPE offset / presence penalty record) is gone: tt-d-gen writes those on decode's
    pages (request.rope_offset / request.presence_penalty)."""
    assert kv_table.KINDS == ("k", "v", "gdn_recurrent", "gdn_convolution")
    assert [s[1] for s in kv_table.config_specs(4)] == ["k"] * 4 + ["v"] * 4 + ["gdn_recurrent", "gdn_convolution"]
    for name in ("SLOT_WINDOW", "SLOT_PAGE_BYTES", "slot_record", "write_slot_params", "mrope_delta"):
        assert not hasattr(kv_table, name), name
    assert "slot_params" not in {f.name for f in kv_table.PupKvCaches.__dataclass_fields__.values()}


def test_table_refuses_what_decode_does_not_publish(expect_error):
    fnids = [[_fid(c) for c in range(4)]]
    five = [[dict(first_layer=0, count=8, base_addr=1, num_banks=8, host_tag=0x1B, fnids=fnids)]] * 5
    with expect_error(AssertionError, "one layout per kind"):
        kv_table.build_table(
            stage_layouts=five,
            num_users=1,
            max_seq_len=256,
            head_dim=256,
            num_kv_heads=4,
            attn_layer_ids=ATTN,
            gdn_layer_ids=GDN,
            num_model_layers=32,
            geometry=R,
            disagg=_Rec,
        )


def test_table_kv_addresses_follow_the_nd_round_robin():
    t = _build()
    # v (config 4 + head), slot 1, attention layer 11 (attention position 2), position 64 (chunk 2 of 8)
    head = 3
    shard = (1 * 8 + 2) * (256 // 32) + 2
    addr, size, grp = t.entries[(4 + head, 11, 64, 1)]
    assert size == 8704 and addr == ((shard % 8) << 32) | (BASES["v"] + (shard // 8) * 8704)
    assert [f.chip_id for f in t.groups[grp]] == [head]
    # attention configs publish attention layers only, every position of every slot
    assert {k[1] for k in t.entries if k[0] < 8} == set(ATTN)
    assert sum(1 for k in t.entries if k[0] == 0) == 2 * 8 * 8


def test_table_gdn_addresses():
    t = _build()
    c, h, band = 2, 3, 1
    seg = R.recurrent_segment(c, h, band)
    gdn_pos = 5  # layer GDN[5]
    s = R.recurrent_local_shard(1 * 24 + gdn_pos, h, band)
    addr, size, grp = t.entries[(8, GDN[gdn_pos], seg * 96, 1)]
    assert size == 16384 and addr == ((s % 8) << 32) | (BASES["gdn_recurrent"] + (s // 8) * 16384)
    assert [f.chip_id for f in t.groups[grp]] == [c]
    branch, half = 0, 1  # a q head: one per value head in the ring's form (48 shards a layer per chip)
    seg = R.convolution_segment(branch, c, h, half)
    s = R.convolution_local_shard(0 * 24 + 0, branch, h, half)
    addr, size, grp = t.entries[(9, GDN[0], seg * 64, 0)]
    assert size == 384 and addr == ((s % 8) << 32) | (BASES["gdn_convolution"] + (s // 8) * 384)
    assert [f.chip_id for f in t.groups[grp]] == [c]
    # one full window per (layer, slot): 128 recurrent and 192 conv segments, every position < 12288
    for cid, n in ((8, 128), (9, 192)):
        pos = [k[2] for k in t.entries if k[0] == cid and k[1] == GDN[3] and k[3] == 1]
        assert len(pos) == n and max(pos) < 12288
    assert {k[1] for k in t.entries if k[0] in (8, 9)} == set(GDN)


def test_cache_kind_and_position_range():
    from models.demos.blackhole.qwen36.tt.runners.adapter import Qwen35PupPrefillAdapter, gdn_geometry, layer_ids

    a = Qwen35PupPrefillAdapter()
    assert [a.cache_kind(i) for i in range(11)] == ["kv"] * 8 + ["gdn_recurrent", "gdn_convolution", "other"]
    assert a.layer_position_range(3, 900) == (0, 900)
    assert a.layer_position_range(0, 900) == (0, 12288)  # the ring form's window
    assert gdn_geometry() == R
    cfg = types.SimpleNamespace(linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128)
    assert gdn_geometry(cfg, (1, 4)) == R
    attn, gdn = layer_ids(32, ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 8)
    assert attn == ATTN and gdn == GDN
    assert layer_ids(32) == (ATTN, GDN)


def test_adapter_registered_with_its_mesh_needs():
    from models.demos.blackhole.qwen36.tt.runners.adapter import Qwen35PupPrefillAdapter
    from models.demos.common.prefill.adapter import ADAPTER_PATHS, PrefillModelAdapter

    assert ADAPTER_PATHS["qwen35_9b_pup"].endswith("runners.adapter:Qwen35PupPrefillAdapter")
    assert PrefillModelAdapter.trace_region_size == 0  # other models: no region unless PREFILL_USE_TRACE=1
    a = Qwen35PupPrefillAdapter
    assert a.trace_region_size > 0 and a.l1_small_size > 0 and a.supports_media


# --- MTP level 1: the MTP layer as model layer 32 ------------------------------------------------------------------


def test_config_mtp_levels(expect_error):
    assert DEFAULT_CONFIG.mtp_levels == 0
    assert DEFAULT_CONFIG.with_serving(mtp_levels="1").mtp_levels == 1
    with expect_error(ValueError, "level 1 at most"):
        DEFAULT_CONFIG.with_serving(mtp_levels=2)


def test_mtp_row_ids_and_positions():
    """The MTP row is model layer 32 (after the trunk, as decode's kv_migration_spec numbers it), a K / V row of the
    attention configs; it migrates the tokens, like attention."""
    from models.demos.blackhole.qwen36.tt.runners.adapter import Qwen35PupPrefillAdapter, layer_ids

    assert layer_ids(32, mtp_levels=1) == (ATTN + (32,), GDN)
    assert Qwen35PupPrefillAdapter().layer_position_range(32, 700) == (0, 700)
    a = Qwen35PupPrefillAdapter
    assert a.supports_mtp and a.supports_media_mtp


def _params(**kw):
    from models.demos.common.prefill.adapter import PrefillRunParams

    base = dict(
        mesh_shape=(1, 4),
        num_layers=32,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=True,
        max_seq_len=4096,
        chunk_size=4096,
        num_users=1,
        capacity_factor=1,
        num_links=1,
        gate_mode_name="DEVICE_FP32",
        kv_only_last_layer=False,
        weight_cache_path=None,
    )
    return PrefillRunParams(**{**base, **kw})


def test_adapter_takes_the_mtp_level_from_the_runner(expect_error):
    from models.demos.blackhole.qwen36.tt.runners.adapter import Qwen35PupPrefillAdapter

    a = Qwen35PupPrefillAdapter()
    assert a._serving_config(_params()).mtp_levels == 0
    assert a._serving_config(_params(mtp_levels=1)).mtp_levels == 1
    assert a._serving_config(_params(mtp_levels=1, mtp_decode_levels=1)).mtp_levels == 1
    with expect_error(ValueError, "DECODE_LEVELS"):
        a._serving_config(_params(mtp_levels=1, mtp_decode_levels=3))
    with expect_error(ValueError, "level 1 at most"):
        a._serving_config(_params(mtp_levels=2))


@pytest.mark.parametrize("mtp_levels", [0, 1])
def test_layer_acks_count_the_mtp_row(mtp_levels):
    """The runner's per-chunk completion count (published in the ring header, the d-gen engine retires a chunk on
    it) covers the MTP row the last layer group acks as layer 32."""
    from models.demos.blackhole.qwen36.tt.runners.runtime import TtQwen35PupPrefillRuntime
    from models.demos.common.prefill.runners.layer_completion_layout import layer_completion_layout

    rt = object.__new__(TtQwen35PupPrefillRuntime)
    rt.mtp_levels = mtp_levels
    extra = rt.layer_ack_layers(0, 0)[0]
    layout = layer_completion_layout([(0, 32)], 0, extra_layers=extra)
    assert layout.completions_per_chunk == layout.rank_record_count == 32 + mtp_levels


def test_table_with_the_mtp_row():
    """MTP level 1: every config declares 33 layers; row 32 sits in the K / V configs at the attention layers' layout
    (the 9th K / V row of a slot), and in no GDN config."""
    fnids = [[_fid(c) for c in range(4)]]
    counts = {**COUNTS, "k": 9, "v": 9}
    layouts = [
        [dict(first_layer=0, count=counts[k], base_addr=BASES[k], num_banks=8, host_tag=0x1B, fnids=fnids)]
        for k in kv_table.KINDS
    ]
    t = kv_table.build_table(
        stage_layouts=layouts,
        num_users=2,
        max_seq_len=256,
        head_dim=256,
        num_kv_heads=4,
        attn_layer_ids=ATTN + (32,),
        gdn_layer_ids=GDN,
        num_model_layers=33,
        geometry=R,
        disagg=_Rec,
    )
    assert sorted(t.configs) == [f"{i:02d}" for i in range(10)]
    assert all(cfg.num_layers == 33 for cfg in t.configs.values())
    assert {k[1] for k in t.entries if k[0] < 8} == set(ATTN) | {32}
    assert {k[1] for k in t.entries if k[0] in (8, 9)} == set(GDN)
    head, slot, pos = 1, 1, 96
    shard = (slot * 9 + 8) * (256 // 32) + pos // 32  # the slot's 9th K row
    addr, size, grp = t.entries[(head, 32, pos, slot)]
    assert size == 8704 and addr == ((shard % 8) << 32) | (BASES["k"] + (shard // 8) * 8704)
    assert [f.chip_id for f in t.groups[grp]] == [head]
    assert sum(1 for k in t.entries if k[0] == 0 and k[1] == 32) == 2 * 8  # every chunk of both slots


def test_mtp_token_row(expect_error):
    """Row i of [P, P + n) takes prompt[P + i + 1]; the row at the cut takes the lookahead; padded rows 0."""
    from models.demos.blackhole.qwen36.tt.runners.runtime import mtp_token_row

    ids = torch.arange(100, 110, dtype=torch.int32).reshape(1, 10)  # a prefill of [0, 10)
    row = mtp_token_row(ids, 7, 4, 6, 8)  # the tail [4, 10) on an 8-row bucket
    assert row.tolist() == [[105, 106, 107, 108, 109, 7, 0, 0]]
    row = mtp_token_row(ids, None, 0, 4, 4)  # the snapshot [0, 4): every token is in the prompt
    assert row.tolist() == [[101, 102, 103, 104]]
    with expect_error(ValueError, "lookahead"):
        mtp_token_row(ids, None, 4, 6, 8)


def test_lookahead_token_from_the_mtp_tail():
    from models.demos.blackhole.qwen36.tt.runners.runtime import MTP_PAD_TOKEN_ID, lookahead_token

    tail = torch.full((1, 1, 32), MTP_PAD_TOKEN_ID, dtype=torch.int64)
    assert lookahead_token(tail) is None and lookahead_token(None) is None
    tail[0, 0, 0] = 248046
    assert lookahead_token(tail) == 248046
    assert lookahead_token(tail.to(torch.int32)) == 248046  # the socket's int32 view of uint32 ids
    assert lookahead_token(torch.full((1, 32), -1, dtype=torch.int32)) is None  # PAD as int32


def test_load_mtp_weights(tmp_path, expect_error):
    safetensors = pytest.importorskip("safetensors.torch")
    from models.demos.blackhole.qwen36.tt.runners.adapter import load_mtp_weights

    f = tmp_path / "mtp.safetensors"
    safetensors.save_file(
        {"mtp.fc.weight": torch.zeros(4, 8), "mtp.layers.0.self_attn.k_proj.weight": torch.zeros(2, 4)}, str(f)
    )
    assert set(load_mtp_weights(str(f))) == {"mtp.fc.weight", "mtp.layers.0.self_attn.k_proj.weight"}
    with expect_error(ValueError, "PREFILL_MTP_WEIGHTS"):
        load_mtp_weights("")
    safetensors.save_file({"mtp.norm.weight": torch.zeros(4)}, str(f))
    with expect_error(ValueError, "no MTP layer"):
        load_mtp_weights(str(f))


def test_mtp_k_reference_is_the_mtp_layer():
    """pup_mtp_ref's K (HF modules) equals an independent spelling of the MTP layer on a tiny random Qwen3.5: x_i =
    fc([enorm(embed(t_{i+1})), hnorm(final_norm(h_i))]), K = rope_64(k_norm(k_proj(input_layernorm(x)))) at i."""
    pytest.importorskip("transformers.models.qwen3_5")
    from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    from models.demos.blackhole.qwen36.tests.dgen.pup_mtp_ref import mtp_k_reference

    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
    )
    model = Qwen3_5ForCausalLM(cfg).float().eval()
    d = cfg.hidden_size
    layer = model.model.layers[3]
    sd = {"mtp.fc.weight": torch.randn(d, 2 * d) / d**0.5}
    for key in ("pre_fc_norm_embedding", "pre_fc_norm_hidden"):
        sd[f"mtp.{key}.weight"] = torch.randn(d) * 0.1
    for k, v in layer.state_dict().items():
        sd[f"mtp.layers.0.{k}"] = torch.randn_like(v) * 0.1
    ids = torch.randint(0, cfg.vocab_size, (1, 12))
    positions = [0, 5, 11]
    k = mtp_k_reference(model, sd, ids, 7, positions)

    def rms(x, w, eps=cfg.rms_norm_eps):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1 + w)

    with torch.no_grad():
        h = model.model(input_ids=ids).last_hidden_state[0]
        toks = torch.cat([ids[0, 1:], torch.tensor([7])])
        x = (
            torch.cat(
                [
                    rms(model.model.embed_tokens(toks), sd["mtp.pre_fc_norm_embedding.weight"]),
                    rms(h, sd["mtp.pre_fc_norm_hidden.weight"]),
                ],
                -1,
            )
            @ sd["mtp.fc.weight"].T
        )
        xn = rms(x, sd["mtp.layers.0.input_layernorm.weight"])
        kk = (xn @ sd["mtp.layers.0.self_attn.k_proj.weight"].T).view(12, 1, 64)
        kk = rms(kk, sd["mtp.layers.0.self_attn.k_norm.weight"])
        rot = int(64 * cfg.partial_rotary_factor)
        theta = cfg.rope_parameters["rope_theta"]
        inv = 1.0 / theta ** (torch.arange(0, rot, 2).float() / rot)
        ang = torch.arange(12).float()[:, None] * inv[None]
        cos, sin = torch.cat([ang.cos()] * 2, -1)[:, None], torch.cat([ang.sin()] * 2, -1)[:, None]
        r = kk[..., :rot]
        r_half = torch.cat([-r[..., rot // 2 :], r[..., : rot // 2]], -1)
        want = torch.cat([r * cos + r_half * sin, kk[..., rot:]], -1).transpose(0, 1)[:, positions]
    torch.testing.assert_close(k, want, rtol=1e-4, atol=1e-4)


# --- media from stored values -------------------------------------------------------------------------------------

IMG = 248056


def _value(n, grid, seed=0):
    rows = np.random.default_rng(seed).integers(0, 1 << 16, size=(n, 64), dtype=np.uint16)
    return rows, pm.stored_value(rows, grid)


def _ref(chunk, s, e, key):
    return types.SimpleNamespace(chunk_index=chunk, start_pos=s, end_pos=e, media_key=key)


def test_media_one_batched_read_rows_and_grids_in_place():
    r1, v1 = _value(64, (1, 16, 16), 1)
    r2, v2 = _value(16, (1, 8, 8), 2)
    reader = pm.DictEmbeddingReader({b"a" * 32: v1, b"b" * 32: v2})
    ids = [7] * 10 + [IMG] * 64 + [7] * 3 + [IMG] * 16 + [7] * 5
    refs = pm.check_refs([_ref(0, 77, 93, b"b" * 32), _ref(0, 10, 74, b"a" * 32)], 0, len(ids), ids, IMG)
    assert [int(r.start_pos) for r in refs] == [10, 77]
    out = pm.fetch_values(reader, refs)
    assert reader.fetches == 1
    assert [h.grid_thw for h, _ in out] == [(1, 16, 16), (1, 8, 8)]
    assert np.array_equal(out[0][1], r1) and np.array_equal(out[1][1], r2)


def test_media_refs_of_a_chunk():
    from models.demos.common.prefill.prefill_chunk import MediaRef

    refs = [MediaRef(0, 0, 4, b"x" * 32), MediaRef(1, 4, 8, b"y" * 32), MediaRef(1, 9, 12, b"z" * 32)]
    assert [r.media_key[:1] for r in pm.refs_in_chunk(refs, 1)] == [b"y", b"z"]
    assert pm.refs_in_chunk(None) == []


@pytest.mark.parametrize(
    "ref, why",
    [
        (_ref(0, 60, 130, b"a" * 32), "not inside the chunk"),  # straddles the chunk end
        (_ref(0, 0, 64, b"a" * 32), "not a run of image tokens"),
    ],
)
def test_media_refused(ref, why, expect_error):
    ids = [7] * 10 + [IMG] * 64 + [7] * 26
    with expect_error(pm.MediaSpanError, why):
        pm.check_refs([ref], 0, 100, ids, IMG)


def test_media_wrong_size_or_missing(expect_error):
    _, v = _value(64, (1, 16, 16))
    reader = pm.DictEmbeddingReader({b"a" * 32: v})
    with expect_error(pm.MediaSpanError, "stored 64 rows for a span of 32"):
        pm.fetch_values(reader, [_ref(0, 10, 42, b"a" * 32)])
    with expect_error(pm.MediaSpanError, "Missing"):  # the store's per-request error, not a crash
        pm.fetch_values(reader, [_ref(0, 10, 74, b"c" * 32)])


class _DownReader:
    """A store whose whole batch fails (Mooncake down)."""

    def fetch_batch(self, requests):
        from models.common.multimedia_store.reader import StoreUnavailable

        raise StoreUnavailable("store down")


_IDS = [7] * 10 + [IMG] * 64 + [7] * 26


@pytest.mark.parametrize(
    "reader, ref, why",
    [
        ("dict", _ref(0, 10, 74, b"c" * 32), "Missing"),  # not in the store
        ("dict", _ref(0, 60, 130, b"a" * 32), "not inside the chunk"),
        ("short", _ref(0, 10, 74, b"a" * 32), "stored 32 rows for a span of 64"),
        ("down", _ref(0, 10, 74, b"a" * 32), "store down"),
        (None, _ref(0, 10, 74, b"a" * 32), "no embedding store reader"),
    ],
)
def test_chunk_media_fails_the_request_not_the_worker(reader, ref, why, expect_error):
    """A ref the runtime cannot serve comes back as the request's error (the runtime reports it through
    sink.chunk_failed and runs the request text only); with no sink to report it on, it is raised as before."""
    _, v64 = _value(64, (1, 16, 16))
    _, v32 = _value(32, (1, 8, 16))
    reader = {
        "dict": pm.DictEmbeddingReader({b"a" * 32: v64}),
        "short": pm.DictEmbeddingReader({b"a" * 32: v32}),
        "down": _DownReader(),
        None: None,
    }[reader]
    refs, values, err = pm.chunk_media(reader, [ref], 0, 100, _IDS, IMG, can_fail=True)
    assert refs == [] and values == [] and err is not None and why in str(err)
    from models.common.multimedia_store.reader import StoreUnavailable

    with expect_error((pm.MediaSpanError, StoreUnavailable), why):
        pm.chunk_media(reader, [ref], 0, 100, _IDS, IMG, can_fail=False)


def test_chunk_media_serves_good_refs():
    rows, v = _value(64, (1, 16, 16))
    reader = pm.DictEmbeddingReader({b"a" * 32: v})
    refs, values, err = pm.chunk_media(reader, [_ref(0, 10, 74, b"a" * 32)], 0, 100, _IDS, IMG, can_fail=True)
    assert err is None and len(refs) == 1 and np.array_equal(values[0][1], rows)
    assert pm.chunk_media(None, [], 0, 100, _IDS, IMG, can_fail=False) == ([], [], None)


def test_runtime_fails_a_media_request_before_its_first_ack_and_acks_every_layer():
    """prefill_chunk with an unservable image: chunk_failed first, then every layer group's ack; the request runs
    text only (no image rows, no grid) and the worker keeps serving."""
    from models.demos.blackhole.qwen36.tt.runners.runtime import TtQwen35PupPrefillRuntime

    events = []

    class Sink:
        def chunk_failed(self, slot_id, pos_start, pos_end):
            events.append(("failed", slot_id, pos_start, pos_end))

        def layers_completed(self, l0, l1, slot_id, pos_start, pos_end):
            events.append(("layers", l0, l1))

    staged = {}
    rt = object.__new__(TtQwen35PupPrefillRuntime)
    ids = torch.tensor([_IDS], dtype=torch.int32)
    rt.__dict__.update(
        mtp=None,
        _captured=True,
        _sink=Sink(),
        media_reader=pm.DictEmbeddingReader({}),
        image_token=IMG,
        prefix_end_token=None,
        prefix_align=128,
        prefix_max=0,
        _prefixes=[],
        _slot_prefix=None,
        _init_prefix=0,
        buckets_rows=[128],
        stats=dict(snapshots=0, restores=0, hits=0, misses=0, media_failures=0),
        last_timing={},
    )
    bucket = types.SimpleNamespace(Tb=128)
    rt._ids_for = lambda input_tensor, n: ids[:, :n]
    rt._bucket_for = lambda n: bucket
    rt._build_rope = lambda ids_, grid: staged.update(grid=grid)

    def stage(b, tail, *, P, n, vis, mtp_row):
        staged["vis"] = vis
        return []

    def run(b, slot_id, s, e, report):
        events.append(("layers", 0, 33))

    rt._stage, rt._run = stage, run
    assert (
        rt.prefill_chunk(None, None, slot_id=0, actual_start=0, actual_end=100, media_refs=[_ref(0, 10, 74, b"c" * 32)])
        is None
    )
    assert events == [("failed", 0, 0, 100), ("layers", 0, 33)]
    assert staged == {"grid": None, "vis": None} and rt.stats["media_failures"] == 1


def test_mrope_positions_match_hf_get_rope_index():
    """The runtime's M-RoPE (``rope.build_request_rope`` -> ``rope_tp.get_rope_index``) gives HF Qwen3.5's 3-D
    (t, h, w) positions and decode delta on a prompt with two images of different grids, text between and after."""
    pytest.importorskip("transformers.models.qwen3_5")
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    from models.demos.blackhole.qwen36.tt.attention.rope_tp import get_rope_index

    img, merge = 151655, 2
    grid = torch.tensor([[1, 4, 6], [1, 8, 4]])
    n_img = [int(t * h * w) // merge**2 for t, h, w in grid.tolist()]
    ids = torch.tensor([[5] * 7 + [img] * n_img[0] + [6] * 3 + [img] * n_img[1] + [7] * 9])
    mm = (ids == img).long()

    class HfSelf:
        config = types.SimpleNamespace(vision_config=types.SimpleNamespace(spatial_merge_size=merge))
        get_vision_position_ids = M.Qwen3_5Model.get_vision_position_ids

    want_pos, want_delta = M.Qwen3_5Model.get_rope_index(HfSelf(), ids, mm, image_grid_thw=grid)
    pos, delta = get_rope_index(ids, mm, image_grid_thw=grid, spatial_merge_size=merge)
    assert torch.equal(pos, want_pos)
    assert torch.equal(delta.reshape(-1), want_delta.reshape(-1))
    # image rows really are 2-D (h, w differ inside an image), the text after resumes at max + 1
    first = slice(7, 7 + n_img[0])
    assert len(set(pos[1, 0, first].tolist())) == 2 and len(set(pos[2, 0, first].tolist())) == 3


# --- GDN recurrent dtype, checkpoint path ---------------------------------------------------------------------------


def test_published_and_snapshot_recurrent_state_is_the_contracts_fp32(monkeypatch):
    """export_layer (the Snapshot slab) and the runtime's prefix snapshot take the recurrent state through one rule:
    fp32 (KDA_RECURRENT_DTYPE) whatever the GDN scratch holds (bf16 under QWEN35_GDN_STATE_BF16=1)."""
    from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import KDA_RECURRENT_DTYPE

    assert KDA_RECURRENT_DTYPE == ttnn.float32
    casts, copies, freed = [], [], []

    def typecast(t, dtype):
        casts.append((t.name, dtype))
        return types.SimpleNamespace(name=t.name + "_fp32", dtype=dtype)

    monkeypatch.setattr(ttnn, "typecast", typecast)
    monkeypatch.setattr(ttnn, "deallocate", lambda t: freed.append(t.name))
    monkeypatch.setattr(
        ttnn.experimental.quasar.kda,
        "indexed_entry_copy",
        lambda src, dst, slot, index_scale, index_offset: copies.append((dst, src.name, src.dtype, index_offset)),
    )
    monkeypatch.setattr(gs, "conv_rows_to_slab_rows", lambda rows, g: types.SimpleNamespace(name="rows", dtype=None))
    states = types.SimpleNamespace(
        layer_position=lambda li: 5, recurrent="REC", convolution="CONV", num_layers=24, geometry=R
    )
    fp32 = types.SimpleNamespace(name="s32", dtype=ttnn.float32)
    bf16 = types.SimpleNamespace(name="s16", dtype=ttnn.bfloat16)
    assert gs.recurrent_in_contract_dtype(fp32) is fp32 and casts == []
    gs.export_layer(states, fp32, None, "slot", 6)
    gs.export_layer(states, bf16, None, "slot", 6)
    recs = [c for c in copies if c[0] == "REC"]
    assert recs == [("REC", "s32", ttnn.float32, 5), ("REC", "s16_fp32", ttnn.float32, 5)]
    assert casts == [("s16", ttnn.float32)] and "s16_fp32" in freed and "s32" not in freed


def test_descriptor_model_id_is_the_checkpoint_the_weights_load_from(monkeypatch):
    """One source: PREFILL_HF_MODEL, else HF_MODEL, else the PUP snapshot, for the HF config / weights / tokenizer
    and for the runner's descriptor ``model.id`` (``ADAPTER.hf_model_path``)."""
    import transformers

    from models.demos.blackhole.qwen36.tt.runners.adapter import Qwen35PupPrefillAdapter

    a = Qwen35PupPrefillAdapter()
    monkeypatch.delenv("PREFILL_HF_MODEL", raising=False)
    monkeypatch.delenv("HF_MODEL", raising=False)
    assert a.hf_model_path == a.hf_model_default
    monkeypatch.setenv("HF_MODEL", "/ckpt/hf")
    assert a.hf_model_path == "/ckpt/hf"
    loaded = []

    def from_pretrained(path, *args, **kwargs):
        loaded.append(path)
        return types.SimpleNamespace()

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", from_pretrained)
    a.load_hf_config()
    assert loaded == ["/ckpt/hf"]
    monkeypatch.setenv("PREFILL_HF_MODEL", "/ckpt/prefill")
    a.load_hf_config()
    assert loaded[-1] == a.hf_model_path == "/ckpt/prefill"
