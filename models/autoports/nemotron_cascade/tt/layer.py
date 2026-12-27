# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Cascade TP4 fused block descriptor and checkpoint access."""

import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

import ttnn

from .attention import key_bits, projection_mode, pv_defines, pv_mode, qk_clip, query_bits, round_query

KERNELS = Path(__file__).parent / "kernels"


class Weights:
    def __init__(self, path=None):
        if path is None:
            path = os.environ.get("CASCADE_CHECKPOINT")
        if not path:
            path = (
                Path(os.environ["TT_METAL_HOME"]).parent
                / "hf/hub/models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B"
                / "snapshots/382ac0c782af4bf77e1648df08cbfd219b99dcf1"
            )
        self.path = Path(path)
        self.index = json.loads((self.path / "model.safetensors.index.json").read_text())["weight_map"]
        self.files = {s: safe_open(self.path / s, framework="pt") for s in set(self.index.values())}

    def __getitem__(self, key):
        return self.files[self.index[key]].get_tensor(key)

    def layer(self, index):
        prefix = f"backbone.layers.{index}."
        return self[prefix + "norm.weight"], {
            k[len(prefix) + 6 :]: self[k] for k in self.index if k.startswith(prefix + "mixer.")
        }


def upload(mesh, x, shard=False, *, dtype=ttnn.bfloat16):
    mapper = ttnn.ShardTensorToMesh(mesh, dim=0) if shard else ttnn.ReplicateTensorToMesh(mesh)
    if dtype == ttnn.bfloat8_b:
        x = x.float()
    host = ttnn.from_torch(x.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
    return ttnn.to_device(host, mesh)


def run(
    mesh,
    batch,
    mode,
    width,
    x,
    gamma,
    up,
    down,
    output,
    metadata=None,
    pages=None,
    aux=(),
    extra_cbs=None,
    modes=None,
    collective=None,
    site=0,
    ids=None,
    timing=None,
    embeddings=None,
    folded=None,
    prompt_up=None,
    prompt_down=None,
    dense_index=None,
    prompt_expert=None,
    route_union=False,
    union_wave=None,
    trim_union=None,
    union_gate=None,
    union_publish=0,
    wide_expert=False,
    union_shared=0,
    union_log=None,
    combined_union_log=None,
    decode_cut=None,
    omit_padding=False,
    read_noc0=True,
    prompt_groups=False,
    prompt_tp=None,
    route_pipeline=True,
    batch_router=None,
    partial_layout=0,
    whole_experts=None,
    schedule_workers=None,
    line_exchange=None,
    sparse_exchange=0,
    lookahead=False,
    local_moves=None,
    parallel_bucket=None,
    independent_rows=False,
    page_relay=0,
    retain_down=None,
    down_depth=30,
    dense_tiles=None,
    row_multicast=0,
    row_offsets=0,
    local_relay=0,
    early_scatter=0,
    peer_retire=False,
    launch_tiles=0,
    page_pack=0,
    expert_burst=12,
    page_balance=0,
    overlap_prefix=0,
    share_up=0,
    shared_tail=0,
    carry_expert=0,
    grouped_shared=0,
    pipe_gather=0,
    reader_gather=0,
    relay_packet=0,
    ring_finish=0,
    overlap_gate=None,
    buffer_wave=True,
    push_wave=True,
    pair_shared=True,
    full_columns=True,
    active_math=None,
    split=None,
    head_workers=64,
    head_depth=168,
    dual_expert=None,
    split_gate=True,
    gate_publish=0,
    packed_rank=None,
    early_collect=None,
    pair_read=None,
    compact_io=None,
    norm_group=None,
    shared_depth=48,
    shared_io=0,
    decode_ring=None,
    ablation=None,
    full_cache=False,
    routes=None,
    mamba_probe=None,
    qkv_tiles=None,
    packed_head_clients=0,
    handoff=0,
    handoff_last=False,
    logit_center=0,
    commands=None,
):
    def xy(x, y):
        c = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        return c.x + c.y * 256

    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 9))])
    sizes = [7, 1, 84, 24, min(width, 81), 32, 8, 12, 1]
    specs = {i: (n, ttnn.bfloat16) for i, n in enumerate(sizes)}
    if ids is not None:
        specs[9] = (2 if batch > 16 else 1, ttnn.bfloat16)
    if route_union:
        assert mode == "MOE"
        specs.update({17: (5, ttnn.bfloat16), 18: (1, ttnn.bfloat16), 19: (1, ttnn.float32)})
    if timing is not None:
        # Raw per-worker timing record. profile.hpp flushes one 128-byte
        # page, including the attention reader's counters at words 27–31.
        specs[36] = (1, ttnn.uint32)
    specs.update(extra_cbs or {})
    expert_relay = gate_prefetch = union_ring = 0
    paired_expert = prompt_groups and wide_expert and prompt_expert is not None
    paired_down = paired_expert and len(prompt_expert) == 4
    compact_expert = paired_expert and prompt_expert[0].dtype == ttnn.bfloat8_b
    if paired_expert:
        from .projection_planes import clipped_experts

        clip_expert = clipped_experts()
        # Stream both planes in the capacity of the old single-column
        # FIFO. No column retention between waves in this schedule.
        assert len(prompt_expert) in (2, 4) and prompt_tp is not None and ablation is None
        assert expert_burst == 12 and not carry_expert and not grouped_shared
        plane_type = ttnn.bfloat8_b if compact_expert else ttnn.bfloat16
        assert all(t.dtype == plane_type and t.shape == aux[0].shape for t in prompt_expert[:2])
        if paired_down:
            if not compact_expert:
                assert clip_expert
            assert all(t.dtype == plane_type and t.shape == aux[1].shape for t in prompt_expert[2:])
        share_up = page_pack = reader_gather = early_scatter = 0
        shared_tail &= 2
        dense_tiles = 1 if x.shape[-2] > 128 or independent_rows else 0
    if wide_expert and route_union and batch <= 16 and up.shape[-2] == 5376:
        switch = int(os.getenv("CASCADE_UNION_FULL", "7") if batch == 16 else os.getenv("CASCADE_UNION_PIPE", "2"))
        if switch in (4, 5, 6, 7) and batch == 16:
            union_ring = (1, 2, 3, 7)[switch - 4]
        elif switch in (0, 1, 2, 3):
            gate_prefetch = (0, 84, 12, 6)[switch]
        else:
            raise ValueError("Unsupported batched gate pipeline setting")
    if wide_expert and batch == 1 and up.shape[-2] == 5376:
        switch = int(os.getenv("CASCADE_GATE_PIPE", "2"))
        if switch not in (0, 1, 2, 3, 4, 5, 6):
            raise ValueError("Unsupported gate pipeline setting")
        if switch:
            assert not gate_publish and not shared_io and decode_cut is None
            gate_prefetch = (0, 84, 12, 6, 12, 12, 6)[switch]
            gate_publish = (0, 0, 0, 0, 1, 3, 3)[switch]
    if wide_expert:
        assert mode == "MOE" and x.dtype == ttnn.float32 and not ids
        assert aux[0].dtype == aux[1].dtype == ttnn.bfloat16
        if route_union and union_shared:
            # Keep the two shared slices in the fixed ascending tail,
            # avoiding another full precision window for that projection.
            union_shared = 0
            assert combined_union_log is None
            combined_union_log, union_log = union_log, None
        if prompt_groups:
            # Both halves use the same row schedule. The first low-word
            # exchange needs the second buffer until all up FMAs retire.
            assert route_pipeline and not any(
                (sparse_exchange, lookahead, launch_tiles, pipe_gather, carry_expert, grouped_shared)
            )
            expert_relay = page_relay or int(os.environ.get("CASCADE_EXPERT_RELAY", "31"))
            if expert_relay not in (0, 1, 3, 7, 15, 23, 31):
                raise ValueError("Unsupported paired expert relay schedule")
            if paired_expert:
                expert_relay &= 7
            if expert_relay < 15:
                early_scatter = reader_gather = 0
            elif x.shape[-2] > 128 or independent_rows:
                assert early_scatter == 1 and reader_gather == 3 and ring_finish == 3
                if expert_relay == 31:
                    # Consume the staged pair everywhere before overwriting it.
                    ring_finish = 2
                else:
                    early_scatter = 2
            if not (expert_relay & 4):
                page_pack = overlap_prefix = 0
            if not (expert_relay & 2):
                local_relay = ring_finish = shared_tail = 0
    if union_wave is None:
        union_wave = 2 if route_union else 0
    if trim_union is None:
        trim_union = union_wave in (2, 3)
    intermediate = batch in (2, 4, 6, 8)
    if union_wave and (batch == 16 or intermediate) and split is None and read_noc0:
        split = 4
    if union_wave:
        assert route_union and union_wave in (1, 2, 3)
        # A complete K column of up and all six down slices fit at once.
        specs[5] = (90, ttnn.bfloat16)
        specs[3] = (84, ttnn.bfloat16)
        specs[15] = (90, ttnn.bfloat16)
    if union_shared:
        assert union_shared in (1, 2, 3) and union_wave == 2 and trim_union and batch in (2, 4, 6, 8, 16)
        if compact_expert or aux[0].dtype == ttnn.bfloat8_b:
            # CB55 holds the up matrix and CB3 is dedicated to the BF16 router.
            # CB51 shares CB15's down format during the final accumulation.
            assert aux[1].dtype == ttnn.bfloat8_b and not prompt_groups
        else:
            assert aux[0].dtype == aux[1].dtype == ttnn.bfloat16
        specs[51] = (30, aux[1].dtype)
        specs[59] = (30, ttnn.bfloat16)
        # The down projection consumes five tiles per block and the
        # reader posts fifteen. Keep four such bursts outstanding while
        # preserving space for the persistent TP and sampler mailboxes.
        specs[15] = (60, ttnn.bfloat16)
        specs[6] = (2, ttnn.bfloat16)
    if mode == "MAMBA":
        # One gate and one X/B/C or dt tile per worker. Use the space for
        # the complete input projection column while RMS is in flight.
        specs[4] = (2, ttnn.bfloat16)
        # The two K bits select 12-tile bursts on the writer. Use fused
        # state products at B1. At B16 expand histories on the reader,
        # broadcast dt, relay the outputs and hold the state in full Dst.
        if mamba_probe is None:
            mamba_probe = {
                1: (1 << 3) | 1,
                2: (3 << 3) | 1 | 32,
                4: (3 << 3) | 1 | 32,
                6: (2 << 3) | 32 | 64 | 256,
                8: (3 << 3) | 32 | 64 | 256,
                16: (2 << 3) | 32 | 64 | 128 | 256,
            }.get(batch, 1 << 3)
            # B16 workers below the cutoff save state on the writer.
            # Other state workers use the reader after the down fetch.
            register = int(os.getenv("CASCADE_MAMBA_REGISTER", "1"))
            owner = int(os.getenv("CASCADE_MAMBA_OWNER", "40"))
            if register not in (0, 1) or owner not in (0, 16, 24, 32, 40, 48):
                raise ValueError("Invalid Mamba state schedule")
            if register:
                mamba_probe |= 1 << 23
            if owner and batch == 16:
                mamba_probe |= (3 << 16) | (6 << 24) | ((owner // 8) << 27)
                specs[11] = (24, ttnn.float32)
        if batch == 1 and os.getenv("CASCADE_MAMBA_PACKET", "1") == "1":
            # B1 pulls two 32-byte faces from each mixer peer.
            mamba_probe |= 1024
        late_k = ((mamba_probe >> 3) & 3) * 12
        if late_k:
            specs[53] = (late_k, ttnn.bfloat16)
        specs[3] = (84 - late_k, ttnn.bfloat16)
    early_shared = mode == "MOE" and batch == 1 and not route_union
    # One packet per active face, with a single remote address lookup.
    # Each B1 consumer holds the normalized column until program exit.
    if pair_read is None:
        pair_read = int(batch == 1 and mode in ("MAMBA", "ATTENTION", "LM_HEAD", "MOE") and not route_union)
    if compact_io is None:
        # Only the first row of the residual is live at B1. Reuse it
        # for the skip and write both active faces of the result.
        compact_io = 3 if batch == 1 and collective is not None and mode in ("MOE", "ATTENTION") else 0
    if early_collect is None:
        early_collect = early_shared or (batch == 1 and bool(pair_read))
    if early_shared:
        specs[3] = (48, ttnn.bfloat16)
        specs[51] = (30, ttnn.bfloat16)
    specs.update({7: (12, ttnn.float32), 8: (1, ttnn.float32), 33: (1, ttnn.float32)})
    specs.update({49: (1, ttnn.bfloat16), 50: (1, ttnn.bfloat16)})
    if independent_rows:
        assert prompt_groups and x.shape[-2] == 128 and route_pipeline and not partial_layout
        assert parallel_bucket is not False and batch_router is not False
    long_prompt = prompt_groups and (x.shape[-2] > 128 or independent_rows)
    if overlap_gate is None:
        # Balance two half-row selections with the next group's inverse
        # and scale only on the measured eight-group prompt path.
        overlap_gate = int(
            long_prompt and x.shape[-2] == 1024 and route_pipeline and not partial_layout and batch_router is not False
        )
    if dense_tiles is None:
        # Keep aligned input tiles in place and retain the 84-tile up
        # column when the same expert occupies this lane in the next wave.
        dense_tiles = 3 if long_prompt and buffer_wave else 0
    if retain_down is None:
        retain_down = 2 if long_prompt else 0
    # A horizontal relay keeps the two data networks on distinct rows.
    # Four gate selectors per row feed one publication. Only the full
    # 16-user trace uses the 1024-byte ring for normalized inputs.
    paired_union = (batch == 16 or intermediate) and union_wave == 2 and split == 4
    if union_gate is None:
        union_gate = 3 if paired_union else 0
    if decode_ring is None:
        decode_ring = batch == 16 and (paired_union or (mode in ("MAMBA", "ATTENTION") and not split))
    if batch_router is None:
        batch_router = prompt_groups and route_pipeline and not partial_layout
    if parallel_bucket is None:
        parallel_bucket = long_prompt and route_pipeline
    if local_moves is None:
        local_moves = 3 if long_prompt else 0
    if line_exchange is None:
        line_exchange = 0
        if prompt_groups and push_wave and not sparse_exchange:
            line_exchange = 8 if split is None else 4
            if split is None:
                split = 4 if read_noc0 else 0
    if launch_tiles:
        assert long_prompt and abs(launch_tiles) in (16, 32) and dense_tiles == 3
        assert local_relay == 2 and early_scatter == 2 and ring_finish == 3 and ablation is None
        specs[59] = (abs(launch_tiles), ttnn.bfloat16)
    if prompt_groups:
        assert x.shape[-2] in (128, 256, 512, 1024)
        assert mode == "MOE" and batch == 32 and not route_union and collective is None
        bf = {2: 90, 5: 90, 14: 18, 17: 4, 18: 1, 21: 1, 22: 1, 50: 4}
        if buffer_wave:
            bf[3] = 84
            bf[15] = 90
        fp = {16: 4, 19: 1, 20: 1}
        if long_prompt:
            blocks = x.shape[-2] // 32
            assert down_depth in (30, 45, 60, 75, 90)
            bf.update({6: 2, 15: down_depth, 17: 1, 50: blocks})
            if (early_scatter == 1 and ring_finish & 1) or expert_relay >= 15:
                # Reserve a second 17-tile staging window after routing.
                # The four bias pages at the front of CB11 retire before
                # any of these writes, even on a partial prompt.
                assert specs[11] == (4, ttnn.float32)
                fp[11] = 9
            if local_moves & 2:
                bf[22] = 6
            fp[16] = blocks
            if retain_down == 2:
                fp[19] = 2
                fp[20] = 2
        specs.update({i: (n, ttnn.bfloat16) for i, n in bf.items()})
        specs.update({i: (n, ttnn.float32) for i, n in fp.items()})
        if grouped_shared:
            assert not long_prompt and batch_router and shared_tail == 3
            assert aux[0].dtype == aux[1].dtype == ttnn.bfloat16
            assert not (lookahead or ablation is not None or carry_expert or sparse_exchange)
            assert line_exchange == 8 and grouped_shared in (1, 2, 3)
            specs[58] = (4, ttnn.bfloat16)
    reuse_up = full_columns and early_shared
    if dual_expert is None:
        dual_expert = int(reuse_up)
    # Separate whole worker rows by primary network. Keep the secondary
    # reader on the opposite network for the 36-tile routed tail.
    if early_shared and dual_expert == 1 and read_noc0 and split is None and not shared_io:
        split = 4
    if reuse_up:
        specs[2] = (120, ttnn.bfloat16)
        specs[3] = (84, ttnn.bfloat16)
        specs[15] = (90, ttnn.bfloat16)
    if dual_expert:
        assert reuse_up and dual_expert in (1, 2, 3)
        late = 15 * (dual_expert - 1)
        # The gate and the two known experts use the leading FIFO
        # before the two data engines split the routed columns 48:36.
        assert shared_depth in (48, 60, 72, 84)
        specs[3] = (shared_depth, ttnn.bfloat16)
        specs[53] = (36, ttnn.bfloat16)
        if late:
            specs[15] = (90 - late, ttnn.bfloat16)
            specs[54] = (late, ttnn.bfloat16)
    if shared_io:
        assert shared_io in (1, 2, 3, 4) and early_shared and dual_expert == 1 and not decode_ring
        if shared_io >= 3:
            specs[51] = (15, ttnn.bfloat16)
            specs[54] = (15, ttnn.bfloat16)
    if mode == "MOE":
        if compact_expert or aux[0].dtype == ttnn.bfloat8_b:
            # Router weights are BF16. Keep its FIFO separate from the experts.
            specs[55] = (specs[3][0], ttnn.bfloat8_b)
            specs[3] = (24, ttnn.bfloat16)
        for cb, tensor in ((53, aux[0]), (15, aux[1]), (51, aux[1]), (54, aux[1])):
            if cb in specs:
                specs[cb] = (specs[cb][0], tensor.dtype)
    if full_columns and mode in ("ATTENTION", "LM_HEAD"):
        specs[3] = (84, ttnn.bfloat16)
    if mode == "ATTENTION" and batch == 1 and full_columns and read_noc0 and split is None:
        # QKV and paged K/V contend for the first 40 readers. Move
        # the final 24 K tiles onto the opposite network as a group.
        split = 50
        if qkv_tiles is None:
            qkv_tiles = 24
    if qkv_tiles:
        assert mode == "ATTENTION" and batch == 1 and full_columns and qkv_tiles in (12, 24, 36)
        # CB3 wraps after this column. All 32 output-projection tiles
        # fit before the next wrap, and CB53 retires with the QKV input.
        specs[3] = (84 - qkv_tiles, ttnn.bfloat16)
        specs[53] = (qkv_tiles, ttnn.bfloat16)
    if mode == "LM_HEAD":
        assert 1 <= head_workers <= 100 and head_depth in (84, 168, 252)
        if isinstance(up, tuple):
            assert down is None and head_workers == 64
            up, down = up
            assert up.dtype == ttnn.bfloat8_b and down.dtype == ttnn.bfloat16
            assert up.shape[-2] == 960 * 84 * 32 and down.shape[-2] == 64 * 84 * 32
            specs[56] = (84, ttnn.bfloat16)
        specs[3] = (head_depth, up.dtype)
        specs.pop(4)
        specs.pop(5)
    fp32_input = ids is None and x.dtype == ttnn.float32
    fp32_output = collective is not None and output.dtype == ttnn.float32
    if fp32_input:
        specs[0] = (7, ttnn.float32)
        specs[49] = (1, ttnn.float32)
    if batch_router:
        assert prompt_groups and route_pipeline and not partial_layout
        specs.pop(4, None)
        specs[49] = (4, specs[49][1])
        specs[57] = (4, ttnn.float32)
        specs[3] = (84, ttnn.bfloat16)
    if fp32_output:
        specs[52] = (1, ttnn.float32)
    worker_gates = []
    sender_schedule = 0
    if prompt_tp is not None:
        assert prompt_groups and fp32_input and output.dtype == ttnn.float32
        assert prompt_tp.pool.prompt_pairs
        if prompt_tp.pool.worker_gates:
            assert len(prompt_tp.pool.worker_gates) == 4 and prompt_tp.pool.partner_sem is None
            assert embeddings is None and prompt_tp.pool.rows == 32
            worker_gates = [ttnn.get_global_semaphore_address(s) for s in prompt_tp.pool.worker_gates]
            sender_schedule = int(os.getenv("CASCADE_TP_SENDER_SCHEDULE", "2"))
            if sender_schedule not in (0, 1, 2):
                raise ValueError("Unknown expert TP packet schedule")
        fp32_output = True
        specs.update({6: (4, ttnn.bfloat16), 34: (4, ttnn.bfloat16), 35: (4, ttnn.float32), 52: (4, ttnn.float32)})
    # Every QKV producer has retired its normalized input before the
    # grid barrier in collect<6, WIDTH, 4>. CB4 is filled just once.
    reuse_qkv = mode == "ATTENTION"
    if lookahead:
        assert prompt_groups and not long_prompt and push_wave and sparse_exchange in (0, 1)
        # Drop unused projection storage and stream the four final output tiles.
        specs.pop(4)
        specs[6] = (2, ttnn.bfloat16)
    wide_mamba = mode == "MAMBA" and aux[2].dtype == ttnn.float32
    wide_projection = mode == "PROJECTION_ONLY" and width == 81 and output.dtype == ttnn.float32
    wide_post = mode == "POST_ONLY" and up.shape[-1] == 2048
    if wide_projection:
        # Retire both normalized planes before publishing an FP32 column.
        specs.pop(4, None)
        specs[6] = (1, ttnn.float32)
        specs[60] = (84, ttnn.bfloat16)
        specs[61] = (1, ttnn.bfloat16)
    if wide_post:
        specs[5] = (64, ttnn.bfloat16)
    alias_down = (prompt_groups and not lookahead) or reuse_up or wide_mamba
    wide_pipe = 0
    if wide_mamba:
        # A 24-tile stream admits two 12-tile bursts. Once the input
        # projection retires the two 84-tile activation buffers can
        # hold the split output operands and the FP32 mixer readout.
        fast = int(os.getenv("CASCADE_WIDE_STATE", "3"))
        if fast not in (0, 1, 2, 3):
            raise ValueError("Wide state accepts 0..3")
        specs.pop(53, None)
        late_k = 12 if fast & 2 and batch == 1 else 0
        if late_k:
            specs[53] = (late_k, ttnn.bfloat16)
        mamba_probe = 1 | ((fast & 1) << 8)
        specs[3] = (84 - late_k if fast & 2 else 24, ttnn.bfloat16)
        # The high-precision writer drains the carry after each
        # user. Limit the input queue to the actual user stripe.
        if fast & 2:
            specs[10] = (4 * ((batch + 2) // 3), ttnn.float32)
        specs[5] = (64, ttnn.bfloat16)
        specs[27] = (2, ttnn.bfloat16)
        specs[61] = (1, ttnn.bfloat16)
        for idx, n in {4: 2, 8: 1, 11: 4, 12: 3, 14: 1, 15: 1, 18: 10, 20: 1, 21: 42, 24: 2, 28: 1}.items():
            specs[idx] = (n, ttnn.float32)
        window = int(os.getenv("CASCADE_WIDE_WINDOW", "27")) if batch == 16 else 0
        if window not in range(32) or (window & 1 and fast != 3):
            raise ValueError("Wide B16 window 0..31, requiring wide state 3 for in-place updates")
        if window & 1:
            cutoff = int(os.getenv("CASCADE_WIDE_OWNER", "40"))
            if cutoff not in range(8, 57, 8):
                raise ValueError("Expected wide owner cutoff in 8..56, divisible by 8")
            mamba_probe |= (3 << 16) | (6 << 24) | ((cutoff // 8) << 27)
            specs[11] = (24, ttnn.float32)
        if window & 16:
            mamba_probe |= 32
        wide_pipe = int(os.getenv("CASCADE_WIDE_PIPE", "7")) if batch == 16 else 0
        if wide_pipe not in range(8) or (wide_pipe and (fast != 3 or window != 27)):
            raise ValueError("Wide B16 pipeline requires state 3 and window 27")
        if wide_pipe & 1:
            # CB60 retires at the projection barrier. Three groups of
            # 14 pages fit its 42-page FP32 alias. The readout barrier
            # retires CB18 before the same storage is used for CB21.
            assert specs[21] == (42, ttnn.float32)
            specs.pop(18)
        if wide_pipe & 4:
            mamba_probe |= 1 << 23
    alias_state = mode == "MAMBA" and batch == 16 and bool(mamba_probe and mamba_probe & (7 << 24))
    if alias_state:
        # Each CB10 tile is loaded once. Packing CB11 writes the same
        # four pages after unpacking the corresponding four CB10 pages
        # and computing the new state. Neither buffer wraps in this launch.
        assert specs[10] == specs[11] == (24, ttnn.float32) and mamba_probe & 256
        specs.pop(11)
    # The router consumes the low BF16 component alongside the main
    # RMS output. Only the dedicated gate workers need the second copy.
    # CB60 reuses storage that is first produced after the gate retires.
    precise_router = mode == "MOE" and fp32_input and os.getenv("CASCADE_ROUTER_LO", "1") == "1"
    router_alias = 21 if wide_mamba else None
    # The K,V cache is unchanged. QKV workers consume the low RMS
    # component immediately after the high component of each K tile.
    attention_mode = projection_mode() if width == 40 and mode in ("ATTENTION", "PROJECTION_ONLY") else 0
    split_mixed = attention_mode >= 2 and mode == "ATTENTION"
    split_value = mode == "ATTENTION" and len(aux) == 4
    paired_pv = split_value and pv_mode(aux) == 2
    split_key = (mode == "ATTENTION" and len(aux) in (3, 4)) or (
        mode == "PROJECTION_ONLY" and width == 40 and output.shape[-1] == 2560
    )
    if split_key and attention_mode < 3:
        raise ValueError("Split K requires split Q")
    spill = None
    if attention_mode:
        specs[60] = (84, ttnn.bfloat16)
        specs[61] = (1, ttnn.bfloat16)
        if collective is not None and collective.pool.worker_gates:
            spill = collective
        if attention_mode >= 3:
            if mode == "ATTENTION":
                specs[11] = (8, ttnn.bfloat16)
                if split_key:
                    # Two 128x128 tiles per K page. Reclaim 36 BF16
                    # tiles from the column FIFO, which advances by 12
                    # except for the last 8 tiles of the O projection.
                    specs[13] = (64, ttnn.bfloat16)
                    if split_value:
                        specs[14] = (64, ttnn.bfloat16)
                        if paired_pv:
                            specs[59] = (8, ttnn.bfloat16)
                    if attention_mode == 4 and key_bits() and round_query():
                        specs[58] = (4, ttnn.bfloat16)
                    specs[3] = (max(24, specs[3][0] - 36), ttnn.bfloat16)
            elif output.shape[-1] not in (2304, 2560):
                raise ValueError("Expected a 2304 or 2560-column projection with split Q")
        if split_mixed:
            # The CB60 low RMS operand retires before the grid barrier
            # publishing QKV. Reuse its storage for both O operands.
            specs[28] = (8, ttnn.bfloat16)
            specs.pop(5)
    if wide_expert:
        precise_router = True
        assert (
            early_shared or (route_union and union_wave == 2) or (prompt_groups and batch_router and line_exchange == 8)
        )
        assert not early_shared or pair_read in (1, 2)
        specs[61] = specs[50]
        specs[56] = (1 if prompt_groups else specs[6][0], ttnn.bfloat16)
        if prompt_groups:
            specs[58] = specs[22]
        if route_union:
            specs[57] = specs[5]
            # Both columns stream while the input pair remains live. The
            # two depths are multiples of each producer and consumer burst.
            specs[3] = (36, ttnn.bfloat16)
            specs[15] = (45, ttnn.bfloat16)
        specs[60] = specs[2]
        spill = prompt_tp if prompt_tp is not None else collective
        if spill is not None and not spill.pool.worker_gates:
            spill = None
    elif precise_router:
        specs[61] = (4 if batch_router else 1, ttnn.bfloat16)
        if prompt_groups:
            assert batch_router
            # The decisions at CB16 live on the first 16 workers. Gate
            # workers 84..99 have no live decisions or sums yet.
            if prompt_tp is not None and prompt_tp.pool.worker_gates:
                # Do not grow the accumulator CB globally for the gate
                # workers. Their private TP slab is idle during routing.
                spill = prompt_tp
                specs[60] = (84, ttnn.bfloat16)
            else:
                specs[16] = (42, ttnn.float32)
                router_alias = 16
        elif not alias_down and specs[5][0] >= 84:
            router_alias = 5
        elif specs[15] == (90, ttnn.bfloat16):
            router_alias = 15
        else:
            specs[60] = (84, ttnn.bfloat16)
    if paired_down:
        depth = specs[15][0]
        assert depth % 15 == 0
        if compact_expert:
            specs[15] = (depth * 2, ttnn.bfloat8_b)
        else:
            # Stream entire pairs. The original 90 BF16 slots
            # accommodate three bursts of 15 paired tiles.
            assert depth % 30 == 0 and specs[15][1] == ttnn.bfloat16
    worker_offsets = {}
    if spill is not None:
        # Worker cores occupy x0..9 only. Decode transmit/receive runs
        # on x10. B1 emits CB34 after both low products retire.
        worker_offsets[60] = 98304 if early_shared else 131072
        if wide_expert and prompt_groups:
            # Only the final TP reduction writes CB6/34 at +64/96 KiB,
            # after the final wave barrier and CB16 publication. Keep
            # the live normalized rows here until the last gather.
            worker_offsets.update({61: 65536, 58: 315392})
            assert specs[61][0] <= 32 and specs[60][0] == 90 and specs[58][0] <= 6
        end = 0
        for cb, offset in sorted(worker_offsets.items(), key=lambda item: item[1]):
            assert offset >= end and specs[cb][1] == ttnn.bfloat16
            end = offset + specs[cb][0] * 2048
            assert end <= 344064
    # Decode transfers only live rows. CB pages keep their normal stride,
    # but the left operand of an expert dot product can have fewer faces.
    expert_rows = 32
    if wide_expert and batch <= 16:
        expert_rows = int(os.getenv("CASCADE_EXPERT_ROWS", "16"))
        if expert_rows not in (32, 16, 8):
            raise ValueError("Expert activation height must be 32, 16 or 8")
        if expert_rows == 8 and batch != 1:
            expert_rows = 16

    product_mask = int(os.getenv("CASCADE_HALF_PROJECTION", "7"))
    if not 0 <= product_mask <= 7:
        raise ValueError("Invalid decode projection mask")
    short_product = batch <= 16 and bool(product_mask & {"MAMBA": 1, "ATTENTION": 2, "LM_HEAD": 4}.get(mode, 0))

    def activation_tile(index):
        if short_product and index in (2, 5, 60):
            return ttnn.TileDescriptor(16, 32, False)
        if expert_rows < 32 and index in (2, 5, 57, 60):
            return ttnn.TileDescriptor(expert_rows, 32, False)
        return None

    cbs = []
    for i, (n, dtype) in specs.items():
        mixed_alias = []
        if split_mixed and i == 60:
            mixed_alias = [
                ttnn.CBFormatDescriptor(
                    buffer_index=5, data_format=ttnn.bfloat16, page_size=2048, tile=activation_tile(5)
                )
            ]
        if i in worker_offsets:
            view = ttnn.cb_descriptor_from_sharded_tensor(
                i, spill.pool.buf, address_offset=worker_offsets[i], total_size=n * 2048, core_ranges=cores
            )
            view.format_descriptors = [
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=2048, tile=activation_tile(i)),
                *mixed_alias,
            ]
            cbs.append(view)
            continue
        if reuse_qkv and i == 4:
            continue
        if alias_down and i == 5:
            continue
        size = 1088 if dtype == ttnn.bfloat8_b else (2048 if dtype == ttnn.bfloat16 else 4096)
        if i == 36:
            assert timing is not None and (n, dtype) == (1, ttnn.uint32)
            size = 32 * 4
        fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=size, tile=activation_tile(i))
        formats = [fmt, *mixed_alias]
        if i == router_alias:
            formats.append(
                ttnn.CBFormatDescriptor(
                    buffer_index=60,
                    data_format=ttnn.bfloat16,
                    page_size=2048,
                    tile=activation_tile(60) if wide_mamba else None,
                )
            )
        if wide_pipe & 1 and i == 21:
            formats.append(ttnn.CBFormatDescriptor(buffer_index=18, data_format=dtype, page_size=size))
        if alias_state and i == 10:
            formats.append(ttnn.CBFormatDescriptor(buffer_index=11, data_format=dtype, page_size=size))
        if reuse_qkv and i == 2:
            formats.append(ttnn.CBFormatDescriptor(buffer_index=4, data_format=dtype, page_size=size))
        if alias_down and i == 2:
            # The all-producer barrier retires the packed inputs before
            # selected expert activations arrive at the same addresses.
            formats.append(
                ttnn.CBFormatDescriptor(buffer_index=5, data_format=dtype, page_size=size, tile=activation_tile(5))
            )
        cbs.append(ttnn.CBDescriptor(total_size=n * size, core_ranges=cores, format_descriptors=formats))
    sem_count = 3 if line_exchange >= 6 or decode_ring or union_wave == 3 or shared_io or gate_publish else 2
    if union_publish:
        sem_count = 5
    sem = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in range(6 if share_up else sem_count)]
    pair_up = pair_down = False
    if dense_index is not None and batch <= 16:
        from .projection_planes import decode_pairs

        pair_up, pair_down = decode_pairs(dense_index, folded=folded is not None)
        if pair_up or pair_down:
            from .projection_planes import clipped_planes

            if not (wide_mamba or attention_mode == 4) or not clipped_planes():
                raise ValueError("Decode pairs require wide Mamba or mode-4 GQA and clipped paired prompt weights")
            if pair_up:
                # The input on both Mamba and GQA is 84 K tiles.
                # Their 81 and 40 N tiles only change the DRAM stride.
                if prompt_up is None or prompt_up.shape[-2] != 5376:
                    raise ValueError("Missing paired decode input projection")
                up = prompt_up
            if pair_down:
                if prompt_down is None or prompt_down.shape[-2] != 2048:
                    raise ValueError("Missing paired decode output projection")
                down = prompt_down
    args = [x, gamma, up, down, output, xy(0, 0), xy(9, 9), metadata, pages] + [0] * 4 + [ids, timing] + list(aux)
    if mode == "LM_HEAD":
        assert len(args) == 15
        args += [head_workers, int(up.shape[-1] == 32)]
    if routes is not None:
        assert mode == "MOE" and len(args) == 18
        args += [routes]
    if combined_union_log is not None:
        assert union_log is None and route_union and not union_shared and trim_union and omit_padding
        assert decode_cut is None and union_wave == 2 and mode == "MOE"
        log, page = combined_union_log
        assert len(args) in (18, 19) and 1 <= page <= 23 and tuple(log.shape) == (24, 16)
        args += [0] * (19 - len(args)) + [log, page]
    if union_log is not None:
        assert union_shared and trim_union and omit_padding and decode_cut is None
        log, page = union_log
        assert len(args) in (18, 19) and 1 <= page <= 23 and tuple(log.shape) == (24, 16)
        args += [0] * (19 - len(args)) + [log, page]
    if decode_cut is not None:
        assert early_shared and full_columns and dual_expert == 1 and split_gate and pair_read == 1
        assert routes is None and len(args) == 18 and timing is not None and 0 <= decode_cut < 128
        args.append(decode_cut)
    if ablation is not None:
        assert prompt_groups and routes is None and timing is not None and 0 <= ablation < 256
        assert len(args) == 18
        args.append(ablation)
    if embeddings is not None:
        assert len(args) < 30
        args += [0] * (29 - len(args)) + embeddings
    if folded is not None:
        assert wide_mamba and ids is not None and embeddings is not None and len(args) == 37 and len(folded) == 64
        args.extend(folded)
    if prompt_tp is not None:
        args += [0] * (32 - len(args))
        if paired_expert:
            args[15], args[21] = prompt_expert[:2]
            if paired_down:
                args[16], args[22] = prompt_expert[2:]
        if worker_gates:
            # Keep 31/32 for alternate receivers. Worker gates use
            # the same arguments 35–38 as the standalone projection.
            assert len(args) == 32
            args.extend([0, 0, *worker_gates])
    addresses = [0 if t is None else (t if isinstance(t, int) else t.buffer_address()) for t in args]
    rt = ttnn.RuntimeArgs()
    for i in range(100):
        rt[i % 10][i // 10] = [i, *addresses]
    defines = [(mode, "1"), ("WIDTH", str(width)), ("BATCH_SIZE", str(batch))]
    if short_product:
        defines.append(("HALF_PROJECTION", "1"))
    tp = prompt_tp if prompt_tp is not None else collective
    precise_tp = tp is not None and tp.pool.fp32_partials
    if precise_tp:
        if not fp32_output:
            raise ValueError("FP32 partials require FP32 residual output")
        if mode == "MOE" and not (early_shared or route_union or prompt_tp is not None):
            raise ValueError("Unsupported expert schedule for FP32 partials")
        defines.append(("TP_FP32", "1"))
    if attention_mode >= 3 and mode == "ATTENTION":
        gather_mode = os.getenv("CASCADE_ATTENTION_GATHER", "auto")
        # Paired RMS is faster until the B16 ring can take over.
        gather = (2 if batch == 16 else 3) if gather_mode == "auto" else int(gather_mode)
        if gather not in range(4):
            raise ValueError("Attention gather flags are 1 for paired RMS and 2 for direct queries")
        if gather:
            defines.append(("GQA_GATHER", str(gather)))
    if attention_mode:
        defines.append(("SPLIT_QKV", "1"))
        if qk_clip() and split_key:
            defines.append(("GQA_CLIP", "1"))
        if attention_mode >= 3:
            defines.append(("SPLIT_QUERY", "1"))
            if split_key:
                defines.append(("SPLIT_KEY", "1"))
                if split_value:
                    defines.append(("SPLIT_VALUE", "1"))
                    if batch == 1 and mode == "ATTENTION":
                        moves = int(os.getenv("CASCADE_GQA_B1_MOVE", "7"))
                        if moves not in range(32) or moves & 18 == 18 or (moves and gather != 3):
                            raise ValueError("GQA B1 move requires gather 3 and at most one RMS schedule")
                        if moves:
                            defines.append(("GQA_B1_MOVE", str(moves)))
                            if moves & 18:
                                defines.append(("WIDE_GATHER", "2" if moves & 2 else "4"))
                        threshold = int(os.getenv("CASCADE_GQA_B1_STREAM", "1"))
                        if threshold not in range(1, 9):
                            raise ValueError("CASCADE_GQA_B1_STREAM expects 1..8 pages per worker")
                        if threshold != 8:
                            defines.append(("GQA_B1_STREAM", str(threshold)))
                    elif mode == "ATTENTION":
                        threshold = int(os.getenv("CASCADE_GQA_MULTI_STREAM", "8"))
                        if threshold not in range(1, 9):
                            raise ValueError("CASCADE_GQA_MULTI_STREAM expects 1..8 pages per worker")
                        if threshold != 8:
                            defines.append(("GQA_MULTI_STREAM", str(threshold)))
        if attention_mode == 4:
            defines.extend([("FACE_SPLIT_BITS", "3"), ("FACE_SPLIT_K", "8")])
            if qbits := query_bits():
                defines.append(("GQA_QUERY_BITS", str(qbits)))
            if split_key and (kbits := key_bits()):
                defines.append(("GQA_KEY_BITS", str(kbits)))
                if mode == "ATTENTION" and round_query():
                    defines.append(("GQA_ROUND_QUERY", "1"))
    if split_mixed:
        defines.append(("SPLIT_GQA_POST", "1"))
    if wide_projection:
        defines.append(("WIDE_PROJECTION", "1"))
    if wide_post:
        defines.append(("WIDE_POST", "1"))
    if wide_mamba or (wide_projection and width == 81):
        from .mamba import face_bits, face_k

        if bits := face_bits():
            defines.extend([("FACE_SPLIT_BITS", str(bits)), ("FACE_SPLIT_K", str(face_k()))])
    if pair_up or pair_down:
        if dict(defines).get("FACE_SPLIT_K") != "8":
            raise ValueError("Paired decode requires a K8 grid")
        defines.append(("CLIP_DENSE", "1"))
        if pair_up:
            defines.append(("DECODE_PAIR_UP", "1"))
        if pair_down:
            defines.append(("DECODE_PAIR_DOWN", "1"))
    if wide_mamba:
        defines.append(("MAMBA_WIDE", "1"))
        if folded is not None:
            defines.append(("FOLDED_INPUT", "1"))
        if window:
            defines.append(("WIDE_WINDOW", str(window)))
        if wide_pipe:
            defines.append(("WIDE_PIPE", str(wide_pipe)))
        gather = int(os.getenv(f"CASCADE_WIDE_GATHER_{batch}", "2" if batch == 1 else "0"))
        if gather:
            if batch not in (1, 16) or gather not in range(1, 7) or (gather >= 5 and not decode_ring):
                raise ValueError("Wide input modes 1..4 apply to B1/16, modes 5 and 6 require B16 ring")
            defines.append(("WIDE_GATHER", str(gather)))
    if precise_router:
        defines.append(("ROUTER_LO", "1"))
    if mode == "MOE" and up.shape[-2] == 5376:
        assert precise_router and (wide_expert or routes is not None)
        assert not prompt_groups or batch_router
        assert up.shape[-1] == 128 and specs[3][0] % 12 == 0
        # Both activation components are shared by the gate and up
        # projections. With a two-plane up weight, retain the finer
        # grid used in the paired product tests.
        bits = int(os.getenv("CASCADE_GATE_BITS", "3"))
        if paired_expert:
            bits = int(os.getenv("CASCADE_PAIRED_GATE_BITS", "5"))
        if bits not in (3, 4, 5):
            raise ValueError("Paired gate activation precision must be 3, 4 or 5")
        if paired_expert and clip_expert:
            bits = 5 if compact_expert else 6
            defines.append(("SCAN_CLIP" if compact_expert else "CLIP_DENSE", "1"))
        defines.extend([("GATE_PLANES", "1"), ("FACE_SPLIT_BITS", str(bits)), ("FACE_SPLIT_K", "8")])
    if wide_expert:
        defines.append(("WIDE_EXPERT", "1"))
        if paired_expert:
            defines.append(("PAIRED_EXPERT_UP", "1"))
        if expert_rows != 32:
            defines.append(("EXPERT_ROWS", str(expert_rows)))
        route_precision = int(os.getenv("CASCADE_ROUTE_FINE", "2"))
        if route_precision not in (0, 1, 2):
            raise ValueError("Unknown expert weight encoding")
        if route_precision:
            defines.append(("ROUTE_FINE", str(route_precision)))
        if expert_relay:
            assert relay_packet == 2 and line_exchange == 8
            defines.append(("EXPERT_RELAY", "1"))
            if expert_relay >= 15:
                if long_prompt:
                    if expert_relay >= 23:
                        defines.append(("READER_LOW", "1"))
                else:
                    assert page_pack == 3 and ring_finish == 3
                    defines.append(("STAGE_PAGE", "1"))
    if worker_offsets:
        # The generic cache key does not encode the offset in the slab.
        for cb, offset in worker_offsets.items():
            defines.append((f"EXPERT_OFFSET_{cb}", str(offset)))
    if mamba_probe:
        assert mode == "MAMBA"
        defines.append(("MAMBA_PROBE", str(mamba_probe)))
    dual_input = late_k if mode == "MAMBA" else qkv_tiles
    if dual_input:
        defines.append(("DUAL_INPUT_K", str(dual_input)))
    if fp32_input:
        defines.append(("FP32_INPUT", "1"))
    if fp32_output:
        defines.append(("FP32_OUTPUT", "1"))
    if handoff:
        assert fp32_output and (fp32_input or ids is not None)
        collective.bind_residual(cbs, defines, site, handoff, fp32_input, not handoff_last)
    if active_math is None:
        active_math = batch == 1 or paired_union or (intermediate and mode == "MAMBA")
    if active_math and batch <= 16 and mode != "PROJECTION_ONLY":
        defines.append(("ACTIVE_MATH", "1"))
    if ids is not None:
        defines.append(("EMBED", "1"))
    if collective is not None:
        defines.append(("TP_REDUCE", "1"))
    if timing is not None:
        defines.append(("STAGE_TIMES", "1"))
    if decode_ring:
        if route_union:
            assert batch == 16 and split in (4, 5)
        else:
            assert mode in ("MAMBA", "ATTENTION") and not split and not prompt_groups
        defines.append(("DECODE_RING", "1"))
    if norm_group is None:
        # Narrow the inverse and combine dispatches only where profiling
        # exposed a gain outside the concurrent weight streams.
        norm_group = 3 if early_shared and active_math else 0
    if norm_group:
        assert norm_group in (1, 2, 3) and batch <= 16 and not prompt_groups and active_math
        defines.append(("NORM_GROUP", str(norm_group)))
    if compact_io:
        assert batch == 1 and compact_io in (1, 2, 3) and mode in ("MAMBA", "MOE", "ATTENTION", "LM_HEAD")
        defines.append(("COMPACT_IO", str(compact_io)))
    if pair_read:
        assert batch == 1 and pair_read in (1, 2, 3, 4) and not route_union and not decode_ring
        defines.append(("PAIR_READ", str(pair_read)))
    if early_collect:
        defines.append(("EARLY_COLLECT", "1"))
    if omit_padding:
        assert batch in (2, 4, 6, 8, 16) and route_union and metadata is not None
        defines.append(("OMIT_PADDING", "1"))
    if decode_cut is not None:
        defines.append(("DECODE_CUT", "1"))
    if combined_union_log is not None:
        defines.append(("COMBINED_UNION_LOG", "1"))
    if union_log is not None:
        defines.append(("UNION_LOG", "1"))
    if union_shared:
        defines.append(("UNION_SHARED", str(union_shared)))
    if union_ring:
        assert decode_ring and not union_shared and union_wave == 2 and wide_expert
        defines.append(("UNION_RING", str(union_ring)))
    if gate_prefetch:
        if route_union:
            assert not union_shared and wide_expert and not pair_read and gate_prefetch in (6, 12, 84)
        else:
            assert early_shared and early_collect and pair_read == 1 and not decode_ring
        defines.append(("GATE_PREFETCH", str(gate_prefetch)))
    if gate_publish:
        assert early_shared and split_gate and not shared_io and not decode_ring
        assert gate_publish in (1, 2, 3) and decode_cut is None
        defines.append(("GATE_PUBLISH", str(gate_publish)))
    if packed_rank is None:
        packed_rank = early_shared
    if packed_rank:
        assert mode == "MOE"
        defines.append(("PACKED_RANK", "1"))
    if union_publish:
        assert union_gate == 3 and union_wave == 2 and not share_up
        assert union_publish in (1, 3, 5, 7, 8, 12)
        defines.append(("UNION_PUBLISH", str(union_publish)))
    if union_gate:
        assert route_union and batch in (2, 4, 6, 8, 16) and union_gate in (1, 2, 3)
        if union_gate & 1:
            defines.append(("GATHER_GATES", "1"))
        if union_gate & 2:
            defines.append(("SPLIT_GATE", "1"))
    if trim_union:
        assert union_wave in (2, 3)
        defines.append(("TRIM_UNION", "1"))
    if union_wave == 3:
        assert batch in (16, 32) and split in (4, 5)
    if route_union:
        defines.append(("ROUTE_UNION", "1"))
        if union_wave:
            defines.append(("SIX_SLICES", str(union_wave)))
    if mode == "MOE":
        if compact_expert or aux[0].dtype == ttnn.bfloat8_b:
            defines.append(("BFP8_UP", "1"))
        if paired_down:
            defines.append(("PAIRED_EXPERT_DOWN", "1"))
        if (paired_down and compact_expert) or aux[1].dtype == ttnn.bfloat8_b:
            defines.append(("BFP8_DOWN", "1"))
    if logit_center:
        if mode != "LM_HEAD" or logit_center not in (20, 24):
            raise ValueError("Only the LM head supports 20 or 24 logit centering")
        defines.append(("LOGIT_CENTER", str(logit_center)))
    if mode == "LM_HEAD" and up.dtype == ttnn.bfloat8_b:
        defines.append(("BFP8_HEAD", "1"))
        if down is not None:
            defines.append(("MIXED_HEAD", "1"))
    if metadata is not None and (prompt_groups or mode == "LM_HEAD"):
        if os.getenv("CASCADE_LONG_TAILS", "1") == "1" and x.shape[-2] in (256, 512, 1024):
            assert batch == 32 and mode in ("LM_HEAD", "MOE")
            assert metadata.dtype in (ttnn.int32, ttnn.uint32) and metadata.shape[-1] == 32
        else:
            assert x.shape[-2] == 128
        if long_prompt:
            # Only the parallel histogram bounds its work by metadata[2].
            assert parallel_bucket and batch_router and retain_down == 2
        defines.append(("PARTIAL_PAGE", "1"))
    if packed_head_clients:
        assert mode == "LM_HEAD" and packed_head_clients in (2, 4, 8)
        assert batch == 32 and metadata is None and not compact_io
        assert x.dtype == ttnn.float32 and x.shape[-2] == 128 * packed_head_clients
        defines.append(("PACKED_HEAD", str(packed_head_clients)))
    if mode == "LM_HEAD" and x.shape[-2] > 32:
        defines.append(("HEAD_OFFSET", str((x.shape[-2] // 32 - 1) * 84)))
    if shared_io:
        defines.append(("SHARED_IO", str(shared_io)))
    if dual_expert:
        defines.append(("DUAL_DOWN", str(late)))
    if early_shared:
        defines.append(("EARLY_SHARED", "1"))
        if split_gate:
            defines.append(("SPLIT_GATE", "1"))
    if prompt_groups:
        if prompt_tp is not None:
            defines.extend([("EXPERT_TP", "1"), ("PAIRED", "1"), ("OVERLAP_ROWS", "1")])
            if worker_gates:
                defines.append(("WORKER_PAIRS", "1"))
                if sender_schedule >= 2:
                    defines.append(("EARLY_ROWS", "1"))
            if prompt_tp.pool.partner_sem is not None:
                defines.append(("STRIPE_PAIRS", "1"))
        defines.append(("GROUP_PROMPT", "1"))
        if batch_router:
            defines.append(("BATCH_ROUTER", "1"))
            if os.getenv("CASCADE_EXPERT_FACES", "1") == "1":
                defines.append(("EXPERT_FACES", "1"))
        if overlap_gate:
            assert long_prompt and batch_router and overlap_gate in (1, 2)
            defines.append(("OVERLAP_GATE", str(overlap_gate)))
        if grouped_shared:
            defines.append(("GROUPED_SHARED", str(grouped_shared)))
        if page_balance:
            assert not long_prompt and page_balance in (1, 2, 3) and shared_tail == 3 and batch_router
            assert ring_finish == 3 and line_exchange == 8 and relay_packet == 2 and not grouped_shared
            assert not carry_expert and not lookahead
            # Use explicit per-wave column owners, without skipping any
            # transfer on repeated IDs (neither carry bit set).
            defines.extend([("CARRY_EXPERT", "0"), ("PAGE_BALANCE", str(page_balance))])
        if expert_burst != 12:
            assert buffer_wave and expert_burst in (7, 14, 21, 28, 42)
            defines.append(("EXPERT_BURST", str(expert_burst)))
        if page_pack:
            assert not long_prompt and page_pack in (1, 2, 3) and shared_tail == 3 and batch_router
            assert ring_finish == 3 and line_exchange == 8 and not grouped_shared and not lookahead
            defines.append(("PAGE_PACK", str(page_pack)))
        if carry_expert:
            assert not long_prompt and shared_tail & 1 and carry_expert in (1, 2, 3)
            assert line_exchange == 8 and not lookahead and ablation is None
            defines.append(("CARRY_EXPERT", str(carry_expert)))
        if shared_tail:
            assert not long_prompt and buffer_wave and pair_shared and not sparse_exchange and shared_tail in (1, 2, 3)
            defines.append(("SHARED_TAIL", str(shared_tail)))
        if share_up:
            assert long_prompt and dense_tiles == 3 and share_up in (1, 2, 3)
            assert aux[0].dtype == ttnn.bfloat16
            defines.append(("SHARE_UP", str(share_up)))
        if local_relay:
            assert long_prompt and local_moves & 2 and local_relay in (1, 2, 3)
            assert not row_multicast and ablation is None and line_exchange == 8 and split == 4
            defines.append(("LOCAL_RELAY", str(local_relay)))
        if overlap_prefix:
            assert long_prompt and retain_down == 2 and parallel_bucket and not pipe_gather
            assert overlap_prefix in (1, 2, 3) and ablation is None
            defines.append(("OVERLAP_PREFIX", str(overlap_prefix)))
        if launch_tiles:
            defines.append(("LAUNCH_TILES", str(abs(launch_tiles))))
            if launch_tiles < 0:
                defines.append(("DIRECT_PREFIX", "1"))
        if peer_retire:
            assert early_scatter == 1 and ring_finish == 3 and local_relay == 2
            assert specs[7] == (12, ttnn.float32)
            defines.append(("PEER_RETIRE", "1"))
        if early_scatter:
            assert local_relay == 2 and long_prompt and reader_gather == 3 and batch_router
            assert early_scatter in (1, 2) and retain_down == 2 and not pipe_gather
            defines.append(("EARLY_SCATTER", str(early_scatter)))
        if row_offsets:
            assert long_prompt and local_moves & 1 and row_offsets in (1, 2, 3)
            defines.append(("ROW_OFFSETS", str(row_offsets)))
        if row_multicast:
            assert long_prompt and row_multicast in (1, 2)
            defines.append(("ROW_MULTICAST", str(row_multicast)))
        if ring_finish:
            assert line_exchange == 8 and split in (4, 5) and ring_finish in (1, 2, 3)
            assert not lookahead and not sparse_exchange and ablation is None
            if long_prompt and ring_finish & 1:
                assert local_relay == 2
            defines.append(("RING_FINISH", str(ring_finish)))
        if relay_packet:
            assert line_exchange == 8 and split in (4, 5) and relay_packet in (1, 2, 3, 4, 5, 6)
            defines.append(("RELAY_PACKET", str(relay_packet)))
        if reader_gather:
            assert long_prompt and local_moves == 3 and not pipe_gather and reader_gather in (1, 2, 3)
            assert dense_tiles == 3 and ablation is None and batch_router
            defines.append(("READER_GATHER", str(reader_gather)))
        if pipe_gather:
            assert long_prompt and (local_moves & 2) and retain_down == 2 and pipe_gather in (1, 2, 3)
            defines.append(("PIPE_GATHER", str(pipe_gather)))
        if dense_tiles:
            assert long_prompt and dense_tiles in (1, 2, 3) and buffer_wave
            defines.append(("DENSE_TILES", str(dense_tiles)))
        if retain_down:
            assert long_prompt and retain_down in (1, 2)
            defines.append(("RETAIN_DOWN", str(retain_down)))
        if parallel_bucket:
            assert long_prompt and route_pipeline
            defines.append(("PARALLEL_BUCKET", "1"))
        if local_moves:
            assert local_moves == 1 or long_prompt and local_moves in (2, 3)
            defines.append(("LOCAL_MOVES", str(local_moves)))
        if lookahead:
            defines.append(("LOOKAHEAD", "1"))
        if sparse_exchange:
            assert push_wave and not line_exchange and not long_prompt and sparse_exchange in (1, 2, 3)
            assert ablation is None
            defines.append(("SPARSE_EXCHANGE", str(sparse_exchange)))
        if line_exchange:
            assert push_wave and line_exchange in (3, 4, 5, 6, 7, 8)
            if line_exchange >= 6 and split:
                # A ring must have one direction from end to end.
                assert split in ((4, 5) if line_exchange == 8 else (2, 3))
            defines.append(("LINE_EXCHANGE", str(line_exchange)))
        if whole_experts is None:
            whole_experts = pair_shared and not long_prompt
        if schedule_workers is None:
            schedule_workers = 4 if whole_experts and batch_router else 1
        if schedule_workers != 1:
            assert whole_experts and batch_router and schedule_workers in (2, 4)
            defines.append(("SCHEDULE_WORKERS", str(schedule_workers)))
        if whole_experts:
            assert pair_shared and not long_prompt
            defines.append(("WHOLE_EXPERTS", "1"))
        if route_pipeline:
            defines.append(("PIPELINE_ROUTER", "1"))
            if partial_layout:
                assert partial_layout in (1, 2)
                defines.append(("PACK_NORM", str(partial_layout)))
        if ablation is not None:
            defines.append(("ABLATE_EXPERT", "1"))
        if long_prompt:
            defines.append(("LONG_PROMPT", str(blocks)))
            if independent_rows:
                assert blocks == 4 and batch_router and parallel_bucket and retain_down == 2
                defines.append(("SINGLE_PAGE_BUCKETS", "1"))
        if push_wave:
            defines.append(("PUSH_WAVE", "1"))
        if pair_shared:
            defines.append(("PAIR_SHARED", "1"))
    full_gqa = mode == "ATTENTION" and os.getenv("CASCADE_FUSED_GQA", "1") == "1"
    if full_gqa:
        defines.append(("CASCADE_FUSED_GQA", "1"))
    if paired_pv:
        assert full_gqa and attention_mode == 4 and specs[59] == (8, ttnn.bfloat16)
        defines.extend(pv_defines())
    if mode == "ATTENTION":
        unity = int(os.getenv("CASCADE_UNITY", "0"))
        if unity not in (0, 1, 2):
            raise ValueError("Expected CASCADE_UNITY 0, 1 (eight rows) or 2 (control)")
        if unity:
            defines.append(("CASCADE_UNITY", str(unity)))
    if full_cache:
        assert mode == "ATTENTION"
        defines.append(("BENCHMARK_FULL_CACHE", "1"))
    if routes is not None:
        if routes.shape[-1] == 128:
            assert prompt_groups and batch_router and not split_gate
            assert tuple(routes.shape) == (x.shape[-2], 128) and routes.dtype == ttnn.float32
            defines.append(("LOG_GATE_SCORES", "1"))
        else:
            defines.append(("LOG_ROUTES", "1"))
    configs = {
        "reader": ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0 if read_noc0 else ttnn.NOC.NOC_1
        ),
        "writer": ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1 if read_noc0 else ttnn.NOC.NOC_0
        ),
        "compute": ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            dst_full_sync_en=full_gqa or wide_mamba or bool(mamba_probe and mamba_probe & 256),
            math_approx_mode=False,
        ),
    }
    modes = list(modes) if modes else [ttnn.UnpackToDestMode.Default] * 64
    modes[7] = modes[8] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if paired_pv:
        modes[16] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if prompt_groups:
        modes[16] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if batch_router:
            modes[57] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if route_union or prompt_groups:
        modes[19] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if fp32_input:
        modes[0] = modes[49] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if collective is not None or prompt_tp is not None:
            modes[35] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if precise_tp:
        modes[34] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if wide_mamba:
        for i in (4, 12, 14, 18, 20, 21):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    configs["compute"].unpack_to_dest_mode = modes

    rms_multicast = 0
    pack_rms = False
    if collective is not None and batch <= 16 and mode in ("MAMBA", "MOE", "ATTENTION"):
        rms_multicast = int(os.getenv("CASCADE_RMS_MULTICAST", "0"))
        if rms_multicast not in (0, 1, 2):
            raise ValueError("Invalid decode RMS multicast mode")
        pack_rms = rms_multicast == 2 or os.getenv("CASCADE_PACK_RMS", "0") == "1"

    def descriptor(name, config, group, runtime):
        flags = defines
        if wide_mamba and name == "compute" and os.getenv("CASCADE_MAMBA_SOFTPLUS", "1") == "1":
            flags = [*flags, ("INP_FLOAT32", "1")]
        if name == "writer" and rms_multicast:
            flags = [*flags, ("RMS_MULTICAST", "1")]
        if name in ("writer", "compute") and pack_rms:
            flags = [*flags, ("PACK_RMS", "1")]
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / (name + ".cpp")),
            core_ranges=group,
            defines=flags,
            compile_time_args=(
                [xy(i, i) for i in range(10)] if name == "writer" or (share_up and name == "reader") else []
            ),
            runtime_args=runtime,
            config=config,
        )

    writers = None
    if split is None:
        # Split both the DRAM load and column multicast across the NoCs.
        mixed_prompt = prompt_groups and line_exchange == 4
        # B1 recurrent blocks place 4 of every 7 readers on NoC0.
        # The opposite writer streams the final 12 of 84 K tiles.
        split = int((mode == "LM_HEAD" or mixed_prompt or union_wave or (mode == "MAMBA" and batch == 1)) and read_noc0)
    if split:
        # Each core still has a dedicated read NoC. Keep the paired BRISC
        # on the opposite NoC so the read and write counters stay private.
        assert read_noc0
        if split in (2, 3, 4, 5):
            assert prompt_groups or union_wave or early_shared
            lanes = range(10)
            on_zero = {0, 2, 4, 5, 7, 9} if split in (2, 4) else set(lanes[::2])
            writers = [1 if (i % 10 if split < 4 else i // 10) in on_zero else 3 for i in range(100)]
        else:
            writers = [1 if (i % 7 < 4 if split == 1 else i < split) else 3 for i in range(100)]
        kernels = []
        for side in [0, 1]:
            subset = ttnn.RuntimeArgs()
            rectangles = []
            for y in range(10):
                column = 0
                while column < 10:
                    if writers[y * 10 + column] != 1 + 2 * side:
                        column += 1
                        continue
                    start = column
                    while column < 10 and writers[y * 10 + column] == 1 + 2 * side:
                        subset[column][y] = [y * 10 + column, *addresses]
                        column += 1
                    rectangles.append(ttnn.CoreRange(ttnn.CoreCoord(start, y), ttnn.CoreCoord(column - 1, y)))
            group = ttnn.CoreRangeSet(rectangles)
            for name, engine in [("reader", 1), ("writer", 0)]:
                cfg = ttnn.DataMovementConfigDescriptor(
                    processor=[ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1][engine],
                    noc=[ttnn.NOC.NOC_0, ttnn.NOC.NOC_1][side ^ (1 - engine)],
                )
                kernels.append(descriptor(name, cfg, group, subset))
        kernels.append(descriptor("compute", configs["compute"], cores, rt))
    else:
        kernels = [descriptor(name, config, cores, rt) for name, config in configs.items()]
    desc = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sem)
    if prompt_tp is not None:
        from .prompt_projection import _ring

        desc = _ring(
            prompt_tp,
            kernels,
            cbs,
            x.shape[-2] // 128,
            True,
            prompt_tp.pool.partner_sem is not None,
            worker_gates,
            sender_schedule,
            expert_writers=writers or [1] * 100,
        )
    tensors = [t for t in args if isinstance(t, ttnn.Tensor) and t is not output]
    if precise_tp or handoff or spill is not None:
        tensors.append(tp.pool.buf)
    if collective is not None:
        desc = collective.program(
            desc, site, fp32_input=fp32_input, writers=writers, reuse_skip=bool(handoff and fp32_input)
        )
    operands = tensors + [output]
    if commands is not None:
        commands.append((operands, desc))
    ttnn.generic_op(operands, desc)


def check(y, gold):
    y = y.float().flatten()
    gold = gold.float().flatten()
    gain = y.dot(gold) / gold.dot(gold)
    pcc = torch.corrcoef(torch.stack([y, gold]))[0, 1]
    rel = (y - gold).norm() / gold.norm()
    print(f"pcc={pcc:.8f} gain={gain:.7f} rel={rel:.7f} maxerr={(y-gold).abs().max():.6f}")
    assert pcc > 0.999 and rel < 0.03


def test_projection(mesh):
    weights = Weights()
    hidden = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)["hidden"][0, :32]
    gamma, w = weights.layer(0)
    # Include all 64 dt channels. Pad the final rank to match the 81-tile physical projection.
    matrix = torch.nn.functional.pad(w["in_proj.weight"].T, (0, 64))
    up = upload(mesh, matrix.reshape(2688, 4, 2592).transpose(0, 1), True)
    g = upload(mesh, gamma.expand(32, -1))
    x = upload(mesh, hidden)
    out = upload(mesh, torch.zeros(4, 32, 2592), True)
    print("Launching fused prologue")
    run(mesh, 1, "PROJECTION_ONLY", 81, x, g, up, None, out)
    result = torch.cat([ttnn.to_torch(t).view(32, -1) for t in ttnn.get_device_tensors(out)], 1)
    gold = torch.nn.functional.rms_norm(hidden, (2688,), gamma.float(), 1e-5) @ matrix.float()
    print(result[0, :8], gold[0, :8])
    check(result, gold)


if __name__ == "__main__":
    torch.set_num_threads(2)
    dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=16000000)
    try:
        test_projection(dev)
    finally:
        ttnn.close_mesh_device(dev)
