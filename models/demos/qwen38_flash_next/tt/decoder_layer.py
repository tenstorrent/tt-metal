# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One Qwen3.8-Flash-Next decoder layer on Blackhole Galaxy (mesh (8, 4)).

Reference: HF Qwen4ExpTextDecoderLayer. The residual is hc_count (4) streams kept concatenated as
h [1, 1, N, 4H] (4 x 2560 = 10240), carried into and out of the layer at full width:

  [PLE layer only] h = h + PLE(h, ngram(ids))            (a [N, 4H] term added to all four streams)
  x, g = attn_hyper_connection.pre(h)                     -> block input [N, H], per-stream gains
  y    = GDN(x) or gated attention with QSA(x)            (by layer_types)
  h    = attn_hyper_connection.post(h, y, g)              h_s += y * 2 g_s
  x, g = mlp_hyper_connection.pre(h)
  h    = mlp_hyper_connection.post(h, MoE(x), g)

Layout: each mesh row holds its own tokens, replicated over the row's 4 columns. The GDN / attention / MoE
blocks end in an all-reduce over the TP axis, so their outputs are full-width and replicated on the row, and the
hyper-connections and the PLE run locally on every chip: the layer adds no collective of its own.

PLE state (one user per mesh row): the n-gram token context of every row stays on the host (PLEUserState with
batch = mesh rows), the PLE conv history on the device (row-sharded, each row its own).

One user per chip (slot_users = the users of a mesh row, tt/slots.py): the row's residual holds its users' tokens
side by side (user c's segment c), forward(..., slots=SlotPass). The GDN and the PLE keep the row's users' state as
one batch (GDN: Qwen38GatedDeltaNet.init_users; PLE: the n-gram context of each user on the host, PLEUserState, and
the conv histories of all users in one TILE fp32 [users, 1, L, C] tensor per row, for the tiled decode conv): a
decode step runs each of them once for all the row's users, a prefill one user at a time. A user that does not take a
decode step keeps its GDN and PLE state (slots.DecodeKeep). The attention is Qwen38SlotAttention (each chip its own
user), and the hyper-connections and the MoE are per token as before.

Qwen36DecoderLayer (models/demos/blackhole/qwen36/tt/layer.py) is the structural analogue; its RMSNorms are
replaced here by the hyper-connections.
"""

import math
import os
from dataclasses import replace
from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.qwen36.utils.substate import substate
from models.demos.qwen38_flash_next.tt.attention import Qwen38Attention
from models.demos.qwen38_flash_next.tt.fused.boundary import GATHER, REDUCE, DecodeBoundary
from models.demos.qwen38_flash_next.tt.gdn import Qwen38GatedDeltaNet, load_gdn_weights
from models.demos.qwen38_flash_next.tt.hyper_connection import HyperConnection
from models.demos.qwen38_flash_next.tt.matmul_configs import decode_configs_in_layout
from models.demos.qwen38_flash_next.tt.moe import MoEConfig, Qwen38MoE
from models.demos.qwen38_flash_next.tt.ple import PLEConfig, Qwen38PLE
from models.demos.qwen38_flash_next.tt.ple_slots import ple_settle, ple_start_history, ple_write_parts, ple_write_slots
from models.demos.qwen38_flash_next.tt.ple_state import PLEUserState
from models.demos.qwen38_flash_next.tt.qsa_indexer import IndexerConfig
from models.demos.qwen38_flash_next.tt.row_split import zero_
from models.demos.qwen38_flash_next.tt.slot_attention import Qwen38SlotAttention
from models.demos.qwen38_flash_next.tt.slots import per_chip, per_chip_local
from models.demos.qwen38_flash_next.tt.spec_verify import (
    mixer_rollback_states,
    ple_rollback_states,
    verify_recorded_states,
)

# GDN, and gated attention with the QSA indexer (Qwen38Attention).
SUPPORTED_LAYER_TYPES = ("linear_attention", "indexed_attention")


def _sub(sd, name):
    """Weights of sub-module name, prefix stripped; a lazy checkpoint view stays lazy."""
    return sd.sub(f"{name}.") if hasattr(sd, "sub") else substate(sd, name)


def with_layout_decode_configs(cfg, slot_users):
    """cfg (MoEConfig or IndexerConfig) with its decode_matmul_configs switch kept only in the one-user-per-chip layout
    (matmul_configs.decode_configs_in_layout): the one-user-per-row layout keeps the default programs of the router,
    routed down, shared expert and QSA q/k matmuls whatever QWEN38_DECODE_MATMUL_CONFIGS says."""
    return replace(cfg, decode_matmul_configs=decode_configs_in_layout(cfg.decode_matmul_configs, slot_users))


def projection_decode_configs(args, slot_users):
    """Whether the GDN and one-user-per-chip attention projections run their DECODE_CONFIGS configs: the switch
    (args.decode_matmul_configs, QWEN38_DECODE_MATMUL_CONFIGS) in the one-user-per-chip layout
    (matmul_configs.decode_configs_in_layout), on the 2D mesh only. There qwen36 turns its own decode configs off
    (is_2d_tp clears proj_1d_decode); on a 1D mesh its _col_proj / _row_proj decode branches stay in charge."""
    qwen36_decode_configs_off = getattr(args, "is_2d_tp", False)
    enabled = decode_configs_in_layout(getattr(args, "decode_matmul_configs", False), slot_users)
    if not (enabled and qwen36_decode_configs_off):
        return False
    # The GDN out config replaces qwen36's _row_proj, skipping its DRAM-sharded branch (_out_sharded): it needs the
    # interleaved out weight qwen36 loads on the 2D mesh.
    assert getattr(args, "gdn_out_weight_memcfg", None) is None, "the GDN out decode config needs an interleaved weight"
    return True


def gdn_row_prefill():
    """The slot prefill runs a row's users' GDN in one pass (forward_prefill_users) unless
    QWEN38_GDN_ROW_PREFILL=0 (one pass per user, forward_prefill_rows)."""
    return os.environ.get("QWEN38_GDN_ROW_PREFILL", "1") != "0"


class Qwen38FlashNextDecoderLayer:
    # Whether verify passes run the one-user-per-chip attention's projections over all inputs at once (set in
    # __init__ for that attention from QWEN38_SPEC_GDN_SCAN; the other attentions have no verify pass).
    attention_verify_rows = False

    def __init__(
        self,
        mesh,
        args,
        sd,
        layer_idx,
        tt_ccl,
        ngram=None,
        cache_dir=None,
        indexer_cfg=None,
        multicore_router=None,
        gdn_decode_fused=None,
        slot_users=None,
        async_tp_reducer=None,
        max_tokens_per_row=None,
        fabric2d_buffers=None,
    ):
        """sd: this layer's HF weights relative to the layer (linear_attn.* or self_attn.*, mlp.*,
        attn_hyper_connection.*, mlp_hyper_connection.*, ple.*), e.g. args.checkpoint().layer(i).sub(f"layers.{i}.").
        ngram: the n-gram embedding (Qwen38NGramEmbedding) of a layer in args.ple_layer_ids, None elsewhere.
        cache_dir: device-weight cache directory of the layer (args.layer_cache_dir(i)).
        indexer_cfg: QSA indexer config of an attention layer; defaults to the model's (tests lower the budget).
        slot_users: one user per chip with this many users per mesh row (the mesh's columns); None: one user per
        mesh row (the earlier layout).
        gdn_decode_fused: GDN decode through the fused gdn_decode op; None takes args.gdn_decode_fused (default on),
        False runs the ttnn op chain instead.
        max_tokens_per_row: most tokens per mesh row of one forward (MoEConfig.sparse_max_tokens).
        fabric2d_buffers: the model's Fabric2dBuffers, shared by every MoE layer (None: the MoE allocates its own)."""
        if (layer_idx in args.ple_layer_ids) != (ngram is not None):
            raise ValueError(
                f"layer {layer_idx}: PLE layers are {args.ple_layer_ids}, n-gram embedding {'given' if ngram else 'missing'}"
            )
        self.mesh = mesh
        self.args = args
        self.layer_idx = layer_idx
        self.slot_users = slot_users
        # Flash-Next names its attention layers "indexed_attention" (QSA), so Qwen36ModelArgs'
        # is_full_attention_layer ("full_attention") does not apply.
        layer_type = args.attention_type_list[layer_idx]
        if layer_type not in SUPPORTED_LAYER_TYPES:
            raise ValueError(
                f"layer {layer_idx}: unsupported layer type {layer_type!r}, expected {SUPPORTED_LAYER_TYPES}"
            )
        self.is_linear = layer_type == "linear_attention"
        cache_dir = None if cache_dir is None else Path(cache_dir)

        self.ngram = ngram
        self.ple = self.ple_state = None
        if ngram is not None:
            # The PLE keeps one conv history per mesh row and PLE state, i.e. one user per row and state.
            assert args.max_batch_size == 1, "the PLE decode state holds one user per mesh row"
            self.ple = Qwen38PLE(
                mesh,
                PLEConfig.from_args(args),
                _sub(sd, "ple"),
                cache_dir=None if cache_dir is None else cache_dir / "ple",
            )
            self.ple.tap_chain = bool(getattr(args, "ple_tap_chain", False))  # run_config.PLE_TAP_CHAIN_ENV
            self.ple_state = PLEUserState.empty(
                ngram.cfg.eos_token_id, batch_size=mesh.shape[0], ngram_size=ngram.cfg.ngram_size
            )
            if slot_users is not None:
                # The users' n-gram contexts (host); their conv histories live in ple_history, batch u = user u. It
                # stays at one device address (a decode trace reads and writes it there): only in-place updates.
                self.ple_states = [
                    PLEUserState.empty(
                        ngram.cfg.eos_token_id, batch_size=mesh.shape[0], ngram_size=ngram.cfg.ngram_size
                    )
                    for _ in range(slot_users)
                ]
                cfg = self.ple.cfg
                self.ple_history = ttnn.from_torch(
                    torch.zeros(mesh.shape[0] * slot_users, 1, cfg.history_len, cfg.channels, dtype=torch.float32),
                    dtype=ttnn.float32,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensor2dMesh(mesh, dims=(0, None), mesh_shape=tuple(mesh.shape)),
                )  # [users, 1, L, C] TILE fp32 per mesh row
                # Verify passes over all inputs at once with the history in prefix slots (tt/ple_slots.py): the GDN's
                # switch (QWEN38_SPEC_GDN_SCAN, off by default: never ran on the Galaxy), one rule for every per-user
                # state. The ahead rows come with the model's slot selection (enable_ple_prefix_slots).
                self.ple_prefix_scan = getattr(args, "spec_gdn_scan", False)
                self._ple_ahead = None  # inputs 1 .. k of the last verify pass [users, 1, k, C] TILE fp32
                self._ple_selection = None  # the model's GdnSlotSelection

        def hc(name):
            return HyperConnection(
                mesh,
                args.dim,
                args.hc_count,
                args.hc_lowrank,
                _sub(sd, name),
                eps=args.norm_eps,
                cache_dir=None if cache_dir is None else cache_dir / name,
                fused=getattr(args, "hc_fused", False),
                fused_prefill=getattr(args, "hc_fused_prefill", False),
                read_v2=getattr(args, "hc_read_v2", False),
            )

        self.attn_hc = hc("attn_hyper_connection")
        self.mlp_hc = hc("mlp_hyper_connection")
        # The mixer -> MoE boundary as one call (QWEN38_FUSED_BOUNDARY, tt/fused/boundary.py); None: the write and the
        # read separately. The attention's output is gathered over the row (one user per chip), the GDN's all-reduced.
        self.boundary = (
            DecodeBoundary(mesh, REDUCE if self.is_linear else GATHER, tp_axis=args.tp_axis)
            if getattr(args, "boundary_fused", False)
            else None
        )

        tp_cache = None if cache_dir is None else cache_dir / "tp"
        if self.is_linear:
            # The DRAM-sharded GDN weights keep their layout in the cache files, and their shard width depends on the
            # readers per bank (QWEN38_GDN_DRAM_READERS): one cache directory per reader count.
            readers = getattr(args, "gdn_dram_readers", None)
            gdn_cache = tp_cache if tp_cache is None or not readers else cache_dir / f"tp_dram_r{readers}"
            tw = load_gdn_weights(mesh, _sub(sd, "linear_attn"), args, cache_dir=gdn_cache)
            decode_fused = getattr(args, "gdn_decode_fused", True) if gdn_decode_fused is None else gdn_decode_fused
            self.attention = Qwen38GatedDeltaNet(
                mesh,
                args,
                tw,
                tt_ccl,
                decode_fused=decode_fused,
                decode_matmul_configs=projection_decode_configs(args, slot_users),
                conv_fused=getattr(args, "gdn_conv_fused", True),
                norm_fused=getattr(args, "gdn_norm_fused", True),
                prefix_scan=getattr(args, "spec_gdn_scan", False),
            )
            if slot_users is not None:
                self.attention.init_users(slot_users)
        elif slot_users is not None:
            # Verify passes run the attention's projections over all their inputs' rows in one call each (P3): the
            # GDN's verify-rows switch (QWEN38_SPEC_GDN_SCAN, off by default: never ran on the Galaxy).
            self.attention_verify_rows = getattr(args, "spec_gdn_scan", False)
            self.attention = Qwen38SlotAttention(
                mesh,
                args,
                _sub(sd, "self_attn"),
                tt_ccl,
                cache_dir=None if cache_dir is None else cache_dir / "full",
                indexer_cfg=with_layout_decode_configs(indexer_cfg or IndexerConfig.from_args(args), slot_users),
                decode_matmul_configs=projection_decode_configs(args, slot_users),
            )
        else:
            self.attention = Qwen38Attention(
                mesh,
                args,
                _sub(sd, "self_attn"),
                tt_ccl,
                cache_dir=tp_cache,
                indexer_cfg=with_layout_decode_configs(indexer_cfg or IndexerConfig.from_args(args), slot_users),
            )

        # Explicit override for Galaxy tests and demo entry points; default stays standard.
        router_enabled = getattr(args, "moe_multicore_router", False) if multicore_router is None else multicore_router
        self.moe = Qwen38MoE(
            mesh,
            with_layout_decode_configs(
                MoEConfig.from_args(args, multicore_router=router_enabled, sparse_max_tokens=max_tokens_per_row),
                slot_users,
            ),
            _sub(sd, "mlp"),
            cache_dir=None if cache_dir is None else cache_dir / "mlp",
            async_tp_reducer=async_tp_reducer,
            fabric2d_buffers=fabric2d_buffers,
        )

    def reset_state(self):
        """New sequence: clear the GDN recurrent / conv state or the attention KV and indexer key caches, and the
        PLE n-gram context and conv history (one user per chip: every user's, in place)."""
        self.attention.reset_state()
        if self.ple_state is not None:
            self.ple_state.reset(self.ngram.cfg.eos_token_id)
        if self.ple is not None and self.slot_users is not None:
            for state in self.ple_states:
                state.reset(self.ngram.cfg.eos_token_id)
            zero = ttnn.zeros_like(self.ple_history)
            ttnn.copy(zero, self.ple_history)
            ttnn.deallocate(zero)

    def restart_users(self, new):
        """New users in the slots new (bool [rows, cols]): their GDN state and PLE context / history start over."""
        new = torch.as_tensor(new, dtype=torch.bool)
        if self.is_linear and new.any() and gdn_row_prefill():
            self.attention.restart_users(new)
        for c in range(self.slot_users):
            if not new[:, c].any():
                continue
            if self.is_linear and not gdn_row_prefill():
                self.attention.restart_rows(c, new[:, c])
            if self.ple is not None:
                self.ple_states[c].restart_rows(self.ngram.cfg.eos_token_id, new[:, c])
        if self.ple is not None and new.any():
            # The new users' conv histories become zero, every other user's stays (exact: x * 1, x * 0), in place.
            rows, cols = self.mesh.shape
            keep = (~new).float()[:, None, :, None, None, None].expand(rows, cols, self.slot_users, 1, 1, 1)
            keep = per_chip_local(self.mesh, keep, ttnn.float32)  # [users, 1, 1, 1] per chip, its row's users
            kept = ttnn.multiply(self.ple_history, keep)
            ttnn.deallocate(keep)
            ttnn.copy(kept, self.ple_history)
            ttnn.deallocate(kept)

    def begin_slot_split(self, c):
        """A row-split prefill of a new user in column c (Qwen38FlashNextModel.prefill_slot_split): its GDN state starts
        from zeros, and the PLE runs on the one-user-per-row state (ple_state) until end_slot_split moves it into the
        user's slot."""
        if self.is_linear:
            self.attention.begin_split_user(c)
        if self.ple is not None:
            # The split's PLE conv history stays allocated (the last step copies the decode history into it in place,
            # a fixed address for a captured step); the split steps never read it (their history comes from halos).
            self.ple_state.reset(self.ngram.cfg.eos_token_id, release_device=False)

    def end_slot_split(self, c, completed=True):
        """After the last row-split step: the GDN state, the n-gram context and the PLE conv history into column c's
        slot (every mesh row gets the same; the user's own row is the one that decodes).
        completed=False (a step failed; the model frees the slot): the GDN state attributes are still restored, but
        nothing of the PLE moves into the slot (its conv history may not exist yet). The split's buffers stay
        allocated."""
        if self.is_linear:
            self.attention.end_split_user(c)
        if self.ple is None:
            return
        if not completed:
            # A failed split: nothing of the PLE moves into the slot; its host state is reset. The split's device
            # buffers (halo carry, conv history) stay allocated for the next split, which zeroes / rewrites them in
            # place (fixed addresses a captured split step holds, split_trace.py).
            self.ple_state.reset(self.ngram.cfg.eos_token_id, release_device=False)
            return
        if self.ple_state.conv_history is None:
            raise RuntimeError("end_slot_split: the split completed without a PLE conv history (last step not run)")
        state = self.ple_states[c]
        state.token_context = self.ple_state.token_context.clone()
        if state.conv_history is not None:
            ttnn.deallocate(state.conv_history)
        state.conv_history = ttnn.clone(self.ple_state.conv_history)  # the split's buffer stays for the next one
        self._put_history(c)  # consumes the copy

    # ---- Prefix-cache snapshots (tt/prefix_cache.py) ----

    def init_snapshots(self, size):
        """A pool of `size` snapshots per user of this layer's resumable state (allocated once, before any decode
        trace): the GDN recurrent state and conv carry, the PLE conv history. The attention KV needs none (the chip
        keeps it) and the PLE n-gram context is rebuilt from the prompt (resume_ngram)."""
        if self.is_linear:
            self.attention.init_snapshots(size)
        self._ple_snapshots = None
        if self.ple is not None:
            cfg = self.ple.cfg
            self._ple_snapshots = [
                [
                    ttnn.from_torch(  # as one user's batch of ple_history: TILE fp32 [1, 1, L, C]
                        torch.zeros(1, 1, cfg.history_len, cfg.channels, dtype=torch.float32),
                        dtype=ttnn.float32,
                        layout=ttnn.TILE_LAYOUT,
                        device=self.mesh,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                    )
                    for _ in range(size)
                ]
                for _ in range(self.slot_users)
            ]

    def snapshot_bytes(self):
        """Device bytes of one snapshot entry of one user, per chip."""
        total = self.attention.snapshot_bytes() if self.is_linear else 0
        if self.ple is not None:
            rows = math.ceil(self.ple.cfg.history_len / ttnn.TILE_SIZE)
            cols = math.ceil(self.ple.cfg.channels / ttnn.TILE_SIZE)
            tiles = rows * cols
            total += tiles * ttnn.TILE_SIZE * ttnn.TILE_SIZE * 4  # TILE fp32
        return total

    def _select_history(self, dst, src, rows):
        """TILE fp32 [1, 1, L, C] dst := src on the mesh rows `rows`, dst elsewhere (exact: x * 1 + y * 0) -> the new
        tensor (the caller owns it; dst and src are unchanged)."""
        on = self._row_values(torch.as_tensor(rows).float(), ttnn.float32)
        off = self._row_values((~torch.as_tensor(rows)).float(), ttnn.float32)
        new_part = ttnn.multiply(src, on)
        old_part = ttnn.multiply(dst, off)
        out = ttnn.add(new_part, old_part)
        for t in (on, off, new_part, old_part):
            ttnn.deallocate(t)
        return out

    def save_snapshot(self, c, rows, entry):
        """Snapshot user c's state into its pool entry `entry` on the mesh rows `rows` (bool [rows]).

        Reads user c's PLE conv history straight from ple_history, so it must run where ple_history is authoritative
        for c: between slot passes (the model saves after each prefill pass), never between a _take_history(c) and its
        _put_history(c), and never during a row split of c (its history is in ple_state until end_slot_split; the
        row-split prefill saves no snapshots)."""
        if self.is_linear:
            self.attention.save_rows(c, rows, entry)
        if self.ple is not None:
            assert self.ple_states[c].conv_history is None, f"save_snapshot: user {c}'s history is taken, not put back"
            dst = self._ple_snapshots[c][entry]
            h = self.ple_history  # [users, 1, L, C]: batch c is user c
            hist = ttnn.slice(h, (c, 0, 0, 0), (c + 1, 1, h.shape[-2], h.shape[-1]))
            out = self._select_history(dst, hist, rows)
            ttnn.copy(out, dst)
            for t in (hist, out):
                ttnn.deallocate(t)

    def restore_snapshot(self, c, rows, entry):
        """User c's state from its pool entry `entry` on the mesh rows `rows`; the other rows keep theirs."""
        if self.is_linear:
            self.attention.restore_rows(c, rows, entry)
        if self.ple is not None:
            self._take_history(c)
            state = self.ple_states[c]
            restored = self._select_history(state.conv_history, self._ple_snapshots[c][entry], rows)
            ttnn.deallocate(state.conv_history)
            state.conv_history = restored
            self._put_history(c)  # consumes it

    def resume_ngram(self, c, contexts):
        """Resumed users of column c: {mesh row: the n-gram context at the resume position (its ngram_size - 1
        prompt tokens before it)}."""
        if self.ple is None:
            return
        state = self.ple_states[c]
        for r, context in contexts.items():
            state.token_context[r] = torch.as_tensor(context, dtype=torch.long)

    def _take_history(self, c):
        """User c's conv history out of ple_history, as its PLEUserState's [1, 1, L, C] TILE fp32 (a copy)."""
        h = self.ple_history
        self.ple_states[c].conv_history = ttnn.slice(h, (c, 0, 0, 0), (c + 1, 1, h.shape[-2], h.shape[-1]))

    def _put_history(self, c):
        """User c's PLEUserState history back into batch c of ple_history, in place (a decode trace reads it there):
        a tile page copy (slot c, direct offset 0), the same program for every user (the slot is a runtime arg)."""
        state = self.ple_states[c]
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            self.ple_history, state.conv_history, c, 0, 1, 0, 0, direct_offset=True
        )
        ttnn.deallocate(state.conv_history)
        state.conv_history = None

    def _row_values(self, values, dtype):
        """values [rows, *shape] -> one value per mesh row (the same on the row's columns), TILE [1, 1, *shape]."""
        values = torch.as_tensor(values)
        cols = self.mesh.shape[1]
        per_device = values[:, None].expand(values.shape[0], cols, *values.shape[1:]).contiguous()
        return per_chip(self.mesh, per_device, dtype, layout=ttnn.TILE_LAYOUT)

    def _segments(self, x, n):
        """Row tensor [1, 1, users * n, W] -> the users' [1, 1, n, W]."""
        return [ttnn.slice(x, (0, 0, c * n, 0), (1, 1, (c + 1) * n, x.shape[-1])) for c in range(self.slot_users)]

    def _join(self, parts):
        """Users' segments [1, 1, n, W] -> [1, 1, users * n, W]. A None part (a user that takes no part in the pass,
        its tokens unused) becomes zeros like the computed ones."""
        real = next(p for p in parts if p is not None)
        parts = [ttnn.zeros_like(real) if p is None else p for p in parts]
        out = ttnn.concat(parts, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for p in parts:
            ttnn.deallocate(p)
        return out

    def _ple_slots(self, h, slots):
        """PLE term of every user's segment, each with its own n-gram context and conv history. Decode: all the row's
        users in one PLE call (their histories in ple_history); verify: that per input, in order (VerifyPass);
        prefill: one user at a time."""
        if slots.mode == "decode":
            return self._ple_decode_users(h, slots)
        if slots.mode == "verify" and self.ple_scan_ready:
            return self._ple_verify_rows(h, slots)
        if slots.mode == "verify":
            parts = []
            for t, step in enumerate(slots.steps):
                h_t = slots.token_rows(h, t)
                parts.append(self._ple_decode_users(h_t, step))
                ttnn.deallocate(h_t)
                slots.record(t, ple_rollback_states(self))
            return self._concat_rows(parts)
        n = slots.n_tokens
        hist = self.ple.cfg.history_len
        parts = []
        for c, h_c in enumerate(self._segments(h, n)):
            state, ids = self.ple_states[c], slots.ids[:, c]
            if slots.valid[:, c].any():
                self._take_history(c)
                valid = slots.valid[:, c]
                prepared = getattr(slots, "ple_inputs", None)
                if prepared is not None and self.layer_idx in prepared:
                    emb = prepared[self.layer_idx][c]
                    owns_emb = False
                else:
                    emb = state.ngram_forward_rows(self.ngram, ids, valid)
                    owns_emb = True
                # Next history: the hist inputs up to each row's last valid token ([history | chunk] rows v .. v+hist).
                prepared_selectors = getattr(slots, "ple_selectors", None)
                if prepared_selectors is not None and self.layer_idx in prepared_selectors:
                    select = prepared_selectors[self.layer_idx][c]
                    owns_select = False
                else:
                    sel = torch.zeros(valid.shape[0], hist, hist + n)
                    for r, v in enumerate(valid.tolist()):
                        sel[r, torch.arange(hist), v + torch.arange(hist)] = 1.0
                    select = self._row_values(sel, ttnn.bfloat16)  # [1, 1, hist, hist + n] per row
                    owns_select = True
                parts.append(state.ple_forward(self.ple, h_c, emb, history_select=select))
                if owns_select:
                    ttnn.deallocate(select)
                if owns_emb:
                    ttnn.deallocate(emb)
                self._put_history(c)
            else:  # no row of this user takes part: its tokens are unused
                parts.append(None)
            ttnn.deallocate(h_c)
        return self._join(parts)

    # ------------------------------------------------- PLE verify over all rows, history in prefix slots
    @property
    def ple_scan_ready(self):
        """Whether verify passes run the PLE over all rows (switched on and slots given, enable_ple_prefix_slots)."""
        return getattr(self, "ple_prefix_scan", False) and getattr(self, "_ple_ahead", None) is not None

    def enable_ple_prefix_slots(self, selection, ahead_blocks):
        """The ahead rows of ahead_blocks inputs per user (zeros, allocated once, grown only before any trace: the
        model checks) and the model's slot selection. Nothing without the switch."""
        if not getattr(self, "ple_prefix_scan", False):
            return
        assert not self._ple_pending(), "growing the PLE prefix slots: settle first"
        self._ple_selection = selection
        if self._ple_ahead is not None and self._ple_ahead.shape[-2] >= ahead_blocks:
            return
        if self._ple_ahead is not None:
            ttnn.deallocate(self._ple_ahead)
        users, _, _, channels = self.ple_history.shape
        self._ple_ahead = ttnn.from_torch(
            torch.zeros(self.mesh.shape[0] * users, 1, ahead_blocks, channels, dtype=torch.float32),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, dims=(0, None), mesh_shape=tuple(self.mesh.shape)),
        )

    def _ple_pending(self):
        selection = getattr(self, "_ple_selection", None)
        return selection is not None and selection.pending

    def settle_ple_slots(self):
        """Every user's history from its selected slot into ple_history (the model writes sel = 0 afterwards)."""
        if self.ple_scan_ready:
            sel = self._ple_selection
            ple_settle(ttnn, self.ple_history, self._ple_ahead, sel.ple_sel, sel.slots)

    def ple_slot_bytes(self):
        """Device bytes of the ahead rows per chip (logical; 0 without)."""
        if getattr(self, "_ple_ahead", None) is None:
            return 0
        users, _, rows, channels = self._ple_ahead.shape
        return users * rows * channels * 4

    def _ple_verify_rows(self, h, slots):
        """A verify pass's PLE over all its rows in one call: each user's history at its slot (ple_start_history), the
        PLE of every input (PLE.forward_rows), the history after input 0 and the inputs 1 .. n - 1 into the slots. The
        users that do not take the step keep their history; a user's padding inputs (fewer drafts) are never selected
        (sel <= its kept inputs - 1). Nothing is recorded for the rollback."""
        n, sel = slots.n_tokens, self._ple_selection
        stacked = getattr(slots, "ple_rows", None)  # every input's rows at once (chip rows), owned by the pass
        if stacked is not None:
            emb = stacked[self.layer_idx]  # [1, 1, n * users, E]: the concat below, already made
        else:
            emb = ttnn.concat([step.ngram[self.layer_idx] for step in slots.steps], dim=2)  # [1, 1, n * users, E]
        masks = getattr(slots, "ple_masks", None)  # made once per pass (Qwen38FlashNextModel._verify_pass)
        start = ple_start_history(ttnn, self.ple_history, self._ple_ahead, sel.ple_sel, sel.slots, masks=masks)
        injection, ext = self.ple.forward_rows(h, emb, start, n)
        if stacked is None:
            ttnn.deallocate(emb)
        keep = slots.steps[0].keep
        if isinstance(ext, tuple):  # the tap chain's parts (PLE.tap_chain): the history after input 0, the later inputs
            after_first, later = ext
            ple_write_parts(ttnn, after_first, later, self.ple_history, self._ple_ahead, start, keep)
            for t in (after_first, later):
                if t is not None:
                    ttnn.deallocate(t)
        else:
            ple_write_slots(ttnn, ext, self.ple_history, self._ple_ahead, start, n, keep)
            ttnn.deallocate(ext)
        ttnn.deallocate(start)
        return injection

    def decode_ngram(self, ids, active):
        """The n-gram embeddings of one decode token per user -> [1, 1, users, E] per mesh row (user u's in row u).
        ids int [rows, users]; active bool [rows, users]: only these users' n-gram contexts advance."""
        return ttnn.to_device(self.decode_ngram_host(ids, active), self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def decode_ngram_values(self, ids, active):
        """The n-gram embeddings of one decode token per user as host values -> bf16 [rows, users, E] (user u's in
        column u); only the active users' n-gram contexts advance. One lookup for every user of the mesh (the table
        gather costs per call, not per row): users stacked column by column, as their contexts are kept."""
        ids = torch.as_tensor(ids, dtype=torch.long)
        rows, cols = ids.shape
        tokens = ids.T.reshape(cols * rows, 1)  # column c's users at [c * rows, (c + 1) * rows)
        contexts = torch.cat([state.token_context for state in self.ple_states], dim=0)
        emb, context = self.ngram.forward_host(tokens, previous_context=contexts)  # [cols * rows, 1, E]
        for c, state in enumerate(self.ple_states):
            step = torch.as_tensor(active[:, c], dtype=torch.bool)
            state.token_context[step] = context[c * rows : (c + 1) * rows][step].to(torch.long)
        return emb.reshape(cols, rows, emb.shape[-1]).transpose(0, 1).contiguous().to(torch.bfloat16)

    def decode_ngram_host(self, ids, active):
        """decode_ngram as a host tensor (mesh-mapped, TILE)."""
        return ttnn.from_torch(
            self.decode_ngram_values(ids, active)[:, None].contiguous(),  # [rows, 1, users, E]
            dtype=self.ngram.dtype if self.ngram.dtype is not None else ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, dims=(0, None), mesh_shape=tuple(self.mesh.shape)),
        )

    def _ple_decode_users(self, h, slots):
        """Decode PLE of the row's users: h [1, 1, users, 4H] (user u's token in row u) -> injection, same shape.
        The n-gram embeddings are the step's input (slots.ngram, decode_ngram); a user that does not take the step
        keeps its conv history (slots.keep)."""
        assert not self._ple_pending(), "a decode step reads the live PLE history: settle the prefix slots first"
        emb = slots.ngram[self.layer_idx]  # [1, 1, users, E], owned by the step's inputs
        injection, next_history = self.ple.forward(h, emb, history_users=self.ple_history)
        keep = slots.keep
        if keep is not None:  # exact select (x * 1 + y * 0) of the users' histories, TILE fp32
            new_part = ttnn.multiply(next_history, keep.ple)
            old_part = ttnn.multiply(self.ple_history, keep.ple_hold)
            ttnn.deallocate(next_history)
            next_history = ttnn.add(new_part, old_part)
            ttnn.deallocate(new_part)
            ttnn.deallocate(old_part)
        ttnn.copy(next_history, self.ple_history)  # in place: a decode trace reads it there
        ttnn.deallocate(next_history)
        return injection

    def _concat_rows(self, parts):
        out = ttnn.concat(parts, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for t in parts:
            ttnn.deallocate(t)
        return out

    def _attend_verify(self, x, slots):
        """A verify pass (VerifyPass) -> [1, 1, n * cols, dim]: the fused GDN in one call over every input's rows
        (Qwen38GatedDeltaNet.forward_verify_row: only the conv window and the recurrence go token by token); the
        attention as its decode of each input in order, on its token-major rows, with its projections over all rows in
        one call each when attention_verify_rows (Qwen38SlotAttention.forward_verify_rows), or its whole block over all
        rows with the block sum in prefix slots when attention_scan_ready (forward_verify_slots, P4: nothing recorded);
        the unfused GDN per input. The state after each input is recorded for the rollback."""
        if self.is_linear and self.attention.decode_fused:  # one call: the projections take every input's rows
            return self.attention.forward_verify_row(
                x, slots.steps[0].keep, slots.n_tokens, lambda t: slots.record(t, verify_recorded_states(self))
            )
        if not self.is_linear and self.attention_scan_ready:  # the whole block over every input's rows (P4)
            return self.attention.forward_verify_slots(x, slots.attention_rows)
        if not self.is_linear and self.attention_verify_rows:  # the projections over every input's rows (P3)
            return self.attention.forward_verify_rows(
                x, slots.steps, lambda t: slots.record(t, mixer_rollback_states(self))
            )
        parts = []
        for t, step in enumerate(slots.steps):
            x_t = slots.token_rows(x, t)
            if self.is_linear:
                y = self.attention.forward_decode_row(x_t, step.keep)
                y = ttnn.reshape(y, (1, 1, y.shape[-2], y.shape[-1]))
            else:
                y = self.attention.forward_decode_slots(
                    x_t, step.cos, step.sin, step.rows, step.positions, step.active, qsa=step.qsa
                )
            ttnn.deallocate(x_t)
            parts.append(y)
            slots.record(t, mixer_rollback_states(self))
        return self._concat_rows(parts)

    @property
    def attention_scan_ready(self):
        """Whether verify passes run this attention layer's whole block over all rows (P4: the switch, and the block sum's
        prefix slots, enable_attention_prefix_slots; the MTP head's layer never gets them, see there)."""
        return getattr(self, "attention_verify_rows", False) and self.attention.indexer.prefix_ready

    def enable_attention_prefix_slots(self, selection, ahead_blocks):
        """The QSA block sum's prefix slots (SlotQSAIndexer.enable_prefix_slots); nothing without the switch."""
        if not getattr(self, "attention_verify_rows", False):
            return
        self.attention.reset_state()  # the live sum the slots extend (allocated once)
        self.attention.indexer.enable_prefix_slots(selection, ahead_blocks)

    def _attend_slots(self, x, slots):
        """The block for one user per chip: GDN per user segment, or Qwen38SlotAttention."""
        if slots.mode == "verify":
            return self._attend_verify(x, slots)
        if not self.is_linear:
            if slots.mode == "prefill":
                return self.attention.forward_prefill_slots(x, slots.cos, slots.sin, slots.chunk)
            return self.attention.forward_decode_slots(
                x, slots.cos, slots.sin, slots.rows, slots.positions, slots.active, qsa=slots.qsa
            )
        if slots.mode == "decode":  # all the row's users in one call
            y = self.attention.forward_decode_row(x, slots.keep)
            return ttnn.reshape(y, (1, 1, y.shape[-2], y.shape[-1]))
        n = slots.n_tokens
        prepared_gdn = getattr(slots, "gdn_inputs", None)
        layer_inputs = prepared_gdn.get(self.layer_idx, {}) if prepared_gdn is not None else {}
        batched = layer_inputs.get("batched")
        if batched is not None:
            return self.attention.forward_prefill_users(x, slots.valid, prepared=batched)

        if gdn_row_prefill() and not getattr(
            slots, "force_prepared_gdn", False
        ):  # every user of the row in one pass (Qwen38GatedDeltaNet.forward_prefill_users)
            return self.attention.forward_prefill_users(x, slots.valid)
        parts = []
        for c, x_c in enumerate(self._segments(x, n)):
            if slots.valid[:, c].any():
                prepared_gdn = getattr(slots, "gdn_inputs", None)
                layer_inputs = prepared_gdn.get(self.layer_idx, {}) if prepared_gdn is not None else {}
                y = self.attention.forward_prefill_rows(x_c, c, slots.valid[:, c], prepared=layer_inputs.get(c))
            else:
                y = None
            ttnn.deallocate(x_c)
            parts.append(None if y is None else ttnn.reshape(y, (1, 1, y.shape[-2], y.shape[-1])))
        return self._join(parts)

    def _ple(self, h, ple_input_ids, valid_len=None, pending_ngram=None):
        """Compute PLE using synchronous or prefetched N-gram embeddings."""
        persistent_emb = getattr(self, "_precomputed_ngram", None)
        if persistent_emb is not None:
            emb = persistent_emb
        elif pending_ngram is None:
            emb = self.ple_state.ngram_forward(self.ngram, ple_input_ids, valid_len)
        else:
            host_embeddings, next_context = pending_ngram.result()
            if valid_len is not None:
                ids = torch.as_tensor(ple_input_ids, dtype=torch.long, device="cpu")
                context_len = next_context.shape[1]
                next_context = torch.cat([self.ple_state.token_context, ids[:, :valid_len]], dim=1)[
                    :, -context_len:
                ].clone()
            emb = self.ngram._upload(host_embeddings)
            self.ple_state.token_context = next_context

        try:
            return self.ple_state.ple_forward(self.ple, h, emb, valid_len=valid_len)
        finally:
            if persistent_emb is None:
                ttnn.deallocate(emb)

    def _ple_split_host(self, step):
        """Host side of a row-split step's PLE: after the last step, the n-gram context decode continues from."""
        if step.is_last:
            self.ple_state.token_context = step.final_context(
                self.ngram.cfg.ngram_size - 1, self.ngram.cfg.eos_token_id
            )

    def split_host_effects(self, step):
        """Everything a row-split step changes on the host (no device work): what a trace replay of the step must
        still do (split_trace.py). The eager step does the same from inside its forward."""
        if self.ple is not None:
            self._ple_split_host(step)
        if not self.is_linear:
            self.attention.indexer.split_advance(step)

    def _ple_split(self, h, row_ids, step):
        """PLE term of a row-split prefill step (tt/row_split.py). row_ids [mesh rows, C]: each row's token ids; the
        n-gram context and the conv history of each row come from the tokens / inputs just before its chunk."""
        split = step.mesh_split

        def ngram_host(s):  # the step's row ids and the n-gram context before each row's chunk
            context = s.row_context(self.ngram.cfg.ngram_size - 1, self.ngram.cfg.eos_token_id)
            host, _ = self.ngram.forward_host(s.row_ids(), previous_context=context)  # [rows, C, E]
            return host.reshape(host.shape[0], 1, host.shape[1], host.shape[2])  # as ngram.forward uploads it

        # This layer's n-gram embeddings into its persistent step input (not freed here).
        emb_dtype = self.ngram.dtype if self.ngram.dtype is not None else ttnn.bfloat16
        emb = step.input(("ngram", self.layer_idx), ngram_host, emb_dtype)
        carry = getattr(self, "_ple_carry", None)
        if step.is_first and carry is not None:
            zero_(carry)  # sequence start: zeros before position 0 (in place: a fixed address for a captured step)
        halos = []

        def history(x_rm):
            # The conv's L inputs before each row's chunk: row r - 1's last L (the carry on row 0).
            n, ch = x_rm.shape[-2], x_rm.shape[-1]
            L = self.ple.cfg.history_len
            tail = ttnn.to_layout(ttnn.slice(x_rm, (0, 0, n - L, 0), (1, 1, n, ch)), ttnn.TILE_LAYOUT)
            if getattr(self, "_ple_carry", None) is None or tuple(self._ple_carry.shape) != tuple(tail.shape):
                if getattr(self, "_ple_carry", None) is not None:
                    ttnn.deallocate(self._ple_carry)
                assert step.is_first, "the PLE halo carry changed shape inside a prompt"
                self._ple_carry = ttnn.zeros_like(tail)  # allocated once, then zeroed / advanced in place
            halo = split.halo(tail, self._ple_carry)  # advances the carry in place
            ttnn.deallocate(tail)
            halos.append(ttnn.to_layout(halo, ttnn.ROW_MAJOR_LAYOUT))
            ttnn.deallocate(halo)
            return halos[-1]

        # In the last step, next_history = the L conv inputs before position last_valid of each row's chunk (a one-hot
        # selection of [history | chunk], a step input); the row holding the prompt's last token has the decode history.
        # A one-hot pick (a step input) is exact for bf16 [history | chunk]; another dtype keeps the slice at the host
        # value last_valid (ple._conv resolves the callable once the dtype is known).
        select = valid = None
        if step.is_last:
            L = self.ple.cfg.history_len
            valid = step.last_valid

            def select(joined):
                if joined.dtype != ttnn.bfloat16:
                    assert not step.capturing, "a traced split step needs a bf16 PLE conv (one-hot history pick)"
                    return None
                return step.window_select("ple_history_select", L, L + step.chunk, lead=1)

        injection, next_history = self.ple.forward(
            hyper_input=h, ngram_embeddings=emb, history=history, valid_len=valid, history_select=select
        )
        for t in halos:
            ttnn.deallocate(t)
        if step.is_last:
            # The decode history in the format the PLE's decode expects (persistent TILE fp32 with the tiled conv,
            # as Qwen38PLE._conv returns it; ROW_MAJOR otherwise).
            window = (
                next_history
                if next_history.layout == ttnn.TILE_LAYOUT
                else ttnn.to_layout(next_history, ttnn.TILE_LAYOUT)
            )
            picked = split.select_row(window, step.last_row_onehot(window.dtype))
            if window is not next_history:
                ttnn.deallocate(window)
            if getattr(self.ple, "use_tiled_conv", False):
                history = self.ple._to_tiled_fp32_history(picked)  # consumes picked if converted
            else:
                history = ttnn.to_layout(picked, ttnn.ROW_MAJOR_LAYOUT)
                ttnn.deallocate(picked)
            if self.ple_state.conv_history is None:
                # The first split prompt: the split's history buffer is allocated here, so that this eager step runs
                # the same in-place copy as a captured last step (a capture must not compile it: split_trace.py).
                self.ple_state.conv_history = ttnn.allocate_tensor_on_device(
                    history.shape, history.dtype, history.layout, self.mesh, history.memory_config()
                )
            self.ple_state.keep_history(history)  # in place when the shape matches (a captured decode trace's address)
            if not step.capturing:
                self._ple_split_host(step)
        ttnn.deallocate(next_history)
        return injection

    def _attend(
        self,
        x,
        mode,
        cos,
        sin,
        position_tensor,
        position,
        chunk_size,
        valid_len,
        start,
        runtime_kv_positions=None,
        runtime_indexer_key_positions=None,
        runtime_indexer_block_positions=None,
        split=None,
        cos_full=None,
        sin_full=None,
    ):
        if split is not None:  # row-split prefill step
            if self.is_linear:
                return self.attention.forward_prefill_split(x, split)
            # Full-head tables only when the model built them (full_head_rope); the one-user-per-chip attention
            # (Qwen38SlotAttention) keeps the partial RoPE and takes no such arguments.
            full = {} if cos_full is None else {"cos_full": cos_full, "sin_full": sin_full}
            return self.attention.forward_prefill_split(x, cos, sin, split, **full)
        if self.is_linear:
            if mode == "prefill":  # continues from the previous chunk's state (start > 0) or from reset_state
                return self.attention.forward_prefill(x, chunk_size=chunk_size, valid_len=valid_len, capture_state=True)
            return self.attention.forward_decode(x)
        if mode == "prefill":
            return self.attention.forward_prefill(
                x,
                cos,
                sin,
                valid_len,
                start=start,
                runtime_kv_positions=runtime_kv_positions,
                runtime_indexer_key_positions=runtime_indexer_key_positions,
                runtime_indexer_block_positions=runtime_indexer_block_positions,
                cos_full=cos_full,
                sin_full=sin_full,
            )
        return self.attention.forward_decode(
            x, position_tensor, cos, sin, pos=position, cos_full=cos_full, sin_full=sin_full
        )

    def forward(
        self,
        h,
        mode="decode",
        cos=None,
        sin=None,
        position_tensor=None,
        position=None,
        ple_input_ids=None,
        chunk_size=128,
        valid_len=None,
        start=0,
        pending_ngram=None,
        runtime_kv_positions=None,
        slots=None,
        runtime_indexer_key_positions=None,
        runtime_indexer_block_positions=None,
        split=None,
        cos_full=None,
        sin_full=None,
    ):
        """h [1, 1, N, 4H] (N = sequence length in prefill, users in decode) -> new residual [1, 1, N, 4H].
        cos / sin / position_tensor: RoPE tables (tt/rope.py) and decode positions (attention layers only).
        cos_full / sin_full: the attention's full-head RoPE tables (tt/attention.py full_head_tables of cos / sin),
        optional: the attention builds them when not given.
        position: the host value of position_tensor in decode, checked against the QSA indexer's own count (optional).
        ple_input_ids: host token ids [mesh rows, N] (PLE layer only). The caller keeps ownership of h.
        valid_len: prefill only, the first valid_len of the N tokens are real and the rest right padding (None: all
        real); every block keeps the padding out of the real outputs and of the state carried into decode.
        start: prefill position of the first of the N tokens (chunked prefill: chunks in order from 0 after
        reset_state, each continuing the GDN, attention and PLE state of the previous one; only the last chunk may
        be padded).
        slots: one user per chip (tt/slots.py SlotPass); the other per-call arguments are then unused.
        split: a row-split prefill step (tt/row_split.py; mode "prefill"): N = the step's tokens per row, each mesh row
        its own part of ONE prompt; ple_input_ids are the rows' token ids and cos / sin the rows' own positions."""
        assert mode in ("prefill", "decode") or (mode == "verify" and slots is not None), mode
        assert split is None or mode == "prefill", "row-split is a prefill mode"
        # The layer carries the full four-stream residual in and out.
        residual = (1, 1, h.shape[-2], self.args.hc_count * self.args.dim)
        assert tuple(h.shape) == residual, f"layer {self.layer_idx}: residual {tuple(h.shape)}, expected {residual}"
        h_in = h
        if self.ple is not None:
            if slots is not None:
                ple_out = self._ple_slots(h, slots)
            elif ple_input_ids is None:
                raise ValueError(f"layer {self.layer_idx} is a PLE layer: ple_input_ids is required")
            elif split is not None:
                ple_out = self._ple_split(h, ple_input_ids, split)
            else:
                ple_out = self._ple(
                    h,
                    ple_input_ids,
                    valid_len=valid_len if mode == "prefill" else None,
                    pending_ngram=pending_ngram,
                )
            h = ttnn.add(h, ple_out)
            ttnn.deallocate(ple_out)

        x, gains = self.attn_hc.forward_pre(h)
        if slots is not None:
            y = self._attend_slots(x, slots)
        else:
            y = self._attend(
                x,
                mode,
                cos,
                sin,
                position_tensor,
                position,
                chunk_size,
                valid_len,
                start,
                runtime_kv_positions=runtime_kv_positions,
                runtime_indexer_key_positions=runtime_indexer_key_positions,
                runtime_indexer_block_positions=runtime_indexer_block_positions,
                split=split,
                cos_full=cos_full,
                sin_full=sin_full,
            )
        ttnn.deallocate(x)
        if len(y.shape) == 3:  # GDN returns [1, N, H] on some paths
            y = ttnn.reshape(y, (1, 1, y.shape[-2], y.shape[-1]))
        # The block must end full-width and replicated on the row (all-reduce, not reduce-scatter).
        expected = (1, 1, h.shape[-2], self.args.dim)
        assert tuple(y.shape) == expected, f"layer {self.layer_idx}: block output {tuple(y.shape)}, expected {expected}"
        if self.boundary is not None:
            # y comes reduced / gathered by the block: the boundary fuses the write into the read, the TP reduce's CCL
            # ops stay in the block (the reduction inside the boundary is a later stage, tt/fused/boundary.py).
            h_attn, x, mlp_gains = self.boundary(h, gains, self.attn_hc, self.mlp_hc, y=y)
        else:
            h_attn = self.attn_hc.forward_post(h, y, gains)
        ttnn.deallocate(y)
        ttnn.deallocate(gains)
        if h is not h_in:
            ttnn.deallocate(h)

        if self.boundary is None:
            x, mlp_gains = self.mlp_hc.forward_pre(h_attn)
        gains = mlp_gains
        y = self.moe.forward(x)
        ttnn.deallocate(x)
        out = self.mlp_hc.forward_post(h_attn, y, gains)
        ttnn.deallocate(y)
        ttnn.deallocate(gains)
        ttnn.deallocate(h_attn)
        assert (
            tuple(out.shape) == residual
        ), f"layer {self.layer_idx}: new residual {tuple(out.shape)}, expected {residual}"
        return out
