# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP2 (b6/MTP_PLAN.md s1): the MTP draft of ONE chip slice, from existing pieces only (no kernel, no new sync).

    e   = ZRMSNorm_H(embed[x_{t+1}]; pre_fc_norm_embedding) @ fc_embedding^T                       [32, 2048]
    hh_k = ZRMSNorm_H(R_t[stream k]; pre_fc_norm_hidden[k*H:(k+1)*H]) @ fc_hidden^T + e   (k = 0..3, PER-STREAM RMS, D-7)
    x   = DecoderLayer(hh)           converter unit ``mtp0`` = a normal QSA + MoE layer (own KV / index cache), NO PLE
    out = argmax( lm_head( mixer_mtp(x) ) )   shared LM-head weights, own terminal mixer (no inject)

``R_t`` = the main model's 4H residual after layer 39, BEFORE its terminal mixer.  The step body is a generator that yields a ``Seam`` at every
all-reduce and at the candidate gather, exactly like ``Qwen4Model._stage_body``, so it runs on the lockstep host-sum harness, on identity hooks
(1-chip slice) and on a ring.  Dead lanes are fed token 0 / a zero residual by the caller.

``MtpDraft(build, parts)``: ``build`` = ``model.BuildContext`` of the slice, ``parts`` = its ``FileParts`` (embedding table, LM-head weight, tail,
resolve constants are shared; nothing is uploaded twice).
"""

from __future__ import annotations

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.config import FULL
from models.demos.blackhole.qwen4_35b_a3b.ttnn import embedding_head as eh
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as mbd
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import HCStock

DRAM = ttnn.DRAM_MEMORY_CONFIG
ROWS, HIDDEN = 32, 2048
MTP_UNIT = "mtp0"
MTP_LAYER_INDEX = 40  # the Seam layer id of the MTP layer (backbone layers are 0..39)


class MtpDraft:
    def __init__(self, build, parts, head_set=None):
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.head_prune import env_set
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.model import LayerSpec

        mesh, cfg, ld = build.mesh, build.cfg, build.loader
        L = mbd.layer_impl()
        self.mesh, self.cfg, self.parts, self.L = mesh, cfg, parts, L
        self.eps = cfg.rms_norm_eps
        unit = L.Unit(MTP_UNIT, build.weights_root)
        up = lambda t, dtype=ttnn.bfloat16: ttnn.from_torch(  # noqa: E731
            t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DRAM
        )
        chip = build.chip
        self.g_e = up(unit.torch("mtp_pre_fc_norm_embedding", chip).float().reshape(1, 1, 1, HIDDEN))
        gh = unit.torch("mtp_pre_fc_norm_hidden", chip).float().reshape(cfg.residual_branches, HIDDEN)
        self.g_h = [
            up(gh[k].reshape(1, 1, 1, HIDDEN)) for k in range(cfg.residual_branches)
        ]  # per-stream gamma (1 + w)
        self.fc_e = L.Lin(mesh, unit.host("mtp_fc_embedding", chip), "bf8", nc=32, readers=2)
        self.fc_h = L.Lin(mesh, unit.host("mtp_fc_hidden", chip), "bf8", nc=32, readers=2)
        # the MTP decoder layer: the ordinary QSA + MoE ConverterLayer on unit mtp0 (own KV / index ring / pool)
        self.layer = mbd.ConverterLayer(LayerSpec(MTP_UNIT, FULL, build), L)
        # terminal mixer of the MTP (own weights, no inject) + the shared LM-head weight
        mix = HCStock(
            mesh,
            mbd.mixer_host_weights(unit, chip),
            eh.MIXER_P1 if build.opts.mixer == "p1" else eh.MIXER_P0,
        )
        hs = (
            head_set if head_set is not None else env_set(cfg.vocab_size, parts.devices)
        )  # K5 (QWEN4_K5_SET): draft-only pruned head
        self.prune = mbd.PrunedDraftHead(build, parts, mix, hs) if hs is not None else None
        self.head = (
            self.prune.head if self.prune else mbd.FileHead(mesh, mix, parts.head.w, lm_dtype=build.opts.lm_dtype)
        )
        self.next_row = (
            parts.alloc_token_row()
        )  # fp32 [1,1,1,32]: x_{t+1} of every lane (host upload or the verify's own resolve)
        self.draft_row = parts.alloc_token_row()  # fp32 [1,1,1,32]: the draft id of every lane (resolve output)
        self.cand = None
        self.moe_hook = None  # WP4 diagnostics: ``f(layer_index, layer)`` after the MTP layer's MoE (eager only; ``mtp_v2.ExpertLog``)
        self.block_hook = None  # WP5: ``f(block) -> block`` on the MoE input (V2 dead rows copy a live row: ``V2Ctx.fill_dead``); the hook's tensor is freed after the MoE

    # ---- the input fusion --------------------------------------------------------------------------------------------------
    def fuse(self, R, ids):
        """R [1,4,32,2048] bf16 TILE (main residual after layer 39), ids uint32 RM [1,1,32] (x_{t+1}) -> [1,4,32,2048] bf16 TILE DRAM."""
        emb = self.parts.emb.lookup(ids)  # [1,1,32,2048]
        en = ttnn.rms_norm(emb, epsilon=self.eps, weight=self.g_e, memory_config=DRAM)
        ttnn.deallocate(emb)
        xs = self.fc_e.shard(en)
        ttnn.deallocate(en)
        e = self.fc_e(xs)
        ttnn.deallocate(xs)
        e = ttnn.to_memory_config(e, DRAM)
        outs = []
        for k in range(self.cfg.residual_branches):
            rk = ttnn.slice(R, (0, k, 0, 0), (1, k + 1, ROWS, HIDDEN), memory_config=DRAM)
            hn = ttnn.rms_norm(rk, epsilon=self.eps, weight=self.g_h[k], memory_config=DRAM)
            ttnn.deallocate(rk)
            xs = self.fc_h.shard(hn)
            ttnn.deallocate(hn)
            y = self.fc_h(xs)
            ttnn.deallocate(xs)
            y = ttnn.to_memory_config(y, DRAM)
            outs.append(ttnn.add(y, e, memory_config=DRAM))
            ttnn.deallocate(y)
        ttnn.deallocate(e)
        x = ttnn.concat(outs, dim=1, memory_config=DRAM)
        for o in outs:
            ttnn.deallocate(o)
        return x

    # ---- one draft step (generator of seams) ----------------------------------------------------------------------------------
    def body(self, R_main, token_row, ctx, rows2: bool = False, v2: bool = False):
        """``R_main`` [1,4,32,2048] bf16 TILE, ``token_row`` fp32 TILE [1,1,1,32] (lane u = x_{t+1} of user u).  ``rows2``: the lanes hold two rows per
        user (x rows 0..B-1, d rows B..2B-1): the layer's mixer runs its 2-row form.  Yields the seams; on return
        ``self.draft_row`` holds the draft ids (global vocabulary ids when the gather spans the ring)."""
        ids = eh.tokens_from_row(token_row, streams=1)
        R = self.fuse(R_main, ids)
        ttnn.deallocate(ids)
        layer, lc = self.layer, ctx
        block, coef = layer.hc_read("attn", R)
        partial = layer.mixer_v2(block, lc) if v2 else layer.mixer2(block, lc) if rows2 else layer.mixer(block, lc)
        reduced = yield _seam("allreduce", MTP_LAYER_INDEX, "attn", partial)
        R = layer.hc_write("attn", reduced, R, coef)
        block, coef = layer.hc_read("mlp", R)
        moe_in = block if self.block_hook is None else self.block_hook(block)
        partial = layer.moe(moe_in, lc)
        if moe_in is not block:
            ttnn.deallocate(moe_in)
        if self.moe_hook is not None:
            self.moe_hook(MTP_LAYER_INDEX, layer)
        reduced = yield _seam("allreduce", MTP_LAYER_INDEX, "mlp", partial)
        R = layer.hc_write("mlp", reduced, R, coef)
        r = ttnn.to_memory_config(R, self.head.mixer.r_mc)
        logits = self.head.logits(r)
        cand = self.parts.tail(logits)
        gathered = yield _seam("candidate_gather", -1, "", cand)
        self.cand = gathered
        if self.parts.can_resolve(gathered):
            (self.prune or self.parts).resolve(gathered, into=self.draft_row)
        self.R_out = R  # the chained 4H state (a second draft would start from it)
        return R

    def set_position(self, pos: int):
        self.layer.set_position(pos)

    def set_position2(self, pos: int):
        self.layer.set_position(pos)
        self.layer.set_position2(pos)

    def enable_rows2(self, shift, shared):
        self.layer.enable_rows2(shift, shared)

    def reset(self):
        self.layer.reset()

    def read_rows(self, chip: int = 0) -> torch.Tensor:
        """The resolved draft row of every lane as the device holds it (int64): global ids, else this chip's shard winner offset by the chip (slice mode); with a pruned head (K5) PRUNED rows."""
        return self.parts.read_tokens(
            self.draft_row, self.cand, chip, per_chip=self.prune.hs.per_chip if self.prune else None
        )

    def ids_of(self, rows: torch.Tensor) -> torch.Tensor:
        """Token ids of ``read_rows`` (identity unless the draft head is pruned)."""
        return self.prune.ids_of(rows) if self.prune else rows

    def read_draft(self, chip: int = 0) -> torch.Tensor:
        """Draft id of every lane (int64 [32])."""
        return self.ids_of(self.read_rows(chip))


def _seam(kind, layer, block, payload):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.model import Seam

    return Seam(kind, layer, block, payload)
