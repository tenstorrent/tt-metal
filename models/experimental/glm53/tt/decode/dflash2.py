# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The DFlash 2 block drafter (``incoai/GLM-5.3-DFlash2``) on one TP stage, trace-safe (every position from device
tensors): the host reference is :class:`models.experimental.glm53.reference.dflash2.DFlash2`.

A block verify step of T rows (8, or fewer: ``step_rows``) at ``pos .. pos + T - 1`` (``model.B_*``) gives the drafter

* ``acc`` [1, 1, T, H]: the rows' taps already through ``fc`` -- ``sum_i tap_i @ fc_i`` over the target layers
  ``dflash_config.target_layer_ids`` (each model stage adds its layers' terms, :meth:`DFlash2Drafter.tap_partial`);
* ``bonus`` / ``next_pos``: the step's verdict, the next step's first token and its position (``pos + n + 1``).

and :meth:`DFlash2Drafter.draft` returns the next step's T - 1 drafts (the drafter's block is always 8 rows; a shorter step
takes the first T - 1 of its 7 drafts, which do not depend on the later ones):

1. ``ctx``: ``hidden_norm(acc)`` -> per layer the context K (k_proj, per-head k_norm, RoPE at ``pos + r``) and V
   rows written at ``pos .. pos + T - 1`` of one cache ``[max_seq, layers x (K | V)]`` (every layer in one update: a
   one-hot ``[max_seq, T]`` matmul and a select). Rows past the accepted ones sit at positions ``>= next_pos``: the
   block never reads them, and the next step rewrites them.
2. ``block``: the rows ``[bonus, mask x 7]`` (the target's embedding) at ``next_pos ..``, 6 layers (two grouped 2-tap
   dynamic convs each, non-causal GQA attention over the context ``< next_pos`` within the 2048 window and the block),
   the final norm, the target's LM head.
3. ``select``: each mask row's top 16 (per chip, then over the stage), the bilinear predecessor / successor scores,
   and the greedy walk from the bonus.

At TP8 every chip holds 8 of the 64 query heads and 1 of the 8 KV heads (GQA groups of 8): its attention is MQA. The
residual stream (8 rows x H) is replicated; column-parallel q / k / v / gate / up, row-parallel o / down all-reduced.
"""

from __future__ import annotations

import math
import os
from typing import Optional

import torch

import ttnn
from models.experimental.glm53.tt.common import DRAM, RM, TL, TPContext, WeightLoader, row_norm

TILE = 32
ROWS = 8  # the block: the bonus row and 7 mask rows
NEG = -1.0e9  # additive mask of a key a row does not see
# GLM53_DFLASH_DTYPE: the drafter's matmul weights, bf16 (default: ~3 ms of weight reads a step) or bf8
W_DTYPE = {"bf8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16}[os.environ.get("GLM53_DFLASH_DTYPE", "bf16")]


class LazyWeights(dict):
    """A safetensors file as a dict, each tensor read on first access."""

    def __init__(self, path: str):
        super().__init__()
        self.path = path

    def __missing__(self, key: str) -> torch.Tensor:
        from safetensors import safe_open

        with safe_open(self.path, framework="pt", device="cpu") as f:
            t = f.get_tensor(key)
        self[key] = t
        return t


UNIT_SCALE = 2**20  # see DFlash2Taps.unit_gamma


class DFlash2Taps:
    """A model stage's share of the drafter's ``fc``: for each of its layers in ``target_layer_ids``, ``tap @ fc_i``
    (``i`` the tap's place), column-parallel and gathered, added to the running ``acc`` the stages pass along."""

    def __init__(self, ctx: TPContext, cfg: dict, w: dict, layer_ids: list[int], cache_dir=None, w_dtype=None):
        taps = list(cfg["dflash_config"]["target_layer_ids"])
        H = cfg["hidden_size"]
        self.ctx = ctx
        self.index = {layer: taps.index(layer) for layer in layer_ids if layer in taps}  # layer -> tap i
        load = WeightLoader(ctx, cache_dir, "dflash2")
        w_dtype = w_dtype or W_DTYPE
        self.fc = {
            i: load(f"fc{i}", lambda i=i: w["fc.weight"].t()[i * H : (i + 1) * H], dtype=w_dtype, shard_dim=-1)
            for i in self.index.values()
        }
        self.hifi2 = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        # an identity norm: x * 2^20 / sqrt(mean(x^2) + 2^40) is x to ~1e-6 for any residual below ~1e3 rms
        self.unit_gamma = ttnn.from_torch(
            torch.full((1, 1, 1, H), float(UNIT_SCALE)),
            dtype=ttnn.bfloat16,
            layout=TL,
            device=ctx.device,
            memory_config=DRAM,
            mesh_mapper=ctx.replicate(),
        )

    def raw_rows(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """The verify stream x [1, 1, T, D] in [T, 32] tiles -> the same rows [1, 1, T, D] RM in DRAM. Untilize takes
        no tiles under 32 rows; the stream's norm does, so it copies x out as a norm that leaves it as it is."""
        return row_norm(x, self.unit_gamma, float(UNIT_SCALE) ** 2)

    def add(self, acc: Optional[ttnn.Tensor], tap: ttnn.Tensor, layer: int) -> Optional[ttnn.Tensor]:
        """``acc + tap @ fc_i`` for target layer ``layer`` (``tap`` [1, 1, 8, H] TILE, the residual after it; the
        verify stream's [T, 32] tiles are copied out to 32 x 32 first)."""
        if tap.get_tile().tile_shape[0] != TILE:
            tap = ttnn.to_layout(self.raw_rows(tap), TL, memory_config=DRAM)
        part = ttnn.matmul(tap, self.fc[self.index[layer]], compute_kernel_config=self.hifi2, memory_config=DRAM)
        if self.ctx.tp > 1:
            part = ttnn.all_gather(
                part, dim=3, cluster_axis=self.ctx.axis, topology=ttnn.Topology.Linear, memory_config=DRAM
            )
        return part if acc is None else ttnn.add(acc, part, memory_config=DRAM)


class DFlash2Drafter:
    def __init__(
        self,
        ctx: TPContext,
        cfg: dict,
        w: dict,
        embed: ttnn.Tensor,
        lm_head: ttnn.Tensor,
        vocab_offset_local: int,
        cache_dir=None,
        *,
        max_seq: int,
        w_dtype=None,
        step_rows: int = ROWS,
    ):
        """``cfg`` the drafter's config.json, ``w`` its weights (HF names, host tensors; :meth:`load_weights`),
        ``embed`` the target's embedding [V, H] bf16 RM (replicated), ``lm_head`` the target's LM head [H, V / tp]
        TILE (vocab-sharded: chip c holds ids ``c * vocab_offset_local ..``). ``step_rows``: the verify step's rows T.
        """
        dc = cfg["dflash_config"]
        self.ctx, self.max_seq = ctx, max_seq
        w_dtype = w_dtype or W_DTYPE
        tp = ctx.tp
        self.H, self.L = cfg["hidden_size"], cfg["num_hidden_layers"]
        self.nh, self.nkv, self.hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.I = cfg["intermediate_size"]
        self.eps, self.theta = cfg["rms_norm_eps"], cfg["rope_parameters"]["rope_theta"]
        self.taps, self.mask_id = list(dc["target_layer_ids"]), dc["mask_token_id"]
        self.group, self.rank, self.top_k = dc["conv_group_size"], dc["selector_rank"], dc["selector_top_k"]
        self.K = dc["block_size"] - 1
        assert self.K + 1 == ROWS, f"block_size {dc['block_size']}: the drafter runs blocks of {ROWS}"
        assert 2 <= step_rows <= ROWS, step_rows
        self.T, self.keep = step_rows, step_rows - 1  # rows a verify step gives, drafts it takes
        self.window = cfg.get("sliding_window") if cfg.get("use_sliding_window") else None
        self.ng = self.H // self.group
        assert self.nkv == tp and self.nh % tp == 0, f"one KV head a chip: {self.nkv} KV heads over TP{tp}"
        self.hl = self.nh // tp  # query heads a chip
        self.scale = 1.0 / math.sqrt(self.hd)
        self.embed, self.lm_head, self.vocab_local = embed, lm_head, int(vocab_offset_local)
        load = WeightLoader(ctx, cache_dir, "dflash2")
        H, hd = self.H, self.hd

        def mat(name, fn, shard=None, dtype=w_dtype):  # [in, out] TILE
            return load(name, fn, dtype=dtype, shard_dim=shard)

        def vec(name, fn):  # [1, 1, 1, n] bf16 TILE, replicated
            return load(name, lambda: fn().float().reshape(1, 1, 1, -1), dtype=ttnn.bfloat16)

        # fc: one [H, H] block per tap, column-parallel (the partial a model stage adds, then gathered)
        self.fc = [
            mat(f"fc{i}", lambda i=i: w["fc.weight"].t()[i * H : (i + 1) * H], shard=-1) for i in range(len(self.taps))
        ]
        self.hidden_norm = vec("hidden_norm", lambda: w["hidden_norm.weight"])
        self.norm = vec("norm", lambda: w["norm.weight"])
        self.layers = []
        for i in range(self.L):
            p, a = f"layers.{i}.", f"layers.{i}.self_attn."
            t = lambda n: w[n].t()  # noqa: E731
            lw = dict(
                in_ln=vec(f"L{i}.in_ln", lambda: w[p + "input_layernorm.weight"]),
                post_ln=vec(f"L{i}.post_ln", lambda: w[p + "post_attention_layernorm.weight"]),
                q_norm=vec(f"L{i}.q_norm", lambda: w[a + "q_norm.weight"]),
                k_norm=vec(f"L{i}.k_norm", lambda: w[a + "k_norm.weight"]),
                q=mat(f"L{i}.q", lambda: t(a + "q_proj.weight"), shard=-1),
                k=mat(f"L{i}.k", lambda: t(a + "k_proj.weight"), shard=-1),
                v=mat(f"L{i}.v", lambda: t(a + "v_proj.weight"), shard=-1),
                o=mat(f"L{i}.o", lambda: t(a + "o_proj.weight"), shard=-2),
                gate=mat(f"L{i}.gate", lambda: t(p + "mlp.gate_proj.weight"), shard=-1),
                up=mat(f"L{i}.up", lambda: t(p + "mlp.up_proj.weight"), shard=-1),
                down=mat(f"L{i}.down", lambda: t(p + "mlp.down_proj.weight"), shard=-2),
                # the convs' coefficient projections, replicated (every chip convolves the whole residual row)
                kp_a=mat(f"L{i}.kp_a", lambda: t(p + "attention_conv.kernel_projection.weight")),
                kp_m=mat(f"L{i}.kp_m", lambda: t(p + "mlp_conv.kernel_projection.weight")),
            )
            for conv in ("attention_conv", "mlp_conv"):
                for side in range(2):
                    for tap in range(2):  # base_kernel [2 sides, 2 taps, H]
                        lw[f"{conv}.b{side}{tap}"] = vec(
                            f"L{i}.{conv}.b{side}{tap}",
                            lambda key=p + f"{conv}.base_kernel", side=side, tap=tap: w[key][side, tap],
                        )
            self.layers.append(lw)
        self.hp = mat("sel.hp", lambda: w["candidate_selector.hidden_projection.weight"].t(), dtype=ttnn.bfloat16)
        cb = lambda n: load(f"sel.{n}", lambda: w[f"candidate_selector.{n}"].float(), dtype=ttnn.bfloat16, layout=RM)
        self.pred_cb, self.succ_cb = cb("predecessor_codebook"), cb("successor_codebook")  # [V, rank] RM

        up = lambda x, dtype=ttnn.bfloat16, layout=TL: ctx.upload(x, dtype, layout)
        # the conv's group expansion: [ng, H], E[g, g * group + j] = 1 (cf's group coefficient onto its channels)
        self.expand = up(torch.eye(self.ng).repeat_interleave(self.group, dim=1).reshape(1, 1, self.ng, H))
        # the previous row: S @ x (S[r, r - 1] = 1; row 0 has none)
        self.shift = up(torch.diag(torch.ones(TILE - 1), -1).reshape(1, 1, TILE, TILE))
        # rotate_half(x) = x @ R
        r = torch.zeros(hd, hd)
        r[torch.arange(hd // 2) + hd // 2, torch.arange(hd // 2)] = -1.0
        r[torch.arange(hd // 2), torch.arange(hd // 2) + hd // 2] = 1.0
        self.rot = up(r.reshape(1, 1, hd, hd))
        # RoPE tables [max_seq, hd] (NeoX, fp32 angles -> bf16 rows), looked up by position on device
        half = hd // 2
        inv = 1.0 / (self.theta ** (torch.arange(0, half, dtype=torch.float32) / half))
        ang = torch.arange(max_seq, dtype=torch.float32)[:, None] * inv[None, :]
        ang = torch.cat([ang, ang], -1)
        self.cos_t, self.sin_t = (up(f(ang), layout=RM) for f in (torch.cos, torch.sin))
        f32 = lambda x: ctx.upload(x.float(), ttnn.float32, TL)
        self.iota_rows = f32(torch.arange(ROWS).reshape(1, 1, ROWS, 1))  # block row r
        self.iota_ctx = f32(torch.arange(self.T).reshape(1, 1, self.T, 1))  # verify row r
        self.iota_q = f32((torch.arange(ROWS * self.hl) // self.hl).reshape(1, 1, -1, 1))  # q row r * hl + h -> r
        self.iota_keys = f32(torch.arange(max_seq).reshape(1, 1, 1, max_seq))  # cache row = position
        self.iota_seq = f32(torch.arange(max_seq).reshape(1, 1, max_seq, 1))
        self.iota_cand = f32(torch.arange(self.top_k).reshape(1, 1, 1, self.top_k))
        # verify row r's offset, a full tile wide (the rest never matches a cache row: the one-hot's K padding is 0)
        self.iota_r32 = f32(
            torch.cat([torch.arange(self.T).float(), torch.full((TILE - self.T,), -1.0e9)]).reshape(1, 1, 1, TILE)
        )
        self.block_zero = up(torch.zeros(1, 1, ROWS * self.hl, ROWS))  # the block keys: always visible
        # each chip's first vocab id (fp32, per chip) for the topk's global ids
        self.vocab_base = ttnn.from_torch(
            (torch.arange(tp, dtype=torch.float32) * self.vocab_local).reshape(tp, 1, 1, 1),
            dtype=ttnn.float32,
            layout=TL,
            device=ctx.device,
            memory_config=DRAM,
            mesh_mapper=ctx.shard(0),
        )
        # the mask row's embedding (fixed)
        mid = ttnn.from_torch(
            torch.tensor([[self.mask_id]], dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=RM,
            device=ctx.device,
            memory_config=DRAM,
            mesh_mapper=ctx.replicate(),
        )
        self.mask_row = ttnn.reshape(ttnn.embedding(mid, embed, layout=RM, dtype=ttnn.bfloat16), (1, 1, 1, H))
        # the context cache: per layer [K | V] (hd each) of this chip's KV head, rows = positions
        self.kv_w = 2 * hd
        self.cache = up(torch.zeros(1, 1, max_seq, self.L * self.kv_w))
        self.hifi4 = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        self.hifi2 = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )

    @staticmethod
    def load_weights(path: Optional[str] = None) -> tuple[dict, "LazyWeights"]:
        """``(config, weights)`` of the drafter's checkpoint: the weights (host bf16 tensors, HF names) read from the
        safetensors file on first use (a warm weight cache never reads them)."""
        import json

        from models.experimental.glm53.reference.dflash2 import drafter_dir

        d = drafter_dir(path)
        return json.loads((d / "config.json").read_text()), LazyWeights(str(d / "model.safetensors"))

    # ------------------------------------------------------------------------------------------------- helpers
    def _mm(self, x, w, ckc=None):
        return ttnn.matmul(x, w, compute_kernel_config=ckc or self.hifi2, memory_config=DRAM)

    def _rms(self, x, gamma):
        return ttnn.rms_norm(x, epsilon=self.eps, weight=gamma, compute_kernel_config=self.hifi4)

    def _all_reduce(self, x):
        return self.ctx.all_reduce(x)

    def _pos_rows(self, base: ttnn.Tensor, iota: ttnn.Tensor) -> ttnn.Tensor:
        """``base + iota`` (fp32 [1, 1, 1, 1] + [1, 1, n, 1]) -> uint32 [1, n] RM, the table indices."""
        p = ttnn.add(iota, base)
        n = iota.shape[-2]
        return ttnn.reshape(ttnn.to_layout(ttnn.typecast(p, ttnn.uint32), RM), (1, n))

    def _rope_rows(self, idx: ttnn.Tensor):
        """cos / sin rows [1, 1, n, hd] TILE at the positions ``idx`` [1, n] uint32."""
        n = idx.shape[-1]
        rows = lambda t: ttnn.to_layout(
            ttnn.reshape(ttnn.embedding(idx, t, layout=RM, dtype=ttnn.bfloat16), (1, 1, n, self.hd)), TL
        )
        return rows(self.cos_t), rows(self.sin_t)

    def _rope(self, x, cs):
        cos, sin = cs
        return ttnn.add(ttnn.multiply(x, cos), ttnn.multiply(self._mm(x, self.rot, self.hifi4), sin))

    def _conv(self, x, cf, side: int, lw: dict, conv: str):
        """``(b_{side,0} + E cf_0) * x + (b_{side,1} + E cf_1) * x_prev``, cf's pieces ``[side][tap][ng]``."""
        o = side * 2 * self.ng
        coef = []
        for tap in range(2):
            c = ttnn.slice(cf, (0, 0, 0, o + tap * self.ng), (1, 1, ROWS, o + (tap + 1) * self.ng))
            coef.append(ttnn.add(self._mm(c, self.expand, self.hifi4), lw[f"{conv}.b{side}{tap}"]))
        xp = ttnn.slice(self._mm(self.shift, ttnn.pad(x, [(0, 0), (0, 0), (0, TILE - ROWS), (0, 0)], 0.0), self.hifi4),
                        (0, 0, 0, 0), (1, 1, ROWS, self.H))  # fmt: skip
        return ttnn.add(ttnn.multiply(coef[0], x), ttnn.multiply(coef[1], xp))

    def _heads_rms(self, x, n_heads: int, gamma):
        """Per-head RMS norm of ``x`` [1, 1, R, n_heads * hd] -> [1, 1, R * n_heads, hd] (row r * n_heads + h)."""
        r = x.shape[-2]
        return self._rms(ttnn.reshape(x, (1, 1, r * n_heads, self.hd)), gamma)

    def _softmax(self, s):
        """softmax over the last dim, from ops that stream their tiles: ``ttnn.softmax`` buffers whole rows of
        ``max_seq + 8`` keys in L1 (~1.1 MB a core), which does not fit beside a model stage's layers."""
        kw = dict(dim=3, keepdim=True, compute_kernel_config=self.hifi4, memory_config=DRAM)
        s = ttnn.typecast(s, ttnn.float32)  # bf16 loses the small terms of a sum over thousands of keys
        e = ttnn.exp(ttnn.sub(s, ttnn.max(s, **kw)), fast_and_approximate_mode=False)
        return ttnn.typecast(ttnn.multiply(e, ttnn.reciprocal(ttnn.sum(e, **kw))), ttnn.bfloat16)

    # ------------------------------------------------------------------------------------------------ the taps
    def tap_partial(self, tap: ttnn.Tensor, i: int) -> ttnn.Tensor:
        """Tap ``i``'s term of ``fc``: ``tap`` [1, 1, 8, H] (the residual stream after target layer
        ``target_layer_ids[i]``, replicated) -> ``tap @ fc_i`` [1, 1, 8, H] replicated (column-parallel, gathered)."""
        part = self._mm(tap, self.fc[i])  # [1, 1, 8, H / tp]
        if self.ctx.tp == 1:
            return part
        return ttnn.all_gather(
            part, dim=3, cluster_axis=self.ctx.axis, topology=ttnn.Topology.Linear, memory_config=DRAM
        )

    # ------------------------------------------------------------------------------------------------ the context
    def write_context(self, acc: ttnn.Tensor, pos: ttnn.Tensor) -> None:
        """``acc`` [1, 1, T, H] (``sum_i tap_partial``) of positions ``pos .. pos + T - 1`` (``pos`` fp32 [1, 1, 1, 1]) ->
        every layer's context K / V rows there."""
        nrm = self._rms(acc, self.hidden_norm)
        cs = self._rope_rows(self._pos_rows(pos, self.iota_ctx))
        rows = []
        for lw in self.layers:
            k = self._rope(self._heads_rms(self._mm(nrm, lw["k"]), 1, lw["k_norm"]), cs)  # [1, 1, T, hd]
            v = self._mm(nrm, lw["v"])
            rows += [k, v]
        rows = ttnn.concat(rows, dim=3)  # [1, 1, T, L * 2hd]
        rows = ttnn.pad(rows, [(0, 0), (0, 0), (0, TILE - self.T), (0, 0)], 0.0)  # K = 32 rows, the padding 0
        # one-hot [max_seq, 32]: cache row p takes block row r when p == pos + r (columns T.. never)
        tgt = ttnn.add(self.iota_r32, pos)  # [1, 1, 1, 32]
        onehot = ttnn.typecast(ttnn.eq(self.iota_seq, tgt), ttnn.bfloat16)  # [1, 1, max_seq, 32]
        upd = self._mm(onehot, rows, self.hifi4)  # [1, 1, max_seq, L * 2hd]
        hit = ttnn.sum(onehot, dim=3, keepdim=True)  # [1, 1, max_seq, 1]
        new = ttnn.where(hit, upd, self.cache)
        ttnn.copy(new, self.cache)
        ttnn.deallocate(new)

    # --------------------------------------------------------------------------------------------------- the block
    def block(self, bonus: ttnn.Tensor, q0: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Rows ``[bonus, mask x 7]`` at ``q0 ..`` (``bonus`` [1, 1, 1, 1] int32 RM, ``q0`` fp32 [1, 1, 1, 1]) over the
        context ``< q0`` -> ``(hid [1, 1, 8, H], logits [1, 1, 8, V / tp])``."""
        H, hd, hl = self.H, self.hd, self.hl
        idx = ttnn.reshape(ttnn.typecast(bonus, ttnn.uint32), (1, 1))
        e = ttnn.reshape(ttnn.embedding(idx, self.embed, layout=RM, dtype=ttnn.bfloat16), (1, 1, 1, H))
        h = ttnn.to_layout(ttnn.concat([e] + [self.mask_row] * self.K, dim=2), TL)  # [1, 1, 8, H]
        cs_k = self._rope_rows(self._pos_rows(q0, self.iota_rows))
        cs_q = self._rope_rows(self._pos_rows(q0, self.iota_q))
        # the additive mask of each q row (r * hl + h): context key p visible when p < q0 and (q0 + r) - p < window
        qpos = ttnn.add(self.iota_q, q0)  # [1, 1, 8 hl, 1]
        vis = ttnn.lt(ttnn.sub(self.iota_keys, qpos), ttnn.sub(q0, qpos))  # key < q0, [1, 1, 8 hl, max_seq]
        if self.window is not None:
            vis = ttnn.logical_and(vis, ttnn.lt(ttnn.sub(qpos, self.iota_keys), float(self.window)))
        mask = ttnn.typecast(ttnn.multiply(ttnn.rsub(vis, 1.0), NEG), ttnn.bfloat16)  # [1, 1, 8 hl, max_seq]
        mask = ttnn.concat([mask, self.block_zero], dim=3)
        res = None
        for i, lw in enumerate(self.layers):
            res = h if res is None else ttnn.add(res, h)
            x = self._rms(res, lw["in_ln"])
            cf = self._mm(x, lw["kp_a"])
            x = self._conv(x, cf, 0, lw, "attention_conv")
            q = self._rope(self._heads_rms(self._mm(x, lw["q"]), hl, lw["q_norm"]), cs_q)  # [1, 1, 8 hl, hd]
            k = self._rope(self._heads_rms(self._mm(x, lw["k"]), 1, lw["k_norm"]), cs_k)  # [1, 1, 8, hd]
            v = self._mm(x, lw["v"])
            c0 = i * self.kv_w
            keys = ttnn.concat([ttnn.slice(self.cache, (0, 0, 0, c0), (1, 1, self.max_seq, c0 + hd)), k], dim=2)
            vals = ttnn.concat(
                [ttnn.slice(self.cache, (0, 0, 0, c0 + hd), (1, 1, self.max_seq, c0 + 2 * hd)), v], dim=2
            )
            s = ttnn.matmul(q, keys, transpose_b=True, compute_kernel_config=self.hifi4, memory_config=DRAM)
            s = ttnn.add(ttnn.multiply(s, self.scale), mask)
            p = self._softmax(s)
            att = ttnn.matmul(p, vals, compute_kernel_config=self.hifi4, memory_config=DRAM)  # [1, 1, 8 hl, hd]
            att = ttnn.reshape(att, (1, 1, ROWS, hl * hd))
            o = self._all_reduce(self._mm(att, lw["o"]))
            o = self._conv(o, cf, 1, lw, "attention_conv")
            res = ttnn.add(res, o)
            x = self._rms(res, lw["post_ln"])
            cf2 = self._mm(x, lw["kp_m"])
            x = self._conv(x, cf2, 0, lw, "mlp_conv")
            act = ttnn.multiply(ttnn.silu(self._mm(x, lw["gate"])), self._mm(x, lw["up"]))
            y = self._all_reduce(self._mm(act, lw["down"]))
            h = self._conv(y, cf2, 1, lw, "mlp_conv")
        hid = self._rms(ttnn.add(res, h), self.norm)
        logits = ttnn.matmul(hid, self.lm_head, compute_kernel_config=self.hifi2, memory_config=DRAM)
        return hid, logits

    # ------------------------------------------------------------------------------------------------ the selector
    def select(self, hid: ttnn.Tensor, logits: ttnn.Tensor, bonus: ttnn.Tensor) -> ttnn.Tensor:
        """The candidate selector -> the first ``keep`` drafts [1, 1, 1, keep] int32 RM."""
        ctx, k, kk = self.ctx, self.K, self.top_k
        lg = ttnn.slice(logits, (0, 0, 1, 0), (1, 1, ROWS, self.vocab_local))  # the mask rows [1, 1, 7, V / tp]
        val, idx = ttnn.topk(ttnn.to_layout(lg, TL), kk, dim=-1)
        gid = ttnn.add(ttnn.typecast(ttnn.to_layout(idx, TL), ttnn.float32), self.vocab_base)
        val = ttnn.typecast(val, ttnn.float32)
        if ctx.tp > 1:
            g = lambda t: ttnn.all_gather(
                t, dim=3, cluster_axis=ctx.axis, topology=ttnn.Topology.Linear, memory_config=DRAM
            )
            val, gid = g(val), g(gid)  # [1, 1, 7, tp * kk]
            unary, at = ttnn.topk(val, kk, dim=-1)
            cand = ttnn.gather(gid, -1, at)  # [1, 1, 7, kk] fp32 ids
        else:
            unary, cand = val, gid
        cand_u = ttnn.to_layout(ttnn.typecast(cand, ttnn.uint32), RM)  # [1, 1, 7, kk]
        hp = self._mm(ttnn.slice(hid, (0, 0, 1, 0), (1, 1, ROWS, self.H)), self.hp, self.hifi4)  # [1, 1, 7, rank]
        look = lambda ids, cb: ttnn.reshape(
            ttnn.embedding(ttnn.reshape(ids, (1, k * kk)), cb, layout=TL, dtype=ttnn.bfloat16), (1, k, kk, self.rank)
        )
        # row 0's predecessors: the bonus (every candidate); row s's: row s - 1's candidates
        bonus_row = ttnn.repeat(ttnn.typecast(bonus, ttnn.uint32), (1, 1, 1, kk))  # [1, 1, 1, kk] RM
        prev = ttnn.concat([bonus_row, ttnn.slice(cand_u, (0, 0, 0, 0), (1, 1, k - 1, kk))], dim=2)
        pred = look(prev, self.pred_cb)  # [1, 7, kk, rank]
        succ = look(cand_u, self.succ_cb)
        a = ttnn.multiply(pred, ttnn.reshape(hp, (1, k, 1, self.rank)))
        scores = ttnn.matmul(a, succ, transpose_b=True, compute_kernel_config=self.hifi4, memory_config=DRAM)
        scores = ttnn.add(ttnn.typecast(scores, ttnn.float32), ttnn.reshape(unary, (1, k, 1, kk)))  # [1, 7, kk, kk]
        # the walk: row s takes candidate j_s = argmax scores[s, j_{s-1}] (j_{-1} = 0: row 0's predecessors are all
        # the bonus); its draft cand[s, j_s]
        drafts = []
        sel = None  # one-hot of j_{s-1} [1, 1, 1, kk]
        for s in range(self.keep):
            sc = ttnn.slice(scores, (0, s, 0, 0), (1, s + 1, kk, kk))  # [1, 1, kk, kk]
            row = ttnn.slice(sc, (0, 0, 0, 0), (1, 1, 1, kk)) if sel is None else ttnn.matmul(
                sel, sc, compute_kernel_config=self.hifi4, memory_config=DRAM)  # fmt: skip
            j = ttnn.argmax(ttnn.to_layout(row, RM), dim=3, keepdim=True)  # [1, 1, 1, 1] uint32
            sel = ttnn.eq(self.iota_cand, ttnn.typecast(ttnn.to_layout(j, TL), ttnn.float32))
            c = ttnn.slice(cand, (0, 0, s, 0), (1, 1, s + 1, kk))
            drafts.append(ttnn.sum(ttnn.multiply(sel, c), dim=3, keepdim=True))
        return ttnn.to_layout(ttnn.typecast(ttnn.concat(drafts, dim=3), ttnn.int32), RM)

    # --------------------------------------------------------------------------------------------------- one step
    def draft(self, acc: ttnn.Tensor, pos: ttnn.Tensor, bonus: ttnn.Tensor, next_pos: ttnn.Tensor) -> ttnn.Tensor:
        """A block step's drafting: the context of its T rows (``acc`` at ``pos``), then the next step's block from
        ``bonus`` at ``next_pos`` -> its T - 1 drafts [1, 1, 1, T - 1] int32 RM."""
        self.write_context(acc, pos)
        hid, logits = self.block(bonus, next_pos)
        return self.select(hid, logits, bonus)
