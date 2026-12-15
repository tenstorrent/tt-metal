# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Transformer decoder of cohere_asr_v2 on the device (ttnn): bridge, token embedding, 8 (Nano: 4) pre-RMSNorm layers
(causal GQA self-attention with QK norm + RoPE and a KV cache, cross-attention with QK norm over cached encoder K/V,
SwiGLU), final norm, tied LM head. One token per step, batch 1, fp32 activations, bf16 checkpoint weights.

Heads are laid out [1, H, rows, head_dim]. Grouped-query attention: the k/v projections are expanded on the host to
one k/v head per query head (columns of kv head j copied for query heads j*rep .. j*rep+rep-1), so the device computes
bit-identical duplicates instead of a repeat. The self-attention cache is [1, H, Lmax, hd] fp32 per layer, written at
row p by adding onehot(p) x k_p (exact), read under an additive causal mask (0 for rows <= p, -1e9 after).
The prompt goes through the same single-token step, position by position.
"""
import torch
import ttnn

from ct2.tt.ops import F32, BF16
from ct2.tt.encoder import rope_tables, rot_rows, perm_half


def _rows(t, heads, hd):
    return t.reshape(heads, hd, -1)


class Decoder:
    def __init__(self, chip, cons, cfg, max_len=None):
        self.chip, self.cfg = chip, cfg
        dc = cfg.dec
        D, H, KV, hd, ff, V = dc.d, dc.heads, dc.kv_heads, dc.head_dim, dc.ff, dc.vocab
        self.rep = H // KV
        self.max_len = max_len or cfg.max_length
        self.Lmax = -(-self.max_len // 32) * 32
        put, putb = chip.put, (lambda t: chip.put(t, BF16))
        enc_d = cfg.enc.d
        self.bridge = putb(cons("multi_modal_projector.linear.weight", (D, enc_d)).t())
        E = cons("decoder.embed_tokens.weight", (V, D))
        self.emb = chip.put(E, BF16, ttnn.ROW_MAJOR_LAYOUT)
        self.lm = putb(E.t())  # proj_out is tied to the token embedding (tie_word_embeddings), no bias
        self.norm = put(cons("decoder.norm.weight", (D,)).reshape(1, 1, 1, D))
        dup = lambda w: w.reshape(KV, 1, hd, -1).expand(KV, self.rep, hd, w.shape[-1]).reshape(H * hd, -1)
        self.layers = []
        for j in range(dc.layers):
            p = f"decoder.layers.{j}."
            g = lambda n, s: cons(p + n, s)
            L = {}
            for n in ("input_layernorm", "post_attention_layernorm", "final_layernorm"):
                L[n] = put(g(n + ".weight", (D,)).reshape(1, 1, 1, D))
            wq = g("self_attn.q_proj.weight", (H * hd, D))
            wk = dup(g("self_attn.k_proj.weight", (KV * hd, D)))
            wv = dup(g("self_attn.v_proj.weight", (KV * hd, D)))
            L["w_self"] = putb(torch.cat([wq, rot_rows(wq, H, hd), wk, rot_rows(wk, H, hd), wv], 0).t())
            qn, kn = g("self_attn.q_norm.weight", (hd,)), g("self_attn.k_norm.weight", (hd,))
            L["sqn"] = (put(qn.reshape(1, 1, 1, hd)), put(perm_half(qn).reshape(1, 1, 1, hd)))
            L["skn"] = (put(kn.reshape(1, 1, 1, hd)), put(perm_half(kn).reshape(1, 1, 1, hd)))
            L["s_o"] = putb(g("self_attn.o_proj.weight", (D, H * hd)).t())
            L["c_q"] = putb(g("encoder_attn.q_proj.weight", (H * hd, D)).t())
            L["c_k"] = putb(g("encoder_attn.k_proj.weight", (H * hd, D)).t())
            L["c_v"] = putb(g("encoder_attn.v_proj.weight", (H * hd, D)).t())
            L["c_o"] = putb(g("encoder_attn.o_proj.weight", (D, H * hd)).t())
            L["cqn"] = put(g("encoder_attn.q_norm.weight", (hd,)).reshape(1, 1, 1, hd))
            L["ckn"] = put(g("encoder_attn.k_norm.weight", (hd,)).reshape(1, 1, 1, hd))
            wg, wu = g("mlp.gate_proj.weight", (ff, D)), g("mlp.up_proj.weight", (ff, D))
            L["gu"] = putb(torch.cat([wg, wu], 0).t())
            L["down"] = putb(g("mlp.down_proj.weight", (D, ff)).t())
            self.layers.append(L)
        cos, sin = rope_tables(self.Lmax, hd, dc.rope_theta)
        self.cos, self.sin = cos, sin
        self.state = None

    # ---------------------------------------------------------------- helpers
    def _heads(self, x, H, hd):
        """[1, 1, R, H*hd] TILE -> [1, H, R, hd] TILE (R = 1 for the decode step)."""
        R = x.shape[2]
        if R == 1:
            r = ttnn.reshape(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), (1, H, 1, hd))
            return ttnn.to_layout(r, ttnn.TILE_LAYOUT)
        parts = [ttnn.reshape(ttnn.slice(x, (0, 0, 0, h * hd), (1, 1, R, (h + 1) * hd)), (1, 1, R, hd))
                 for h in range(H)]
        return ttnn.concat(parts, dim=1)

    def _merge(self, x):
        """[1, H, 1, hd] -> [1, 1, 1, H*hd]."""
        H, hd = x.shape[1], x.shape[3]
        r = ttnn.reshape(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), (1, 1, 1, H * hd))
        return ttnn.to_layout(r, ttnn.TILE_LAYOUT)

    def _hnorm(self, x, w, eps):
        return self.chip.rmsnorm(x, w, eps)

    def _attend(self, q, k, v, bias, hd):
        c = self.chip
        s = c.matmul(q, k, transpose_b=True)
        s = ttnn.add(ttnn.multiply(s, hd ** -0.5), bias)
        return c.matmul(c.softmax(s), v)

    # ---------------------------------------------------------------- per clip
    def start(self, enc, T_valid):
        """enc: [1, 1, Tp, enc_d] fp32 encoder output (after out_norm) on this chip. Computes the bridge and the
        cross-attention K/V of every layer, resets the self-attention caches."""
        c = self.chip
        dc = self.cfg.dec
        H, hd = dc.heads, dc.head_dim
        Tp = enc.shape[2]
        br = c.linear(enc, self.bridge)
        enc_bias = c.put(torch.where(torch.arange(Tp) < T_valid, 0.0, -1e9).reshape(1, 1, 1, Tp))
        cross = []
        for L in self.layers:
            k = self._heads(c.linear(br, L["c_k"]), H, hd)
            k = self._hnorm(k, L["ckn"], dc.eps)
            v = self._heads(c.linear(br, L["c_v"]), H, hd)
            cross.append((k, v))
        zeros = torch.zeros(1, H, self.Lmax, hd)
        self.state = {"bridge": br, "enc_bias": enc_bias, "cross": cross, "pos": 0,
                      "kc": [c.put(zeros) for _ in self.layers], "vc": [c.put(zeros) for _ in self.layers]}
        return br

    def step(self, token, taps=None):
        """Feed one token at the next position; returns the logits [V] (host float32)."""
        c = self.chip
        dc = self.cfg.dec
        st = self.state
        D, H, hd = dc.d, dc.heads, dc.head_dim
        p = st["pos"]
        assert p < self.Lmax, "decoder cache full"
        ids = ttnn.from_torch(torch.tensor([[int(token)]], dtype=torch.int32), dtype=ttnn.uint32,
                              layout=ttnn.ROW_MAJOR_LAYOUT, device=c.mesh)
        x = ttnn.embedding(ids, self.emb, layout=ttnn.TILE_LAYOUT)
        x = ttnn.typecast(ttnn.reshape(x, (1, 1, 1, D)), F32)
        cos = c.put(self.cos[p].reshape(1, 1, 1, hd))
        sin = c.put(self.sin[p].reshape(1, 1, 1, hd))
        onehot = c.put((torch.arange(self.Lmax) == p).float().reshape(1, 1, self.Lmax, 1))
        causal = c.put(torch.where(torch.arange(self.Lmax) <= p, 0.0, -1e9).reshape(1, 1, 1, self.Lmax))
        for j, L in enumerate(self.layers):
            # self-attention
            h = c.rmsnorm(x, L["input_layernorm"], dc.eps)
            qkv = c.linear(h, L["w_self"])
            W = H * hd
            sl = lambda a: self._heads(ttnn.slice(qkv, (0, 0, 0, a * W), (1, 1, 1, (a + 1) * W)), H, hd)
            q, qr, k, kr, v = (sl(a) for a in range(5))
            q = self._norm_rope(q, qr, L["sqn"], cos, sin, dc.eps)
            k = self._norm_rope(k, kr, L["skn"], cos, sin, dc.eps)
            st["kc"][j] = ttnn.add(st["kc"][j], ttnn.multiply(onehot, k))
            st["vc"][j] = ttnn.add(st["vc"][j], ttnn.multiply(onehot, v))
            o = self._attend(q, st["kc"][j], st["vc"][j], causal, hd)
            a = c.linear(self._merge(o), L["s_o"])
            x = ttnn.add(x, a)
            if taps is not None:
                taps[f"self.{j}"] = a
            # cross-attention
            h = c.rmsnorm(x, L["post_attention_layernorm"], dc.eps)
            q = self._hnorm(self._heads(c.linear(h, L["c_q"]), H, hd), L["cqn"], dc.eps)
            kx, vx = st["cross"][j]
            o = self._attend(q, kx, vx, st["enc_bias"], hd)
            a = c.linear(self._merge(o), L["c_o"])
            x = ttnn.add(x, a)
            if taps is not None:
                taps[f"cross.{j}"] = a
            # MLP
            h = c.rmsnorm(x, L["final_layernorm"], dc.eps)
            gu = c.linear(h, L["gu"])
            gate = ttnn.slice(gu, (0, 0, 0, 0), (1, 1, 1, dc.ff))
            up = ttnn.slice(gu, (0, 0, 0, dc.ff), (1, 1, 1, 2 * dc.ff))
            m = c.linear(ttnn.multiply(c.silu(gate), up), L["down"])
            x = ttnn.add(x, m)
            if taps is not None:
                taps[f"layer.{j}"] = x
        x = c.rmsnorm(x, self.norm, dc.eps)
        logits = c.linear(x, self.lm)
        st["pos"] = p + 1
        return c.get(logits).reshape(-1)[: dc.vocab]

    def _norm_rope(self, q, qr, wn, cos, sin, eps):
        c = self.chip
        hd = q.shape[-1]
        ss = ttnn.sum(ttnn.multiply(q, q), dim=-1, keepdim=True, compute_kernel_config=c.cc)
        inv = ttnn.rsqrt(ttnn.add(ttnn.multiply(ss, 1.0 / hd), eps))
        a = ttnn.multiply(ttnn.multiply(ttnn.multiply(q, inv), wn[0]), cos)
        b = ttnn.multiply(ttnn.multiply(ttnn.multiply(qr, inv), wn[1]), sin)
        return ttnn.add(a, b)


# ========================================================================
# Fast batched traced decoder (paged self & cross KV caches, on-device argmax)
# ========================================================================

BFP8 = ttnn.bfloat8_b
BFP4 = ttnn.bfloat4_b
L1 = ttnn.L1_MEMORY_CONFIG
DRAM = ttnn.DRAM_MEMORY_CONFIG


class FastDecoder:
    """Batched Transformer decoder with static-slot paged self & cross KV caches,
    fused s_qkv & SwiGLU, custom C++ QKV/QK-norm/RoPE/shard, concat-heads & tile-argmax,
    cached page-table uploads, and TTNN trace replay."""

    def __init__(self, mesh, cons, cfg, max_slots=110, tp_max=448, w_dtype=BFP8, kv_dtype=BFP8,
                 cross_kv_dtype=BFP8, cross_v_dtype=None, fidelity=ttnn.MathFidelity.HiFi2, decode_k_steps=8):
        from ct2.tt.encoder import perm_to_llama_idx

        self.mesh = mesh
        self.cfg = cfg
        self.dc = dc = cfg.dec
        self.max_slots = max_slots
        self.tp_max = tp_max
        self.block_size = 64
        self.self_blocks_per_slot = -(-cfg.max_length // self.block_size)  # 8
        self.cross_blocks_per_slot = tp_max // self.block_size  # 7
        assert tp_max % self.block_size == 0
        self.Lmax = self.self_blocks_per_slot * self.block_size
        self.eos_id = int(cfg.eos_id)

        self.grid = mesh.compute_with_storage_grid_size()
        self.cg = ttnn.CoreGrid(y=self.grid.y, x=self.grid.x)
        self.cc_lin = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=fidelity, math_approx_mode=False,
            fp32_dest_acc_en=False, packer_l1_acc=True)
        self.cc_lofi = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False,
            fp32_dest_acc_en=False, packer_l1_acc=True)
        self.cc_hifi2 = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True)
        self.cc_norm = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=False)
        self.sdpa_dec_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.grid,
            q_chunk_size=0, k_chunk_size=64, exp_approx_mode=False)
        self.sdpa_self_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.grid,
            q_chunk_size=0, k_chunk_size=128, exp_approx_mode=False)

        D, H, KV, hd, ff, V = dc.d, dc.heads, dc.kv_heads, dc.head_dim, dc.ff, dc.vocab
        self.D, self.H, self.KV, self.hd, self.ff, self.V = D, H, KV, hd, ff, V
        self.scale = hd ** -0.5

        def put_w(t, dt=None):
            dt = w_dtype if dt is None else dt
            return ttnn.from_torch(t.contiguous().float(), dtype=dt, layout=ttnn.TILE_LAYOUT,
                                   device=mesh, memory_config=DRAM)

        def put_b(t):
            return ttnn.from_torch(t.contiguous().bfloat16(), dtype=BF16, layout=ttnn.TILE_LAYOUT,
                                   device=mesh, memory_config=L1)

        def put_rm_l1(t):
            return ttnn.from_torch(t.contiguous().bfloat16(), dtype=BF16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                   device=mesh, memory_config=L1)

        def put_bd(t):
            return ttnn.from_torch(t.contiguous().bfloat16(), dtype=BF16, layout=ttnn.TILE_LAYOUT,
                                   device=mesh, memory_config=DRAM)

        self.bridge = put_w(cons("multi_modal_projector.linear.weight", (D, cfg.enc.d)).t())
        E = cons("decoder.embed_tokens.weight", (V, D))
        self.emb = ttnn.from_torch(E.contiguous().bfloat16(), dtype=BF16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                   device=mesh, memory_config=DRAM)
        self.lm = put_w(E.t(), w_dtype)
        self.norm = put_rm_l1(cons("decoder.norm.weight", (D,)).reshape(1, D))

        # RoPE tables for decode (llama interleaved, [Lmax, hd] RM)
        inv_freq = 1.0 / (dc.rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float) / hd))
        freqs = torch.arange(self.Lmax, dtype=torch.float)[:, None] * inv_freq[None, :]
        emb = torch.repeat_interleave(freqs, 2, dim=-1)
        cos_raw = emb.cos()
        sin_raw = emb.sin()
        self.cos_table = ttnn.from_torch(cos_raw.bfloat16().contiguous(), dtype=BF16,
                                         layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=L1)
        self.sin_table = ttnn.from_torch(sin_raw.bfloat16().contiguous(), dtype=BF16,
                                         layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=L1)
        def put_rm_dram(t):
            return ttnn.from_torch(t.contiguous().bfloat16(), dtype=BF16,
                                   layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM)

        pi = perm_to_llama_idx(hd)
        self.layers = []
        for j in range(dc.layers):
            p = f"decoder.layers.{j}."
            g = lambda n, s: cons(p + n, s)
            L = {}
            for n in ("input_layernorm", "post_attention_layernorm", "final_layernorm"):
                w_n = g(n + ".weight", (D,))
                if j == 0 and n == "input_layernorm":
                    L[n] = put_b(w_n.reshape(1, 1, 1, D))
                else:
                    L[n] = put_rm_l1(w_n.reshape(1, D))
            wq = g("self_attn.q_proj.weight", (H * hd, D)).reshape(H, hd, D)[:, pi, :].reshape(H * hd, D)
            wk = g("self_attn.k_proj.weight", (KV * hd, D)).reshape(KV, hd, D)[:, pi, :].reshape(KV * hd, D)
            wv = g("self_attn.v_proj.weight", (KV * hd, D))
            L["s_qkv"] = put_w(torch.cat([wq, wk, wv], 0).t())
            sqn_w = g("self_attn.q_norm.weight", (hd,))[pi].float()
            skn_w = g("self_attn.k_norm.weight", (hd,))[pi].float()
            L["sqn"] = put_b(sqn_w.reshape(1, 1, 1, hd))
            L["skn"] = put_b(skn_w.reshape(1, 1, 1, hd))
            sqn_swap = sqn_w.reshape(-1, 2).flip(-1).reshape(-1)
            skn_swap = skn_w.reshape(-1, 2).flip(-1).reshape(-1)
            L["cos_q"] = put_rm_dram(cos_raw * sqn_w[None, :])
            L["sin_q"] = put_rm_dram(sin_raw * sqn_swap[None, :])
            L["cos_k"] = put_rm_dram(cos_raw * skn_w[None, :])
            L["sin_k"] = put_rm_dram(sin_raw * skn_swap[None, :])
            L["s_o"] = put_w(g("self_attn.o_proj.weight", (D, H * hd)).t())
            L["c_q"] = put_w(g("encoder_attn.q_proj.weight", (H * hd, D)).t())
            ck_w = g("encoder_attn.k_proj.weight", (H * hd, D))
            cv_w = g("encoder_attn.v_proj.weight", (H * hd, D))
            L["c_k"] = put_w(ck_w.t())
            L["c_v"] = put_w(cv_w.t())
            L["c_kv"] = put_w(torch.cat([ck_w, cv_w], 0).t())
            L["c_o"] = put_w(g("encoder_attn.o_proj.weight", (D, H * hd)).t())
            cqn_w = g("encoder_attn.q_norm.weight", (hd,))
            L["cqn"] = put_b(cqn_w.reshape(1, 1, 1, hd))
            L["cqn_scaled"] = put_b((cqn_w * self.scale).reshape(1, 1, 1, hd))
            L["ckn"] = put_b(g("encoder_attn.k_norm.weight", (hd,)).reshape(1, 1, 1, hd))
            # ttnn.swiglu computes first_half * silu(second_half) -> concat [up, gate]
            wg = g("mlp.gate_proj.weight", (ff, D))
            wu = g("mlp.up_proj.weight", (ff, D))
            L["w_ug"] = put_w(torch.cat([wu, wg], 0).t())
            L["down"] = put_w(g("mlp.down_proj.weight", (D, ff)).t())
            self.layers.append(L)

        # Decode batch size up to 11x full grid (1210 seqs = 11 seqs/core on 110 cores); tile-padded width B_pad
        max_cores = self.grid.x * self.grid.y
        self.B_dec = min(max_cores * 11, max(32, int(max_slots)))
        if self.B_dec > max_cores:
            assert self.B_dec % max_cores == 0, f"B_dec={self.B_dec} > {max_cores} must be a multiple of {max_cores}"
        self.B_pad = ((self.B_dec + 31) // 32) * 32

        # Tuned 1D-multicast ProgramConfigs for decoder linears (M = B_pad // 32 tiles)
        pm = self.B_pad // 32
        def _pc1d(gx, gy, bw, pn, sh, sw):
            return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
                in0_block_w=bw, out_subblock_h=sh, out_subblock_w=sw,
                per_core_M=pm, per_core_N=pn, fuse_batch=True, fused_activation=None, mcast_in0=True)

        def _pc2d(gx, gy, bw, pm2, pn, sh, sw):
            return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
                in0_block_w=bw, out_subblock_h=sh, out_subblock_w=sw,
                per_core_M=pm2, per_core_N=pn, transpose_mcast=False, fused_activation=None)

        if pm in (4, 7, 8, 11, 14, 18, 21, 25, 28, 35, 38) and D == 1024 and H == 8 and KV == 4 and ff == 3072 and V == 16384:
            if pm == 38:
                # 2D-mcast tuned configs for B_dec=1210 (B_pad=1216, M=38 tiles -> per_core_M=4 across ALL 11x10=110 cores!):
                self.pc_sqkv = _pc2d(11, 10, 16, 4, 6, 2, 3)
                self.pc_dd   = _pc2d(11, 10, 16, 4, 3, 1, 3)
                self.pc_wug  = _pc2d(11, 10, 8, 4, 18, 2, 3)
                self.pc_down = _pc2d(11, 10, 16, 4, 3, 1, 3)
                self.pc_lm   = _pc1d(11, 10, 4, 5, 1, 5)
            elif pm == 35:
                # 2D-mcast tuned configs for B_dec=1100 (B_pad=1120, M=35 tiles -> per_core_M=4 across 11x9=99 cores!):
                self.pc_sqkv = _pc2d(11, 10, 16, 4, 6, 2, 3)
                self.pc_dd   = _pc2d(11, 9, 8, 4, 3, 4, 1)
                self.pc_wug  = _pc2d(11, 9, 8, 4, 18, 1, 6)
                self.pc_down = _pc2d(11, 9, 12, 4, 3, 1, 3)
                self.pc_lm   = _pc1d(11, 10, 4, 5, 1, 5)
            elif pm == 28:
                # 2D-mcast tuned configs for B_dec=880 (B_pad=896, M=28 tiles -> per_core_M=3 across ALL 11x10=110 cores!):
                self.pc_sqkv = _pc2d(11, 10, 16, 3, 6, 3, 2)
                self.pc_dd   = _pc2d(11, 10, 16, 3, 3, 1, 3)
                self.pc_wug  = _pc2d(11, 10, 16, 3, 18, 3, 2)
                self.pc_down = _pc2d(11, 10, 16, 3, 3, 1, 3)
                self.pc_lm   = _pc1d(11, 10, 4, 5, 1, 5)
            elif pm == 25:
                # 2D-mcast tuned configs for B_dec=770 (B_pad=800, M=25 tiles -> per_core_M=3 across 11x9=99 cores!):
                self.pc_sqkv = _pc2d(11, 9, 16, 3, 6, 3, 2)
                self.pc_dd   = _pc2d(11, 9, 16, 3, 3, 1, 3)
                self.pc_wug  = _pc2d(11, 9, 16, 3, 18, 3, 2)
                self.pc_down = _pc2d(11, 9, 16, 3, 3, 1, 3)
                self.pc_lm   = _pc1d(11, 10, 4, 5, 1, 5)
            elif pm == 21:
                # 2D-mcast tuned configs for B_dec=660 (B_pad=672, M=21=3*7 tiles -> across 11x7=77 cores!):
                self.pc_sqkv = _pc2d(11, 7, 16, 3, 6, 3, 2)
                self.pc_dd   = _pc2d(11, 7, 16, 3, 3, 1, 3)
                self.pc_wug  = _pc2d(11, 7, 16, 3, 18, 3, 2)
                self.pc_down = _pc2d(11, 7, 16, 3, 3, 1, 3)
                self.pc_lm   = _pc1d(11, 10, 8, 5, 1, 5)
            elif pm == 18:
                # 2D-mcast tuned configs for B_dec=550 (B_pad=576, M=18=2*9 tiles -> 2x3 subblocks across 11x9=99 cores!):
                self.pc_sqkv = _pc2d(11, 9, 16, 2, 6, 2, 3)
                self.pc_dd   = _pc2d(11, 9, 16, 2, 3, 2, 3)
                self.pc_wug  = _pc2d(11, 9, 16, 2, 18, 2, 3)
                self.pc_down = _pc2d(11, 9, 16, 2, 3, 2, 3)
                self.pc_lm   = _pc1d(11, 10, 8, 5, 1, 5)
            elif pm == 14:
                # 2D-mcast tuned configs for B_dec=440 (B_pad=448, M=14=2*7 tiles -> 2x3 subblocks across 11x7 grid!):
                # dd=0.0123ms (2x faster than B=330!), sqkv=0.0219ms, w_ug=0.0482ms, down=0.0244ms, lm=0.1135ms!
                self.pc_sqkv = _pc2d(11, 7, 16, 2, 6, 2, 3)
                self.pc_dd   = _pc2d(11, 7, 16, 2, 3, 2, 3)
                self.pc_wug  = _pc2d(11, 7, 16, 2, 18, 2, 3)
                self.pc_down = _pc2d(11, 7, 16, 2, 3, 2, 3)
                self.pc_lm   = _pc1d(11, 10, 16, 5, 1, 5)
            elif pm == 11:
                # 2D-mcast tuned configs for B_dec=330 (B_pad=352, M=11 tiles):
                # cuts dd 0.0366->0.0246ms (x12), down 0.0609->0.0274ms (x4), s_qkv 0.0438->0.0247ms (x4)!
                self.pc_sqkv = _pc2d(11, 6, 32, 2, 6, 1, 6)
                self.pc_dd   = _pc2d(11, 4, 32, 3, 3, 1, 3)
                self.pc_wug  = _pc1d(11, 10, 16, 2, 1, 2)
                self.pc_down = _pc2d(11, 4, 32, 3, 3, 1, 3)
                self.pc_lm   = _pc1d(11, 10, 32, 5, 1, 5)
            else:
                sh4 = 4 if (pm % 4 == 0) else 1
                self.pc_sqkv = _pc1d(8, 8, 32, 1, sh4, 1)
                self.pc_dd   = _pc1d(4, 8, 32, 1, sh4, 1)
                self.pc_wug  = _pc1d(11, 10, 16, 2, sh4, 2)
                self.pc_down = _pc1d(8, 4, 32, 1, sh4, 1)
                self.pc_lm   = _pc1d(11, 10, 16, 5, 1, 5)
            # Exact 103-core WIDTH_SHARDED output config for lm_head (512 tiles = 102*5 + 2)
            _lm_grid = ttnn.CoreRangeSet({
                ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 8)),
                ttnn.CoreRange(ttnn.CoreCoord(0, 9), ttnn.CoreCoord(3, 9)),
            })
            self.mc_lm_ws = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(_lm_grid, (self.B_pad, 160), ttnn.ShardOrientation.ROW_MAJOR),
            )
        else:
            self.pc_sqkv = self.pc_dd = self.pc_wug = self.pc_down = self.pc_lm = None
            self.mc_lm_ws = None

        tm_one = torch.zeros(1, 1, 32, 32, dtype=torch.bfloat16)
        for i in range(0, 32, 2):
            tm_one[0, 0, i, i + 1] = 1.0
            tm_one[0, 0, i + 1, i] = -1.0
        self.tm_one = ttnn.from_torch(tm_one, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=L1)

        # Allocate physical paged KV caches in DRAM (+1 dummy sink slot for in-trace encoder/prompt fill)
        self.kv_dtype = kv_dtype
        self.cross_kv_dtype = cross_kv_dtype
        self.cross_v_dtype = cross_kv_dtype if cross_v_dtype is None else cross_v_dtype
        self.decode_k_steps = int(decode_k_steps)
        self.self_sink_slot = self.B_dec
        self.cross_sink_slot = self.B_dec
        z_self = torch.zeros((self.B_dec + 1) * self.self_blocks_per_slot, KV, self.block_size, hd, dtype=torch.bfloat16)
        z_cross = torch.zeros((self.B_dec + 1) * self.cross_blocks_per_slot, H, self.block_size, hd, dtype=torch.bfloat16)
        self.self_k = [ttnn.from_torch(z_self, dtype=kv_dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DRAM)
                       for _ in range(dc.layers)]
        self.self_v = [ttnn.from_torch(z_self, dtype=kv_dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DRAM)
                       for _ in range(dc.layers)]
        self.cross_k = [ttnn.from_torch(z_cross, dtype=cross_kv_dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DRAM)
                        for _ in range(dc.layers)]
        self.cross_v = [ttnn.from_torch(z_cross, dtype=self.cross_v_dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DRAM)
                        for _ in range(dc.layers)]

        self.self_pt_all = torch.arange((self.B_dec + 1) * self.self_blocks_per_slot, dtype=torch.int32).reshape(
            self.B_dec + 1, self.self_blocks_per_slot)
        self.cross_pt_all = torch.arange((self.B_dec + 1) * self.cross_blocks_per_slot, dtype=torch.int32).reshape(
            self.B_dec + 1, self.cross_blocks_per_slot)

        # Persistent zero-copy HostBuffers & device inputs for traced decode (1-step & K-step)
        from ct2.tt.encoder import _alloc_zc_host_buf
        B = self.B_dec
        Bp = self.B_pad
        K = self.decode_k_steps
        self._zc_tt = {}
        self._zc_sh = {}
        self._zc_tt["tok"], self._zc_sh["tok"], self._tok_pad_host = _alloc_zc_host_buf((1, Bp), torch.int32, ttnn.uint32)
        self._zc_tt["pos"], self._zc_sh["pos"], self._pos_zc_host = _alloc_zc_host_buf((B,), torch.int32, ttnn.int32)
        self._zc_tt["pos_k"], self._zc_sh["pos_k"], self._pos_k_zc_host = _alloc_zc_host_buf((K, B), torch.int32, ttnn.int32)
        self._zc_tt["spt"], self._zc_sh["spt"], self._spt_zc_host = _alloc_zc_host_buf((B, self.self_blocks_per_slot), torch.int32, ttnn.int32)
        self._zc_tt["cpt"], self._zc_sh["cpt"], self._cpt_zc_host = _alloc_zc_host_buf((B, self.cross_blocks_per_slot), torch.int32, ttnn.int32)
        self._zc_tt["cpos"], self._zc_sh["cpos"], self._cpos_zc_host = _alloc_zc_host_buf((B,), torch.int32, ttnn.int32)
        self._copy_h2d = ttnn.copy_host_to_device_tensor.function
        self._to_torch = ttnn.to_torch.function

        self.tok_dev = ttnn.from_torch(self._tok_pad_host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM)
        self.pos_dev = ttnn.from_torch(torch.full((B,), -1, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM)
        self.pos_k_dev = ttnn.from_torch(torch.full((K, B), -1, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM)
        self.spt_dev = ttnn.from_torch(self.self_pt_all[:B].clone(), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM)
        self.cpt_dev = ttnn.from_torch(self.cross_pt_all[:B].clone(), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM)
        self.cpos_dev = ttnn.from_torch(torch.full((B,), -1, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM)
        self.trace_id = None
        self.out_dev = None
        self.trace_k_id = None
        self.out_k_dev = None

    def _lin(self, x, w, pc, cc=None, mc=L1, dtype=BF16):
        cc = self.cc_lin if cc is None else cc
        if pc is not None:
            return ttnn.linear(x, w, program_config=pc, memory_config=mc, compute_kernel_config=cc, dtype=dtype)
        return ttnn.linear(x, w, core_grid=self.cg, memory_config=mc, compute_kernel_config=cc, dtype=dtype)

    def _decode_body(self, tok_dev, pos_dev, spt_dev, cpt_dev, cpos_dev, return_logits=False, update_state=False):
        B, Bp = self.B_dec, self.B_pad
        D, H, KV = self.D, self.H, self.KV
        ct2_exp = ttnn._ttnn.operations.experimental
        x = ttnn.embedding(tok_dev, self.emb, layout=ttnn.TILE_LAYOUT, memory_config=L1)
        x = ttnn.reshape(x, (1, 1, Bp, D))

        h = ttnn.rms_norm(x, epsilon=self.dc.eps, weight=self.layers[0]["input_layernorm"],
                          memory_config=L1, compute_kernel_config=self.cc_norm)
        n_layers = len(self.layers)
        for j, L in enumerate(self.layers):
            # --- Self-attention (1D-mcast s_qkv + fused QKV/QK-norm/RoPE/BFP8 self-KV update + dual-NOC GQA SDPA + concat) ---
            qkv = self._lin(h, L["s_qkv"], self.pc_sqkv)
            ttnn.deallocate(h)
            q_rot = ct2_exp.ct2_dec_qkv_rope_cache_update(
                qkv, L["cos_q"], L["sin_q"], L["cos_k"], L["sin_k"], self.tm_one,
                pos_dev, self.self_k[j], self.self_v[j], spt_dev, self.dc.eps, B, H, KV)
            ttnn.deallocate(qkv)

            o_t = ct2_exp.ct2_dec_cross_sdpa(
                q_rot, self.self_k[j], self.self_v[j], spt_dev, pos_dev, self.scale, B, H, KV, False)
            ttnn.deallocate(q_rot)
            a = self._lin(o_t, L["s_o"], self.pc_dd, dtype=BFP8)
            ttnn.deallocate(o_t)
            h = ct2_exp.ct2_add_rmsnorm(x, a, L["post_attention_layernorm"], self.dc.eps, False); ttnn.deallocate(a)

            # --- Cross-attention (fused Q-split + Q-norm + dual-NOC single-shot SDPA + fused concat!) ---
            cq_lin = self._lin(h, L["c_q"], self.pc_dd)
            ttnn.deallocate(h)
            co_t = ct2_exp.ct2_dec_cross_sdpa(
                cq_lin, self.cross_k[j], self.cross_v[j], cpt_dev, cpos_dev,
                self.scale, B, H, H, False, L["cqn_scaled"], self.dc.eps)
            ttnn.deallocate(cq_lin)
            a = self._lin(co_t, L["c_o"], self.pc_dd, dtype=BFP8)
            ttnn.deallocate(co_t)
            h = ct2_exp.ct2_add_rmsnorm(x, a, L["final_layernorm"], self.dc.eps, False); ttnn.deallocate(a)

            # --- SwiGLU MLP (2D-mcast fused w_ug -> BFP8 + 1-tensor ct2_act_mul mode 7 BFP8 + 2D-mcast down -> BFP8) ---
            ug = self._lin(h, L["w_ug"], self.pc_wug, dtype=BFP8)
            ttnn.deallocate(h)
            gu = ct2_exp.ct2_act_mul(ug, ug, 7); ttnn.deallocate(ug)
            m = self._lin(gu, L["down"], self.pc_down, dtype=BFP8)
            ttnn.deallocate(gu)
            next_w = self.layers[j + 1]["input_layernorm"] if j + 1 < n_layers else self.norm
            h = ct2_exp.ct2_add_rmsnorm(x, m, next_w, self.dc.eps, False); ttnn.deallocate(m)

        ttnn.deallocate(x)
        lm_mc = DRAM if return_logits else (self.mc_lm_ws if self.mc_lm_ws is not None else L1)
        logits = self._lin(h, self.lm, None if return_logits else self.pc_lm, mc=lm_mc)
        ttnn.deallocate(h)
        if return_logits:
            return logits
        if update_state and self.mc_lm_ws is not None:
            toks = ct2_exp.ct2_tile_argmax(logits, B, self.V, pos_dev, cpos_dev, self.eos_id, self.Lmax)
        else:
            toks = ct2_exp.ct2_tile_argmax(logits, B, self.V)
        ttnn.deallocate(logits)
        return toks

    def _decode_k_body(self):
        B = self.B_dec
        K = self.decode_k_steps
        cur_tok = self.tok_dev
        outs = []
        use_inplace = self.mc_lm_ws is not None
        for k in range(K):
            if use_inplace:
                out_k = self._decode_body(
                    cur_tok, self.pos_dev, self.spt_dev, self.cpt_dev, self.cpos_dev,
                    update_state=(k + 1 < K),
                )
            else:
                pos_k = ttnn.reshape(ttnn.slice(self.pos_k_dev, (k, 0), (k + 1, B)), (B,))
                out_k = self._decode_body(cur_tok, pos_k, self.spt_dev, self.cpt_dev, self.cpos_dev)
                ttnn.deallocate(pos_k)
            cur_tok = out_k
            outs.append(out_k)
        out_all = ttnn.concat(outs, dim=0, memory_config=DRAM)
        for o in outs:
            ttnn.deallocate(o)
        return out_all

    def warmup(self):
        out = self._decode_body(self.tok_dev, self.pos_dev, self.spt_dev, self.cpt_dev, self.cpos_dev)
        out_d = ttnn.to_memory_config(out, DRAM); ttnn.deallocate(out); ttnn.deallocate(out_d)
        if self.decode_k_steps > 1:
            out_k = self._decode_k_body()
            ttnn.deallocate(out_k)

    def capture_trace(self):
        tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        out_l1 = self._decode_body(self.tok_dev, self.pos_dev, self.spt_dev, self.cpt_dev, self.cpos_dev)
        self.out_dev = ttnn.to_memory_config(out_l1, DRAM); ttnn.deallocate(out_l1)
        ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
        self.trace_id = tid
        if self.decode_k_steps > 1:
            tid_k = ttnn.begin_trace_capture(self.mesh, cq_id=0)
            self.out_k_dev = self._decode_k_body()
            ttnn.end_trace_capture(self.mesh, tid_k, cq_id=0)
            self.trace_k_id = tid_k

    def release_trace(self):
        if self.trace_k_id is not None:
            ttnn.release_trace(self.mesh, self.trace_k_id)
            self.trace_k_id = None
        if self.trace_id is not None:
            ttnn.release_trace(self.mesh, self.trace_id)
            self.trace_id = None
        self._tok_pad_host = None
        self._pos_zc_host = None
        self._pos_k_zc_host = None
        self._spt_zc_host = None
        self._cpt_zc_host = None
        self._cpos_zc_host = None
        self._zc_sh.clear()
        self._zc_tt.clear()

    def _upload_inputs(self, tokens_i32, pos_i32, spt_i32=None, cpt_i32=None, cpos_i32=None):
        copy_h2d = self._copy_h2d
        self._tok_pad_host[0, :self.B_dec].copy_(tokens_i32.reshape(-1)[:self.B_dec])
        copy_h2d(self._zc_tt["tok"], self.tok_dev)
        self._pos_zc_host.copy_(pos_i32)
        copy_h2d(self._zc_tt["pos"], self.pos_dev)
        if spt_i32 is not None:
            self._spt_zc_host.copy_(spt_i32)
            copy_h2d(self._zc_tt["spt"], self.spt_dev)
        if cpt_i32 is not None:
            self._cpt_zc_host.copy_(cpt_i32)
            copy_h2d(self._zc_tt["cpt"], self.cpt_dev)
        if cpos_i32 is not None:
            self._cpos_zc_host.copy_(cpos_i32)
            copy_h2d(self._zc_tt["cpos"], self.cpos_dev)

    def step_batch(self, tokens_i32, pos_i32, spt_i32=None, cpt_i32=None, cpos_i32=None):
        """Traced batched decode returning [B_dec] int64 argmax token ids."""
        self._upload_inputs(tokens_i32, pos_i32, spt_i32, cpt_i32, cpos_i32)
        ttnn.execute_trace(self.mesh, self.trace_id, cq_id=0, blocking=False)
        return self._to_torch(self.out_dev).reshape(-1)[:self.B_dec].to(torch.int64)

    def step_batch_k(self, tokens_i32, pos_k_i32, rpos_k_i32=None, spt_i32=None, cpt_i32=None, cpos_i32=None,
                     during_trace_fn=None):
        """Traced K-step on-device batched decode returning [B_dec, K] int64 argmax token ids."""
        copy_h2d = self._copy_h2d
        self._tok_pad_host[0, :self.B_dec].copy_(tokens_i32.reshape(-1)[:self.B_dec])
        copy_h2d(self._zc_tt["tok"], self.tok_dev)
        if self.mc_lm_ws is not None:
            pos0 = pos_k_i32[0] if pos_k_i32.dim() == 2 else pos_k_i32
            self._pos_zc_host.copy_(pos0)
            copy_h2d(self._zc_tt["pos"], self.pos_dev)
        else:
            self._pos_k_zc_host.copy_(pos_k_i32)
            copy_h2d(self._zc_tt["pos_k"], self.pos_k_dev)
        if spt_i32 is not None:
            self._spt_zc_host.copy_(spt_i32)
            copy_h2d(self._zc_tt["spt"], self.spt_dev)
        if cpt_i32 is not None:
            self._cpt_zc_host.copy_(cpt_i32)
            copy_h2d(self._zc_tt["cpt"], self.cpt_dev)
        if cpos_i32 is not None:
            self._cpos_zc_host.copy_(cpos_i32)
        if cpos_i32 is not None or self.mc_lm_ws is not None:
            copy_h2d(self._zc_tt["cpos"], self.cpos_dev)
        ttnn.execute_trace(self.mesh, self.trace_k_id, cq_id=0, blocking=False)
        if during_trace_fn is not None:
            during_trace_fn()
        return self._to_torch(self.out_k_dev).reshape(self.decode_k_steps, self.B_pad)[:, :self.B_dec].t().contiguous().to(torch.int64)

    def step_batch_logits(self, tokens_i32, pos_i32, spt_i32=None, cpt_i32=None, cpos_i32=None):
        """Fallback eager batched decode returning [B_dec, 1, V] float32 logits (for host sampling)."""
        self._upload_inputs(tokens_i32, pos_i32, spt_i32, cpt_i32, cpos_i32)
        lg = self._decode_body(self.tok_dev, self.pos_dev, self.spt_dev, self.cpt_dev, self.cpos_dev,
                               return_logits=True)
        out = ttnn.to_torch(lg).reshape(self.B_pad, 1, -1)[:self.B_dec, :, :self.V].float()
        ttnn.deallocate(lg)
        return out
