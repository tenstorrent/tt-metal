# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Optimized batched + traced Transformer decoder for Cohere Transcribe 2.0 on Blackhole (ttnn).

Key optimizations:
- Persistent per-chip caches at fixed DRAM addresses: bfloat8_b self-KV [B_dec, kv_heads, DEC_CACHE_LEN, head_dim],
  bfloat4_b cross-K and bfloat8_b cross-V [B_dec, heads, ENC_CACHE_LEN, head_dim].
- True GQA, interleaved RoPE, fused QKV norm + RoPE + cache update and a custom decode SDPA (ttnn.experimental.ct2_*).
- On-device greedy argmax feeding the next step's inputs (ct2_argmax_feedback).
- Full static trace capture for BOTH prompt prefill (B_enc chunks, P=32) AND decode (B_dec slots).
"""
import torch
import ttnn

from ct2.tt.ops import BF16, BFP8, get_trans_mat, interleave_perm, perm_heads_weight, rope_tables_llama
from ct2.tt.encoder import ENC_BATCH, TP_FIXED

ENC_CACHE_LEN = 480  # St=15 (odd): head_stride=60 ≡ 4 (mod 8) -> exact 8-bank GDDR6 balance across kv_xor!
DEC_CACHE_LEN = 992  # St=31 (odd): 512 logical + 480 shrink headroom, head_stride=124 ≡ 4 (mod 8) -> 8-bank balance!
PREFILL_P = 32  # Prompt is 6 tokens (padded to 1 tile = 32)


class FastDecoder:
    """Batched traced decoder on a single chip holding B_dec physical slots."""

    def __init__(self, chip, cons, cfg, B_dec=96, B_enc=ENC_BATCH, w_dtype=BFP8, kv_dtype=BFP8):
        self.chip = chip
        self.dev = chip.mesh
        self.cfg = cfg
        self.dc = dc = cfg.dec
        self.B_dec = B_dec
        self.B_enc = B_enc
        self.Lmax = 512
        self.w_dtype = w_dtype
        self.kv_dtype = kv_dtype

        D, H, KV, hd, ff, V = dc.d, dc.heads, dc.kv_heads, dc.head_dim, dc.ff, dc.vocab
        put = chip.put

        # Sharded memory config for decode SDPA: 1 core per slot for B_dec<=110, or U=B_dec/110 slots per core (e.g. U=2 for B_dec=220)
        num_sdpa_cores = min(B_dec, chip.grid.x * chip.grid.y)
        assert B_dec % num_sdpa_cores == 0, f"B_dec={B_dec} must be divisible by {num_sdpa_cores}"
        u_batch = B_dec // num_sdpa_cores
        self.batch_grid = ttnn.num_cores_to_corerangeset(num_sdpa_cores, chip.grid, row_wise=True)
        self.sdpa_sharded_memcfg = ttnn.create_sharded_memory_config(
            shape=(u_batch * 32, hd),
            core_grid=self.batch_grid,
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self.sdpa_dec_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(chip.grid.x, chip.grid.y),
            q_chunk_size=32,
            k_chunk_size=64,
            exp_approx_mode=False,
        )
        self.sdpa_cross_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(chip.grid.x, chip.grid.y),
            q_chunk_size=32,
            k_chunk_size=64,
            exp_approx_mode=False,
        )
        self.sdpa_prefill_self_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(chip.grid.x, chip.grid.y),
            q_chunk_size=32,
            k_chunk_size=32,
            exp_approx_mode=False,
        )
        self.sdpa_prefill_cross_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(chip.grid.x, chip.grid.y),
            q_chunk_size=32,
            k_chunk_size=64,
            exp_approx_mode=False,
        )
        self.sdpa_prefill_cross_cfg_32 = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(chip.grid.x, chip.grid.y),
            q_chunk_size=32,
            k_chunk_size=32,
            exp_approx_mode=False,
        )

        # ---- Tuned 1D multicast matmul configs for B_dec=96 (M_tiles=3) and prefill M=128 (M_tiles=4)
        def _mk1d(gx, gy, ibw, pm, pn, sbw=None, fused_act=None):
            return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=(gx, gy),
                in0_block_w=ibw,
                out_subblock_h=1,
                out_subblock_w=sbw if sbw is not None else min(pn, 4),
                per_core_M=pm,
                per_core_N=pn,
                fuse_batch=True,
                fused_activation=fused_act,
                mcast_in0=True,
            )

        def _mk2d(gx, gy, ibw, pm, pn, sbw=None, fused_act=None):
            return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=(gx, gy),
                in0_block_w=ibw,
                out_subblock_h=1,
                out_subblock_w=sbw if sbw is not None else min(pn, 4),
                per_core_M=pm,
                per_core_N=pn,
                transpose_mcast=False,
                fused_activation=fused_act,
            )

        silu_act = (ttnn.UnaryOpType.SILU, False)
        dec_m_tiles = (B_dec + 31) // 32
        use_dec_pc = (
            B_dec in (96, 108, 110, 220, 330, 440) and D == 1024 and ff == 3072 and V == 16384
            and H == 8 and KV == 4 and chip.grid.x >= 11 and chip.grid.y >= 10
        )
        if use_dec_pc:
            if dec_m_tiles <= 10:
                self.pc_dec_qkv = _mk1d(8, 8, 16, dec_m_tiles, 1, 1)
                self.pc_dec_sq = _mk2d(11, dec_m_tiles, 16, 1, 3, 3)
                self.pc_dec_wgu = _mk1d(11, 9, 16, dec_m_tiles, 2, 2)
                self.pc_dec_dn = _mk2d(11, dec_m_tiles, 24, 1, 3, 3)
                self.pc_dec_lm = None  # default auto-grid beats 1d(11,10)
            else:
                # B_dec=330 (M_tiles=11 -> gy=6, pm=2) / B_dec=440 (M_tiles=14 -> gy=7, pm=2):
                # 2D multicast on 11 x gy (pm=2, pn=3) + ibw=16/24 matching B_dec=220 accumulation order
                gy_2d = (dec_m_tiles + 1) // 2
                self.pc_dec_qkv = _mk1d(8, 8, 16, dec_m_tiles, 1, 1)
                self.pc_dec_sq = _mk2d(11, gy_2d, 16, 2, 3, 3)
                self.pc_dec_wgu = _mk1d(11, 9, 16, dec_m_tiles, 2, 2)
                self.pc_dec_dn = _mk2d(11, gy_2d, 24, 2, 3, 3)
                self.pc_dec_lm = None
        else:
            self.pc_dec_qkv = self.pc_dec_sq = self.pc_dec_wgu = self.pc_dec_dn = self.pc_dec_lm = None

        pf_m_tiles = (B_enc * PREFILL_P) // 32
        use_pf_pc = (
            B_enc in (4, 5, 10) and (B_enc * PREFILL_P) % 32 == 0 and D == 1024 and ff == 3072 and V == 16384
            and H == 8 and KV == 4 and chip.grid.x >= 11 and chip.grid.y >= 10
        )
        if use_pf_pc:
            if B_enc == 10:
                self.pc_pf_qkv = _mk1d(8, 8, 8, pf_m_tiles, 1, 1)
                self.pc_pf_sq = _mk2d(11, 5, 16, 2, 3, 3)
                self.pc_pf_wgu = _mk1d(11, 9, 8, pf_m_tiles, 2, 2)
                self.pc_pf_dn = _mk2d(11, 5, 16, 2, 3, 3)
                self.pc_pf_lm = _mk1d(11, 10, 8, pf_m_tiles, 5, 5)
            else:
                self.pc_pf_qkv = _mk1d(8, 8, 32, pf_m_tiles, 1, 1)
                self.pc_pf_sq = _mk2d(11, pf_m_tiles, 32, 1, 3, 3)
                self.pc_pf_wgu = _mk1d(11, 9, 32, pf_m_tiles, 2, 2)
                self.pc_pf_dn = _mk2d(11, pf_m_tiles, 16, 1, 3, 3)
                self.pc_pf_lm = _mk1d(11, 10, 16, pf_m_tiles, 5, 5)
        else:
            self.pc_pf_qkv = self.pc_pf_sq = self.pc_pf_wgu = self.pc_pf_dn = self.pc_pf_lm = None

        # ---- Weights
        E = cons("decoder.embed_tokens.weight", (V, D))
        self.emb = put(E, BF16, ttnn.ROW_MAJOR_LAYOUT)
        self.lm = put(E.t(), w_dtype)
        self.norm = put(cons("decoder.norm.weight", (D,)).reshape(1, 1, 1, D), BF16, ttnn.ROW_MAJOR_LAYOUT)

        perm = interleave_perm(hd)
        self.layers = []
        for j in range(dc.layers):
            bp = f"decoder.layers.{j}."
            g = lambda n, s: cons(bp + n, s)
            L = {}
            for n in ("input_layernorm", "post_attention_layernorm", "final_layernorm"):
                lay = ttnn.TILE_LAYOUT if (j == 0 and n == "input_layernorm") else ttnn.ROW_MAJOR_LAYOUT
                L[n] = put(g(n + ".weight", (D,)).reshape(1, 1, 1, D), BF16, lay)
            wq = perm_heads_weight(g("self_attn.q_proj.weight", (H * hd, D)), H, hd)
            wk = perm_heads_weight(g("self_attn.k_proj.weight", (KV * hd, D)), KV, hd)
            wv = g("self_attn.v_proj.weight", (KV * hd, D))
            L["w_qkv"] = put(torch.cat([wq, wk, wv], 0).t(), w_dtype)
            L["sqn"] = put(g("self_attn.q_norm.weight", (hd,))[perm].reshape(1, 1, 1, hd), BF16, memory_config=ttnn.L1_MEMORY_CONFIG)
            L["skn"] = put(g("self_attn.k_norm.weight", (hd,))[perm].reshape(1, 1, 1, hd), BF16, memory_config=ttnn.L1_MEMORY_CONFIG)
            L["s_o"] = put(g("self_attn.o_proj.weight", (D, H * hd)).t(), w_dtype)
            L["c_q"] = put(g("encoder_attn.q_proj.weight", (H * hd, D)).t(), w_dtype)
            L["c_o"] = put(g("encoder_attn.o_proj.weight", (D, H * hd)).t(), w_dtype)
            L["cqn"] = put(g("encoder_attn.q_norm.weight", (hd,)).reshape(1, 1, 1, hd), BF16, memory_config=ttnn.L1_MEMORY_CONFIG)
            wg_t = g("mlp.gate_proj.weight", (ff, D))
            wu_t = g("mlp.up_proj.weight", (ff, D))
            L["wgu"] = put(torch.cat([wg_t, wu_t], 0).t(), w_dtype)
            L["down"] = put(g("mlp.down_proj.weight", (D, ff)).t(), w_dtype)
            self.layers.append(L)

        # ---- On-device RoPE tables
        cos, sin = rope_tables_llama(DEC_CACHE_LEN, hd, dc.rope_theta)
        self.cos_table_rm = put(cos, BF16, ttnn.ROW_MAJOR_LAYOUT)
        self.sin_table_rm = put(sin, BF16, ttnn.ROW_MAJOR_LAYOUT)
        self.pf_cos = put(cos[:PREFILL_P].reshape(1, 1, PREFILL_P, hd), BF16)
        self.pf_sin = put(sin[:PREFILL_P].reshape(1, 1, PREFILL_P, hd), BF16)
        self.trans_mat = put(get_trans_mat(), BF16, memory_config=ttnn.L1_MEMORY_CONFIG)

        # ---- Persistent KV caches in DRAM
        # cross_k is RMS-normalized right before quantization, so BFP4 halves cross-K DRAM bandwidth
        # (~0.56 ms/step faster decode!) while preserving or improving WER; cross_v stays BFP8.
        self.self_k = [put(torch.zeros(B_dec, KV, DEC_CACHE_LEN, hd), kv_dtype) for _ in range(dc.layers)]
        self.self_v = [put(torch.zeros(B_dec, KV, DEC_CACHE_LEN, hd), kv_dtype) for _ in range(dc.layers)]
        self.cross_k = [put(torch.zeros(B_dec, H, ENC_CACHE_LEN, hd), ttnn.bfloat4_b) for _ in range(dc.layers)]
        self.cross_v = [put(torch.zeros(B_dec, H, ENC_CACHE_LEN, hd), kv_dtype) for _ in range(dc.layers)]

        # ---- Persistent traced prefill I/O buffers (B_enc x PREFILL_P)
        # Reuses enc.attn_mask_small directly as cross-attention mask (zero extra H2D tilize!)
        # and scatters KV caches directly via ct2_scatter_kv inside the trace!
        self._pf_tok_mat = torch.zeros((B_enc, PREFILL_P), dtype=torch.int32)
        self._pf_tok_flat = self._pf_tok_mat.reshape(1, B_enc * PREFILL_P)
        self._pf_slots_h = torch.full((1, 1, 1, B_enc), -1, dtype=torch.int32)
        self._pf_row_idx_h = torch.tensor([i * PREFILL_P + 5 for i in range(B_enc)], dtype=torch.int32).reshape(1, 1, 1, B_enc)
        self.pf_toks_dev = ttnn.from_torch(
            self._pf_tok_flat,
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev,
        )
        self.pf_slots_devs = [
            ttnn.from_torch(
                self._pf_slots_h,
                dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev,
            )
            for _ in range(3)
        ]
        self.pf_slots_dev = self.pf_slots_devs[0]
        self.pf_row_indices_dev = ttnn.from_torch(
            self._pf_row_idx_h,
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev,
        )
        self._pf_topk_idx = ttnn.from_torch(
            torch.zeros((1, B_enc), dtype=torch.int32),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev,
        )
        self._pf_topk_ring = [
            ttnn.from_torch(torch.zeros((1, B_enc), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
            for _ in range(42)
        ]
        self._pf_tid = None
        self._last_pf_prompts_key = None

        # ---- Persistent traced decode I/O buffers (B_dec)
        self.toks_dev = ttnn.from_torch(torch.zeros((1, B_dec), dtype=torch.int32), dtype=ttnn.uint32,
                                        layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
        self._dec_toks_ring = [
            ttnn.from_torch(torch.zeros((1, B_dec), dtype=torch.int32), dtype=ttnn.uint32,
                            layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
            for _ in range(4)
        ]
        self._dec_ring_idx = 0
        self._last_dec_ring_slot = 0
        self._decode_tids = []
        self.cur_pos_dev = ttnn.from_torch(torch.full((B_dec,), -1, dtype=torch.int32), dtype=ttnn.int32,
                                           layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        self.rope_idx_dev = ttnn.from_torch(torch.zeros((1, B_dec), dtype=torch.int32), dtype=ttnn.uint32,
                                            layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
        self.enc_pos_host = torch.full((B_dec,), -1, dtype=torch.int32)
        self.enc_pos_dev = ttnn.from_torch(self.enc_pos_host, dtype=ttnn.int32,
                                           layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
        self._enc_pos_dirty = False
        self._cleared_since_enc_upload = 0
        self._write_direct = ttnn._ttnn.operations.experimental.ct2_write_host_direct
        self._write_pcie = ttnn._ttnn.operations.experimental.ct2_write_host_pcie
        self._dec_tok_h = torch.zeros((1, B_dec), dtype=torch.int32)
        self._dec_pos_h = torch.full((B_dec,), -1, dtype=torch.int32)
        self._dec_rope_h = torch.zeros((1, B_dec), dtype=torch.int32)

        self._decode_tid = None

    def _decode_feedback(self, i_d):
        """Extract col-0 top-1 uint32 token IDs into self.toks_dev and advance cur_pos/rope_idx on-device."""
        u32_t = ttnn.typecast(i_d, ttnn.uint32)
        rm = ttnn.to_layout(u32_t, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(u32_t)
        col = ttnn.slice(rm, (0, 0, 0, 0), (1, 1, self.B_dec, 1))
        ttnn.deallocate(rm)
        r = ttnn.reshape(col, (1, self.B_dec))
        ttnn.copy(r, self.toks_dev)
        ttnn.deallocate(col)
        ttnn.plus_one(self.cur_pos_dev, skip_negative_entries=True)
        ttnn.plus_one(self.rope_idx_dev)

    def clear_slot(self, slot):
        # Throttle enc_pos H2D uploads (flushed on reload or every 40 cleared slots) so steady back-to-back
        # decode traces never stall on per-step H2D while the final tail still skips dead cross-KV reads.
        if self.enc_pos_host[slot] != -1:
            self.enc_pos_host[slot] = -1
            self._cleared_since_enc_upload += 1

    def _lin(self, x, w, pc=None, mem=ttnn.L1_MEMORY_CONFIG, activation=None):
        if pc is not None:
            return ttnn.linear(x, w, program_config=pc, compute_kernel_config=self.chip.cc_mm, memory_config=mem)
        return ttnn.linear(x, w, activation=activation, core_grid=self.chip.core_grid, compute_kernel_config=self.chip.cc_mm, memory_config=mem)

    def _prefill_forward_body(self, cross_out, cross_mask, cross_already_scattered=False, buf_idx=0):
        """Static-shape B_enc x PREFILL_P decoder prompt prefill + in-place KV scatter + fused argmax."""
        dc = self.dc
        B, P = self.B_enc, PREFILL_P
        D, H, KV, hd = dc.d, dc.heads, dc.kv_heads, dc.head_dim
        scale = hd ** -0.5
        cc_norm = self.chip.cc_norm
        cc_sdpa = self.chip.cc_sdpa
        mem = ttnn.L1_MEMORY_CONFIG
        dram = ttnn.DRAM_MEMORY_CONFIG
        n_layers = len(self.layers)
        pf_slots_dev = self.pf_slots_devs[buf_idx]

        x = ttnn.embedding(self.pf_toks_dev, self.emb, layout=ttnn.TILE_LAYOUT, memory_config=mem)
        x = ttnn.reshape(x, (1, 1, B * P, D))
        h = ttnn.rms_norm(x, weight=self.layers[0]["input_layernorm"], epsilon=dc.eps, compute_kernel_config=cc_norm, memory_config=mem)

        for j, L in enumerate(self.layers):
            qkv = self._lin(h, L["w_qkv"], self.pc_pf_qkv, mem)
            ttnn.deallocate(h)
            qr, kr, v = ttnn.experimental.ct2_pf_qkv_norm_rope_scatter(
                qkv, L["sqn"], L["skn"], self.pf_cos, self.pf_sin, self.trans_mat,
                batch_size=B, num_heads=H, num_kv_heads=KV, use_rope=True, eps=dc.eps,
                memory_config=mem, slots=pf_slots_dev,
                self_k_cache=self.self_k[j], self_v_cache=self.self_v[j],
            )
            ttnn.deallocate(qkv)

            attn = ttnn.transformer.scaled_dot_product_attention(
                qr, kr, v, is_causal=True, scale=scale,
                program_config=self.sdpa_prefill_self_cfg, compute_kernel_config=cc_sdpa, memory_config=mem)
            ttnn.deallocate(qr); ttnn.deallocate(kr); ttnn.deallocate(v)
            ao = ttnn.experimental.ct2_enc_concat_heads(attn, memory_config=mem)
            ttnn.deallocate(attn)
            ao2 = self._lin(ao, L["s_o"], self.pc_pf_sq, mem)
            ttnn.deallocate(ao)
            h = ttnn.experimental.ct2_add_rms_norm(x, ao2, L["post_attention_layernorm"], eps=dc.eps, memory_config=mem)
            ttnn.deallocate(ao2)

            # Cross-attention over encoder cross_out[j] + direct scatter into decode cross-KV caches
            cq = self._lin(h, L["c_q"], self.pc_pf_sq, mem)
            ttnn.deallocate(h)
            cq3 = ttnn.experimental.ct2_pf_qkv_norm_rope_scatter(
                cq, L["cqn"], L["cqn"], self.pf_cos, self.pf_sin, self.trans_mat,
                batch_size=B, num_heads=H, num_kv_heads=0, use_rope=False, eps=dc.eps,
                memory_config=mem,
            )[0]
            ttnn.deallocate(cq)
            kx, vx = cross_out[j]
            if not cross_already_scattered:
                ttnn.experimental.ct2_scatter_kv(kx, self.cross_k[j], pf_slots_dev)
                ttnn.experimental.ct2_scatter_kv(vx, self.cross_v[j], pf_slots_dev)
            cross_sdpa_cfg = self.sdpa_prefill_cross_cfg if (cross_mask.shape[-1] % 64 == 0) else self.sdpa_prefill_cross_cfg_32
            ca = ttnn.transformer.scaled_dot_product_attention(
                cq3, kx, vx, attn_mask=cross_mask, is_causal=False, scale=scale,
                program_config=cross_sdpa_cfg, compute_kernel_config=cc_sdpa, memory_config=mem)
            ttnn.deallocate(cq3); ttnn.deallocate(kx); ttnn.deallocate(vx)
            co = ttnn.experimental.ct2_enc_concat_heads(ca, memory_config=mem)
            ttnn.deallocate(ca)
            co2 = self._lin(co, L["c_o"], self.pc_pf_sq, mem)
            ttnn.deallocate(co)
            h = ttnn.experimental.ct2_add_rms_norm(x, co2, L["final_layernorm"], eps=dc.eps, memory_config=mem)
            ttnn.deallocate(co2)

            # MLP (fused 1D multicast wgu + fused ct2_swiglu + 2D multicast down + in-place ct2_add_rms_norm)
            gu_raw = self._lin(h, L["wgu"], self.pc_pf_wgu, mem)
            ttnn.deallocate(h)
            gu = ttnn.experimental.ct2_swiglu(gu_raw, gu_raw, fused_gu=True, memory_config=mem)
            ttnn.deallocate(gu_raw)
            mo = self._lin(gu, L["down"], self.pc_pf_dn, mem)
            ttnn.deallocate(gu)
            next_w = self.layers[j + 1]["input_layernorm"] if (j + 1 < n_layers) else self.norm
            h = ttnn.experimental.ct2_add_rms_norm(x, mo, next_w, eps=dc.eps, memory_config=mem)
            ttnn.deallocate(mo)

        ttnn.deallocate(x)
        logits = self._lin(h, self.lm, self.pc_pf_lm, dram)
        ttnn.deallocate(h)
        ttnn.experimental.ct2_argmax_feedback(
            logits, self._pf_topk_idx, self.cur_pos_dev, self.rope_idx_dev, self.pf_row_indices_dev,
            batch_size=B, update_pos=False, use_row_indices=True,
        )
        ttnn.deallocate(logits)
        return None, self._pf_topk_idx

    def _decode_forward_body(self):
        """Static-shape B_dec decode step returning (topk_vals, topk_idxs) on device."""
        dc = self.dc
        B, D, H, KV, hd = self.B_dec, dc.d, dc.heads, dc.kv_heads, dc.head_dim
        scale = hd ** -0.5
        cc_norm = self.chip.cc_norm
        cc_sdpa = self.chip.cc_sdpa
        mem = ttnn.L1_MEMORY_CONFIG
        n_layers = len(self.layers)

        x = ttnn.embedding(self.toks_dev, self.emb, layout=ttnn.TILE_LAYOUT, memory_config=mem)
        x = ttnn.reshape(x, (1, 1, B, D))

        cos = ttnn.embedding(self.rope_idx_dev, self.cos_table_rm, layout=ttnn.TILE_LAYOUT, memory_config=mem)
        sin = ttnn.embedding(self.rope_idx_dev, self.sin_table_rm, layout=ttnn.TILE_LAYOUT, memory_config=mem)
        cos4 = ttnn.reshape(cos, (1, 1, B, hd))
        sin4 = ttnn.reshape(sin, (1, 1, B, hd))

        h = ttnn.rms_norm(x, weight=self.layers[0]["input_layernorm"], epsilon=dc.eps, compute_kernel_config=cc_norm, memory_config=mem)

        for j, L in enumerate(self.layers):
            # Self-attention (1D multicast QKV/O + fused ct2_dec_qkv_norm_rope_shard + sdpa_decode + ct2_dec_concat_heads)
            qkv = self._lin(h, L["w_qkv"], self.pc_dec_qkv, mem)
            ttnn.deallocate(h)
            q_s = ttnn.experimental.ct2_dec_qkv_norm_rope_shard(
                qkv, L["sqn"], L["skn"], cos4, sin4, self.trans_mat,
                batch_size=B, num_heads=H, num_kv_heads=KV, use_rope=True, eps=dc.eps,
                memory_config=self.sdpa_sharded_memcfg,
                self_k_cache=self.self_k[j], self_v_cache=self.self_v[j], cur_pos=self.cur_pos_dev,
            )[0]
            ttnn.deallocate(qkv)
            attn = ttnn.experimental.ct2_sdpa_decode(
                q_s, self.self_k[j], self.self_v[j], self.cur_pos_dev,
                batch_size=B, num_heads=H, num_kv_heads=KV, scale=scale, k_chunk_size=128,
                memory_config=mem,
            )
            ttnn.deallocate(q_s)
            ao = ttnn.experimental.ct2_dec_concat_heads(attn, batch_size=B, num_heads=H, memory_config=mem)
            ttnn.deallocate(attn)
            ao2 = self._lin(ao, L["s_o"], self.pc_dec_sq, mem)
            ttnn.deallocate(ao)
            h = ttnn.experimental.ct2_add_rms_norm(x, ao2, L["post_attention_layernorm"], eps=dc.eps, memory_config=mem)
            ttnn.deallocate(ao2)

            # Cross-attention (1D multicast Q/O + fused ct2_dec_qkv_norm_rope_shard + Dual-RISC ct2_sdpa_decode + ct2_dec_concat_heads)
            cq = self._lin(h, L["c_q"], self.pc_dec_sq, mem)
            ttnn.deallocate(h)
            cq_s = ttnn.experimental.ct2_dec_qkv_norm_rope_shard(
                cq, L["cqn"], L["cqn"], cos4, sin4, self.trans_mat,
                batch_size=B, num_heads=H, num_kv_heads=0, use_rope=False, eps=dc.eps,
                memory_config=self.sdpa_sharded_memcfg,
            )[0]
            ttnn.deallocate(cq)
            ca = ttnn.experimental.ct2_sdpa_decode(
                cq_s, self.cross_k[j], self.cross_v[j], self.enc_pos_dev,
                batch_size=B, num_heads=H, num_kv_heads=H, scale=scale, k_chunk_size=128,
                memory_config=mem,
            )
            ttnn.deallocate(cq_s)
            co = ttnn.experimental.ct2_dec_concat_heads(ca, batch_size=B, num_heads=H, memory_config=mem)
            ttnn.deallocate(ca)
            co2 = self._lin(co, L["c_o"], self.pc_dec_sq, mem)
            ttnn.deallocate(co)
            h = ttnn.experimental.ct2_add_rms_norm(x, co2, L["final_layernorm"], eps=dc.eps, memory_config=mem)
            ttnn.deallocate(co2)

            # MLP (fused 1D multicast wgu + fused ct2_swiglu + 2D multicast down + in-place ct2_add_rms_norm)
            gu_raw = self._lin(h, L["wgu"], self.pc_dec_wgu, mem)
            ttnn.deallocate(h)
            gu = ttnn.experimental.ct2_swiglu(gu_raw, gu_raw, fused_gu=True, memory_config=mem)
            ttnn.deallocate(gu_raw)
            mo = self._lin(gu, L["down"], self.pc_dec_dn, mem)
            ttnn.deallocate(gu)
            next_w = self.layers[j + 1]["input_layernorm"] if (j + 1 < n_layers) else self.norm
            h = ttnn.experimental.ct2_add_rms_norm(x, mo, next_w, eps=dc.eps, memory_config=mem)
            ttnn.deallocate(mo)

        ttnn.deallocate(cos); ttnn.deallocate(sin)
        ttnn.deallocate(x)
        logits = self._lin(h, self.lm, self.pc_dec_lm, mem)
        ttnn.deallocate(h)
        ttnn.experimental.ct2_argmax_feedback(
            logits, self.toks_dev, self.cur_pos_dev, self.rope_idx_dev, self.enc_pos_dev,
            batch_size=B, update_pos=True, use_row_indices=False,
        )
        ttnn.deallocate(logits)
        return None, self.toks_dev

    def warmup_compile(self, cross_out, cross_mask, cross_already_scattered=False):
        """Step 1: pre-allocate all persistent output buffers & compile prefill + scatter + decode BEFORE trace capture."""
        self._prefill_forward_body(cross_out, cross_mask, cross_already_scattered=cross_already_scattered)
        ttnn.copy(self._pf_topk_idx, self._pf_topk_ring[0])

        pos_w = torch.full((self.B_dec,), 6, dtype=torch.int32)
        epos_w = torch.full((self.B_dec,), 100, dtype=torch.int32)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(pos_w, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), self.cur_pos_dev)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(epos_w, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), self.enc_pos_dev)
        self._decode_forward_body()
        ttnn.copy(self.toks_dev, self._dec_toks_ring[0])
        ttnn.synchronize_device(self.dev)

    def capture_decode_trace(self):
        """Capture 4 static ring-buffered decode traces (zero ReadBuffer prefetch stalls on cq_id=0)."""
        tids = []
        for k in range(4):
            dec_tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
            try:
                self._decode_forward_body()
                ttnn.copy(self.toks_dev, self._dec_toks_ring[k])
            finally:
                ttnn.end_trace_capture(self.dev, dec_tid, cq_id=0)
            tids.append(dec_tid)
        ttnn.synchronize_device(self.dev)
        self._decode_tids = tids
        self._decode_tid = tids[0]

    def capture_traces(self, cross_out, cross_mask):
        """Step 2: capture static prefill and decode traces AFTER all persistent buffers exist."""
        pf_tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
        try:
            self._prefill_forward_body(cross_out, cross_mask)
        finally:
            ttnn.end_trace_capture(self.dev, pf_tid, cq_id=0)
        ttnn.synchronize_device(self.dev)
        self._pf_tid = pf_tid
        self.capture_decode_trace()

    def upload_prefill_inputs(self, prompt_ids_list, phys_slots, T_valids, buf_idx=0, cq_id=0, use_pcie=False):
        """Non-blocking H2D upload of scatter slots (40B) + cached prompt tokens/row indices and enc_pos."""
        B, P = self.B_enc, PREFILL_P
        pkey = tuple(tuple(p) for p in prompt_ids_list)
        if pkey != self._last_pf_prompts_key:
            tok_mat = self._pf_tok_mat
            tok_mat.zero_()
            row_idx_h = self._pf_row_idx_h
            for i in range(B):
                if i < len(prompt_ids_list):
                    p = prompt_ids_list[i]
                    assert len(p) <= P, f"prompt length {len(p)} exceeds PREFILL_P={P}"
                    for k, v in enumerate(p):
                        tok_mat[i, k] = v
                    row_idx_h[0, 0, 0, i] = i * P + len(p) - 1
                else:
                    row_idx_h[0, 0, 0, i] = i * P
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(self._pf_tok_flat, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
                self.pf_toks_dev,
                cq_id=cq_id,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(row_idx_h, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
                self.pf_row_indices_dev,
                cq_id=cq_id,
            )
            self._last_pf_prompts_key = pkey
        slots_h = self._pf_slots_h
        slots_h.fill_(-1)
        for i, s in enumerate(phys_slots):
            slots_h[0, 0, 0, i] = int(s)
        if use_pcie:
            self._write_pcie(slots_h.data_ptr(), slots_h.numel() * 4, self.pf_slots_devs[buf_idx])
        else:
            self._write_direct(slots_h.data_ptr(), slots_h.numel() * 4, self.pf_slots_devs[buf_idx], cq_id)
        for slot, tv in zip(phys_slots, T_valids):
            self.enc_pos_host[slot] = max(0, int(tv) - 1)
        self._enc_pos_dirty = True

    def save_prefill_to_ring(self, ring_idx):
        """Non-blocking 20B on-device DRAM copy of _pf_topk_idx so the next prefill round executes immediately."""
        dst = self._pf_topk_ring[ring_idx]
        ttnn.copy(self._pf_topk_idx, dst)
        return dst

    def extract_prefill_tokens(self, dev_t, plens):
        """Read back sampled first token IDs for len(plens) real chunks from a [1, B_enc] uint32 device buffer."""
        toks = ttnn.to_torch(dev_t).reshape(self.B_enc)
        return [int(toks[i]) for i in range(len(plens))]

    def read_prefill_tokens(self, plens):
        """Read back sampled first token IDs for len(plens) real chunks from persistent _pf_topk_idx."""
        return self.extract_prefill_tokens(self._pf_topk_idx, plens)

    def decode_submit(self, tokens_1d=None, cur_pos_1d=None, reload_inputs=True):
        """Non-blocking submission of one traced B_dec decode step."""
        if reload_inputs:
            self._dec_tok_h[0].copy_(tokens_1d)
            self._dec_pos_h.copy_(cur_pos_1d)
            torch.clamp(self._dec_pos_h, min=0, out=self._dec_rope_h[0])
            nb = self.B_dec * 4
            self._write_direct(self._dec_tok_h.data_ptr(), nb, self.toks_dev, 0)
            self._write_direct(self._dec_pos_h.data_ptr(), nb, self.cur_pos_dev, 0)
            self._write_direct(self._dec_rope_h.data_ptr(), nb, self.rope_idx_dev, 0)
        if self._enc_pos_dirty or (reload_inputs and self._cleared_since_enc_upload > 0) or self._cleared_since_enc_upload >= 10:
            self._write_direct(self.enc_pos_host.data_ptr(), self.enc_pos_host.numel() * 4, self.enc_pos_dev, 0)
            self._enc_pos_dirty = False
            self._cleared_since_enc_upload = 0
        slot = self._dec_ring_idx & 3
        self._dec_ring_idx += 1
        self._last_dec_ring_slot = slot
        ttnn.execute_trace(self.dev, self._decode_tids[slot], cq_id=0, blocking=False)

    def decode_read_async(self):
        """Enqueue zero-stall completion event; host reads ring slot directly over PCIe after event_synchronize."""
        ring_t = self._dec_toks_ring[self._last_dec_ring_slot]
        ev = ttnn.record_event(self.dev, 0)
        return ring_t, ev

    def decode_read(self):
        """Read back [B_dec] int32 greedy token IDs from the submitted decode step."""
        return ttnn.to_torch(self.toks_dev).reshape(self.B_dec).to(torch.int32)

    def release_traces(self):
        for tid in getattr(self, "_decode_tids", ()):
            try:
                ttnn.release_trace(self.dev, tid)
            except Exception:
                pass
        self._decode_tids = []
        self._decode_tid = None
        if self._pf_tid is not None:
            try:
                ttnn.release_trace(self.dev, self._pf_tid)
            except Exception:
                pass
            self._pf_tid = None
        for t in self._dec_toks_ring:
            ttnn.deallocate(t)
        self._dec_toks_ring.clear()
        for t in self._pf_topk_ring:
            ttnn.deallocate(t)
        self._pf_topk_ring.clear()
        for attr in ("_pf_topk_idx", "pf_toks_dev", "pf_slots_dev", "pf_row_indices_dev",
                     "toks_dev", "cur_pos_dev", "rope_idx_dev", "enc_pos_dev"):
            t = getattr(self, attr, None)
            if t is not None:
                ttnn.deallocate(t)
                setattr(self, attr, None)
        for lst in (self.self_k, self.self_v, self.cross_k, self.cross_v):
            for t in lst:
                ttnn.deallocate(t)
            lst.clear()
