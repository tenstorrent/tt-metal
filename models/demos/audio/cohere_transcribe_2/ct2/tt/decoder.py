# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Continuous-batched Transformer decoder of cohere_asr_v2 on 1x2 SPMD Blackhole mesh.

Key techniques:
- 1x2 SPMD: weights replicated on both chips; B_dec active decode slots per chip (2*B_dec total across the mesh).
- Zero-copy continuous batching via paged Cross-Attention KV pool (N_pool chunks/chip) and paged Self-Attention KV cache.
- Native GQA (8 Q heads, 4 KV heads) without duplicating KV weights or KV cache.
- Exact interleaved Llama RoPE weight permutation + on-device RoPE gather + rotary_embedding_llama(is_decode_mode=True).
- MinimalMatmul + fused SwiGLU (minimal_matmul_split fuse_swiglu=True) in bfloat8_b / LoFi.
- On-device argmax (returns only uint32 token IDs, ~768 bytes per step across both chips).
- Full decode-step trace capture & replay.
"""
import torch
import ttnn

from ct2.tt.ops import (
    BF16,
    BFP8,
    interleave_half_perm,
    llama_rope_tables,
    get_trans_mat,
    prepare_swiglu_weight,
    make_core_range_set,
)


class BatchedDecoder:
    def __init__(self, ctx, cons, cfg, B_dec=110, N_pool=160, Tp=448, blk_sz=64, max_len=None, enc_rot=None):
        self.ctx = ctx
        self.cfg = cfg
        dc = cfg.dec
        D, H, KV, hd, ff, V = dc.d, dc.heads, dc.kv_heads, dc.head_dim, dc.ff, dc.vocab
        self.B_dec = B_dec
        self.N_pool = N_pool  # last slot (N_pool - 1) is reserved as dummy/scratch slot
        self.dummy_slot = N_pool - 1
        self.Tp = Tp
        self.blk_sz = blk_sz
        self.cross_nblks = Tp // blk_sz  # 448 // 64 = 7
        self.max_len = max_len or cfg.max_length
        self.Lmax = -(-self.max_len // blk_sz) * blk_sz  # 512
        self.self_nblks = self.Lmax // blk_sz  # 8

        # Weights
        bridge_w = cons("multi_modal_projector.linear.weight", (D, cfg.enc.d)).t()
        if enc_rot is not None:
            bridge_w = bridge_w[enc_rot].contiguous()
        self.bridge = ctx.put_rep(bridge_w, BFP8)
        E = cons("decoder.embed_tokens.weight", (V, D))
        self.emb = ctx.put_rep(E, BF16, ttnn.ROW_MAJOR_LAYOUT)
        self.lm = ctx.put_rep(E.t(), BFP8)
        self.norm = ctx.put_rep(cons("decoder.norm.weight", (D,)).reshape(1, 1, 1, D), BF16)

        dp_hd, dp_q_full = interleave_half_perm(H, hd)
        _, dp_kv_full = interleave_half_perm(KV, hd)

        self.layers = []
        for j in range(dc.layers):
            p = f"decoder.layers.{j}."
            g = lambda n, s: cons(p + n, s)
            L = {}
            for nm in ("input_layernorm", "post_attention_layernorm", "final_layernorm"):
                L[nm] = ctx.put_rep(g(nm + ".weight", (D,)).reshape(1, 1, 1, D), BF16)

            wq = g("self_attn.q_proj.weight", (H * hd, D))[dp_q_full]
            wk = g("self_attn.k_proj.weight", (KV * hd, D))[dp_kv_full]
            wv = g("self_attn.v_proj.weight", (KV * hd, D))
            L["s_qkv"] = ctx.put_rep(torch.cat([wq, wk, wv], 0).t(), BFP8)
            L["sqn"] = ctx.put_rep(g("self_attn.q_norm.weight", (hd,))[dp_hd].reshape(1, 1, 1, hd).expand(1, 1, 32, hd).contiguous(), BF16)
            L["skn"] = ctx.put_rep(g("self_attn.k_norm.weight", (hd,))[dp_hd].reshape(1, 1, 1, hd).expand(1, 1, 32, hd).contiguous(), BF16)
            L["s_o"] = ctx.put_rep(g("self_attn.o_proj.weight", (D, H * hd)).t(), BFP8)

            L["c_q"] = ctx.put_rep(g("encoder_attn.q_proj.weight", (H * hd, D)).t(), BFP8)
            ck = g("encoder_attn.k_proj.weight", (H * hd, D))
            cv = g("encoder_attn.v_proj.weight", (H * hd, D))
            L["c_kv"] = ctx.put_rep(torch.cat([ck, cv], 0).t(), BFP8)  # [D, 2*H*hd]
            L["c_o"] = ctx.put_rep(g("encoder_attn.o_proj.weight", (D, H * hd)).t(), BFP8)
            L["cqn"] = ctx.put_rep(g("encoder_attn.q_norm.weight", (hd,)).reshape(1, 1, 1, hd).expand(1, 1, 32, hd).contiguous(), BF16)
            L["ckn"] = ctx.put_rep(g("encoder_attn.k_norm.weight", (hd,)).reshape(1, 1, 1, hd).expand(1, 1, 32, hd).contiguous(), BF16)

            wg = g("mlp.gate_proj.weight", (ff, D)).t()
            wu = g("mlp.up_proj.weight", (ff, D)).t()
            wgu_inter, _ = prepare_swiglu_weight(wg, wu)
            L["gu"] = ctx.put_rep(wgu_inter, ttnn.bfloat4_b)
            L["down"] = ctx.put_rep(g("mlp.down_proj.weight", (D, ff)).t(), ttnn.bfloat4_b)
            self.layers.append(L)

        # Decode sharding specs (U = B_dec // n_cores users per core across all 110 cores!)
        max_cores = ctx.grid.x * ctx.grid.y
        n_cores = min(B_dec, max_cores)
        assert B_dec % n_cores == 0, f"B_dec ({B_dec}) must be divisible by n_cores ({n_cores})"
        U = B_dec // n_cores
        self.core_grid = make_core_range_set(n_cores, ctx.grid)
        self.q_mem = ttnn.create_sharded_memory_config(
            shape=(U * 32, hd), core_grid=self.core_grid,
            strategy=ttnn.ShardStrategy.HEIGHT, orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self.tm_d = ctx.put_rep(get_trans_mat(), BF16, ttnn.TILE_LAYOUT)

        # RoPE cos/sin lookup tables on device [Lmax, hd] ROW_MAJOR
        cos, sin = llama_rope_tables(self.Lmax, hd, dc.rope_theta)
        self.cos_tab = ctx.put_rep(cos, BF16, ttnn.ROW_MAJOR_LAYOUT)
        self.sin_tab = ctx.put_rep(sin, BF16, ttnn.ROW_MAJOR_LAYOUT)

        # SDPA decode config (for self-attention; cross-attention uses fused_dec_cross_sdpa!)
        self.sdpa_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=ctx.grid,
            q_chunk_size=0, k_chunk_size=64, exp_approx_mode=True,
        )

        # Allocate Cross-KV pool & Self-KV pool directly on BOTH chips (fast on-device zeros!)
        nd = ctx.num_devices
        self.cross_k_pool = []
        self.cross_v_pool = []
        self.self_k_pool = []
        self.self_v_pool = []
        ck_shape = (N_pool * self.cross_nblks, H, blk_sz, hd)
        sk_shape = (B_dec * self.self_nblks, KV, blk_sz, hd)
        for _ in range(dc.layers):
            self.cross_k_pool.append(ttnn.zeros(ck_shape, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=ctx.mesh))
            self.cross_v_pool.append(ttnn.zeros(ck_shape, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=ctx.mesh))
            self.self_k_pool.append(ttnn.zeros(sk_shape, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=ctx.mesh))
            self.self_v_pool.append(ttnn.zeros(sk_shape, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=ctx.mesh))

        # Static identity slot table for fused self-attention SDPA (zero per-step H2D!)
        self.self_slot_id = ctx.put_rep(torch.arange(B_dec, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

        # Persistent device input & output buffers for multi-tier decode traces (110, 220, B_dec)
        # All tiers share the EXACT same self_k/v_pool and cross_k/v_pool (zero KV copy!).
        self.dec_tiers = tuple(sorted(set([b for b in (110, 220) if b < B_dec and b % n_cores == 0] + [B_dec])))
        self._tiers = {}
        for B_t in self.dec_tiers:
            U_t = B_t // n_cores
            q_mem_t = ttnn.create_sharded_memory_config(
                shape=(U_t * 32, hd), core_grid=self.core_grid,
                strategy=ttnn.ShardStrategy.HEIGHT, orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )
            is_full = (B_t == B_dec)
            self._tiers[B_t] = {
                "B": B_t,
                "is_full": is_full,
                "q_mem": q_mem_t,
                "in_tok": ctx.put_shard(torch.zeros((nd, B_t), dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
                "in_pos_i32": ctx.put_shard(torch.full((nd * B_t,), -1, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
                "in_self_slot": (self.self_slot_id if is_full else ctx.put_shard(torch.zeros((nd * B_t,), dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)),
                "in_cross_slot": ctx.put_shard(torch.full((nd * B_t,), self.dummy_slot, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
                "in_cross_valid": ctx.put_shard(torch.full((nd * B_t,), -1, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
                "out_tok": ctx.put_shard(torch.zeros((nd, 1, B_t), dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
                "trace_id": None,
            }

        full_t = self._tiers[B_dec]
        self.in_tok = full_t["in_tok"]
        self.in_pos_i32 = full_t["in_pos_i32"]
        self.in_cross_slot = full_t["in_cross_slot"]
        self.in_cross_valid = full_t["in_cross_valid"]
        self.out_tok = full_t["out_tok"]
        self._trace_id = None

    def fill_cross_kv_from_dev_bidx(self, enc_out, bidx_d, mm_cfgs=None):
        """Compute bridge + cross-K/V and write directly into cross-KV pool (traceable!)."""
        ctx = self.ctx
        dc = self.cfg.dec
        H = dc.heads
        cfg_n4 = mm_cfgs["n4"] if mm_cfgs is not None else ctx.mm_cfg_enc_n4
        cfg_ckv = mm_cfgs["ckv"] if (mm_cfgs is not None and "ckv" in mm_cfgs) else ctx.mm_cfg_enc

        br = ctx.mm(enc_out, self.bridge, dtype=BFP8, cfg=cfg_n4)

        for j, L in enumerate(self.layers):
            ckv = ctx.mm(br, L["c_kv"], dtype=BFP8, cfg=cfg_ckv)
            ttnn.fused_cross_kv_norm_fill(
                ckv, L["ckn"], bidx_d, self.cross_k_pool[j], self.cross_v_pool[j],
                num_heads=H, eps=dc.eps, blocks_per_chunk=self.cross_nblks)
            ttnn.deallocate(ckv)

        ttnn.deallocate(br)

    def fill_cross_kv(self, enc_out, pool_slots):
        bidx_d = self.ctx.put_shard(torch.tensor(pool_slots, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        self.fill_cross_kv_from_dev_bidx(enc_out, bidx_d)
        ttnn.deallocate(bidx_d)

    def _decode_graph(self, B_tier=None):
        """Pure on-device decode step operating on persistent input buffers. Fully traceable."""
        ctx = self.ctx
        dc = self.cfg.dec
        D, H, KV, hd = dc.d, dc.heads, dc.kv_heads, dc.head_dim
        T = self._tiers[B_tier if B_tier is not None else self.B_dec]
        B = T["B"]
        q_mem = T["q_mem"]
        in_tok = T["in_tok"]
        in_pos_i32 = T["in_pos_i32"]
        in_self_slot = T["in_self_slot"]
        in_cross_slot = T["in_cross_slot"]
        in_cross_valid = T["in_cross_valid"]
        out_tok = T["out_tok"]
        slot_arg = None if T["is_full"] else in_self_slot
        L1 = ttnn.L1_MEMORY_CONFIG

        # Token embedding -> [1, 1, B, D] TILE bf16 in L1
        x_emb = ttnn.embedding(in_tok, self.emb, layout=ttnn.TILE_LAYOUT, memory_config=L1)
        x = ttnn.reshape(x_emb, (1, 1, B, D))

        for j, L in enumerate(self.layers):
            # --- Self-Attention (100% fused: s_qkv -> QKV+Norm+RoPE+KV-Pool-Write -> GQA Self-SDPA+Concat -> s_o+res!) ---
            h = ctx.rmsnorm(x, L["input_layernorm"], dc.eps, memory_config=L1)
            qkv_lin = ctx.mm(h, L["s_qkv"], dtype=BF16, cfg=ctx.mm_cfg_dec, memory_config=L1)
            ttnn.deallocate(h)

            q_r = ttnn.fused_dec_self_qkv_norm_rope(
                qkv_lin, qkv_lin, qkv_lin, L["sqn"], L["skn"], in_pos_i32,
                self.cos_tab, self.sin_tab, self.tm_d, q_mem,
                num_heads=H, num_kv_heads=KV, eps=dc.eps,
                k_pool=self.self_k_pool[j], v_pool=self.self_v_pool[j],
                blocks_per_user=self.self_nblks, slot_idx=slot_arg)[0]
            ttnn.deallocate(qkv_lin)

            o_t = ttnn.fused_dec_cross_sdpa(
                q_r, self.self_k_pool[j], self.self_v_pool[j], in_self_slot, in_pos_i32,
                blocks_per_chunk=self.self_nblks, scale=hd ** -0.5, memory_config=L1,
            )
            ttnn.deallocate(q_r)
            x2 = ctx.mm(o_t, L["s_o"], dtype=BF16, cfg=ctx.mm_cfg_dec, memory_config=L1, residual=x)
            ttnn.deallocate(o_t); ttnn.deallocate(x)
            x = x2

            # --- Cross-Attention (100% fused: c_q -> Q+Norm -> Cross-SDPA+Concat -> c_o+res!) ---
            h = ctx.rmsnorm(x, L["post_attention_layernorm"], dc.eps, memory_config=L1)
            cq_lin = ctx.mm(h, L["c_q"], dtype=BF16, cfg=ctx.mm_cfg_dec, memory_config=L1)
            ttnn.deallocate(h)
            cq_s = ttnn.fused_dec_cross_q_norm(cq_lin, L["cqn"], q_mem, num_heads=H, eps=dc.eps)
            ttnn.deallocate(cq_lin)

            co_t = ttnn.fused_dec_cross_sdpa(
                cq_s, self.cross_k_pool[j], self.cross_v_pool[j], in_cross_slot, in_cross_valid,
                blocks_per_chunk=self.cross_nblks, scale=hd ** -0.5, memory_config=L1,
            )
            ttnn.deallocate(cq_s)
            x2 = ctx.mm(co_t, L["c_o"], dtype=BF16, cfg=ctx.mm_cfg_dec, memory_config=L1, residual=x)
            ttnn.deallocate(co_t); ttnn.deallocate(x)
            x = x2

            # --- MLP (fused SwiGLU + fused residual add, L1 activations!) ---
            h = ctx.rmsnorm(x, L["final_layernorm"], dc.eps, memory_config=L1)
            m_mid = ctx.mm_swiglu(h, L["gu"], dtype=BFP8, cfg=ctx.mm_cfg_dec_swiglu, memory_config=L1)
            ttnn.deallocate(h)
            x2 = ctx.mm(m_mid, L["down"], dtype=BF16, cfg=ctx.mm_cfg_dec, memory_config=L1, residual=x)
            ttnn.deallocate(m_mid); ttnn.deallocate(x)
            x = x2

        # Final norm + LM head + fused tiled argmax directly into persistent output buffer
        xn = ctx.rmsnorm(x, self.norm, dc.eps, memory_config=L1)
        ttnn.deallocate(x)
        logits = ctx.mm(xn, self.lm, dtype=BF16, cfg=ctx.mm_cfg_dec_lm)
        ttnn.deallocate(xn)
        ttnn.fused_dec_tiled_argmax(logits, out_tok)
        ttnn.deallocate(logits)

    def warmup_eager(self):
        """Compile and cache all decode programs for all tiers before any trace is active."""
        for B_t in self.dec_tiers:
            self._decode_graph(B_t)
        ttnn.synchronize_device(self.ctx.mesh)

    def capture_trace_only(self):
        """Capture decode traces for all tiers (assumes warmup_eager already ran)."""
        for B_t in self.dec_tiers:
            T = self._tiers[B_t]
            if T["trace_id"] is not None:
                continue
            tid = ttnn.begin_trace_capture(self.ctx.mesh, cq_id=0)
            self._decode_graph(B_t)
            ttnn.end_trace_capture(self.ctx.mesh, tid, cq_id=0)
            ttnn.synchronize_device(self.ctx.mesh)
            T["trace_id"] = tid
        self._trace_id = self._tiers[self.B_dec]["trace_id"]

    def capture_trace(self):
        """Compile programs with one eager step, then capture all decode traces."""
        if self._trace_id is not None:
            return
        self.warmup_eager()
        self.capture_trace_only()

    def release_trace(self):
        for T in self._tiers.values():
            if T["trace_id"] is not None:
                ttnn.release_trace(self.ctx.mesh, T["trace_id"])
                T["trace_id"] = None
        self._trace_id = None

    def step_batch_tier(self, B_tier, tok_h, pos_h, self_slot_h=None, cross_slot_h=None, cross_valid_h=None, use_trace=True):
        """Run one decode step on tier B_tier (110, 220, or B_dec) sharing KV pools."""
        ctx = self.ctx
        T = self._tiers[B_tier]
        ttnn.copy_host_to_device_tensor(ctx.make_host_shard(tok_h, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT), T["in_tok"], cq_id=0)
        ttnn.copy_host_to_device_tensor(ctx.make_host_shard(pos_h.reshape(-1), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT), T["in_pos_i32"], cq_id=0)
        if not T["is_full"] and self_slot_h is not None:
            ttnn.copy_host_to_device_tensor(ctx.make_host_shard(self_slot_h, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT), T["in_self_slot"], cq_id=0)
        if cross_slot_h is not None:
            ttnn.copy_host_to_device_tensor(ctx.make_host_shard(cross_slot_h, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT), T["in_cross_slot"], cq_id=0)
        if cross_valid_h is not None:
            ttnn.copy_host_to_device_tensor(ctx.make_host_shard(cross_valid_h, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT), T["in_cross_valid"], cq_id=0)

        if use_trace:
            if T["trace_id"] is None:
                self.capture_trace()
            ttnn.execute_trace(ctx.mesh, T["trace_id"], cq_id=0, blocking=False)
        else:
            self._decode_graph(B_tier)
        ttnn.synchronize_device(ctx.mesh, cq_id=0)
        return [s.reshape(-1).numpy() for s in ctx.get_shards(T["out_tok"])]

    def step_batch(self, tok_h, pos_h, cross_slot_h=None, cross_valid_h=None, use_trace=True):
        """Run one decode step for all nd * B_dec slots on CQ0."""
        return self.step_batch_tier(self.B_dec, tok_h, pos_h, None, cross_slot_h, cross_valid_h, use_trace=use_trace)
