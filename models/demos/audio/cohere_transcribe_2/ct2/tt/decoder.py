# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Batched, traced Transformer decoder for cohere_asr_v2 on one Blackhole chip (ttnn).

Architecture:
- Fixed batch size B_dec (Model uses 550) for continuous batching across independent audio chunks.
- Paged cross-attention KV pool (one 480-frame block per chunk, K and V in bfloat4_b) so newly encoded
  chunks are filled once by CrossKVFillOp and bound to any decoder slot via page-table
  pointer swap (zero KV copy on slot refill).
- Unpaged self-attention KV cache [B_dec, KV, Lmax, hd] (K bfloat8_b, V bfloat4_b), written in place by
  DecSelfPrepOp and read via Flash-Decode (scaled_dot_product_attention_decode).
- Cross-attention uses paged_scaled_dot_product_attention_decode with is_causal=True and
  cur_pos_tensor = T_valid - 1, giving exact per-slot variable-length masking with zero mask tensor.
- Llama-interleaved weight permutation on self-attention q/k eliminates 2x RoPE weight duplication;
  DecSelfPrepOp applies RoPE with an on-device cos/sin table lookup by position.
- Fused on-device LM head + argmax (LMArgmaxOp): only the B_dec token IDs are read back per step.
- Entire decode step is captured in a TT-NN trace for minimal host dispatch overhead.
"""
import time
import torch
import ttnn

from ct2.tt.ops import (
    BF16,
    BFP8,
    DRAM,
    L1,
    to_interleaved_rows,
    to_interleaved_vec,
    make_llama_rope_tables,
    make_llama_trans_mat,
)
from ct2.tt.encoder import DEFAULT_TP, _pack_glu_wb
from ct2.tt.kernels_op import (
    ArgmaxOp, CrossKVFillOp, DecAddRMSNormOp, DecConcatHeadsOp, DecCrossPrepOp, DecEmbedNormOp, DecSelfPrepOp, FusedGLUOp, LMArgmaxOp
)


def _make_1d_mcast_cfg(Mt, Kt, Nt, grid, fused_silu=False, fp32_acc=True):
    """1D in0-multicast matmul config for small-M (Mt=4 at B=110) decoder projections."""
    gx, gy = grid.x, grid.y
    n_cores = min(gx * gy, Nt)
    per_core_N = -(-Nt // n_cores)
    bw = 1
    for cand in (16, 8, 4, 2, 1):
        if Kt % cand == 0:
            bw = cand
            break
    max_sub = 4 if fp32_acc else 8
    best_h, best_w = 1, 1
    for sh in range(min(Mt, max_sub), 0, -1):
        if Mt % sh != 0:
            continue
        for sw in range(min(per_core_N, max_sub // sh), 0, -1):
            if per_core_N % sw == 0 and sh * sw > best_h * best_w:
                best_h, best_w = sh, sw
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(gx, gy),
        in0_block_w=bw,
        out_subblock_h=best_h,
        out_subblock_w=best_w,
        per_core_M=Mt,
        per_core_N=per_core_N,
        fuse_batch=True,
        fused_activation=(ttnn.UnaryOpType.SILU, True) if fused_silu else None,
        mcast_in0=True,
    )


class Decoder:
    CROSS_BLOCK = 480  # 15 tile-rows >= Tp=448 -> 1 block/chunk, 60 tiles/head (60%8==4 -> balanced 8-bank GDDR6!)

    def __init__(self, chip, cons, cfg, batch_size=110, max_pool_chunks=256, max_len=None):
        self.chip = chip
        self.cfg = cfg
        self.B = batch_size
        self.max_pool_chunks = max_pool_chunks
        dc = cfg.dec
        D, H, KV, hd, ff, V = dc.d, dc.heads, dc.kv_heads, dc.head_dim, dc.ff, dc.vocab
        self.max_len = max_len or cfg.max_length
        self.Lmax = -(-self.max_len // 32) * 32
        self.Tp = DEFAULT_TP
        assert self.CROSS_BLOCK >= self.Tp and self.CROSS_BLOCK % 32 == 0
        self.n_cross_blocks = 1  # single contiguous 480-frame (15-tile) block per chunk
        self.scale = hd ** -0.5

        put, putw = chip.put, chip.put_w
        enc_d = cfg.enc.d
        self.bridge = putw(cons("multi_modal_projector.linear.weight", (D, enc_d)).t())
        E = cons("decoder.embed_tokens.weight", (V, D))
        self.emb = chip.put(E, BF16, ttnn.ROW_MAJOR_LAYOUT)
        # Contiguous [Nt=512, Kt=32] tile-grid layout for fused 110-core LMArgmaxOp (8-channel DRAM interleaving!)
        w_lm_nk = E.t().contiguous().view(D // 32, 32, V // 32, 32).permute(2, 1, 0, 3).reshape(V, D).contiguous()
        self.lm_bfp8 = True
        self.lm = chip.put(w_lm_nk, BFP8 if self.lm_bfp8 else BF16)
        self.norm_rm = put(cons("decoder.norm.weight", (D,)).reshape(1, D), BF16, ttnn.ROW_MAJOR_LAYOUT)

        self.layers = []
        for j in range(dc.layers):
            p = f"decoder.layers.{j}."
            g = lambda n, s: cons(p + n, s)
            L = {}
            for n in ("input_layernorm", "post_attention_layernorm", "final_layernorm"):
                w_n = g(n + ".weight", (D,))
                L[n + "_rm"] = put(w_n.reshape(1, D), BF16, ttnn.ROW_MAJOR_LAYOUT)

            # Self-attention: no GQA duplication (KV=4), no RoPE weight duplication (interleaved perm!)
            wq = to_interleaved_rows(g("self_attn.q_proj.weight", (H * hd, D)), H, hd)
            wk = to_interleaved_rows(g("self_attn.k_proj.weight", (KV * hd, D)), KV, hd)
            wv = g("self_attn.v_proj.weight", (KV * hd, D))
            L["w_self"] = putw(torch.cat([wq, wk, wv], 0).t())
            sqn_vec = to_interleaved_vec(g("self_attn.q_norm.weight", (hd,)))
            skn_vec = to_interleaved_vec(g("self_attn.k_norm.weight", (hd,)))
            L["sqkn_rm"] = put(torch.cat([sqn_vec, skn_vec], 0).reshape(1, 2 * hd), BF16, ttnn.ROW_MAJOR_LAYOUT)
            L["s_o"] = putw(g("self_attn.o_proj.weight", (D, H * hd)).t())

            # Cross-attention: fused c_kv weight [D, 2*D] (BFP8) + compact 256B RM ckn_rm for 110-core CrossKVFillOp!
            L["c_q"] = putw(g("encoder_attn.q_proj.weight", (H * hd, D)).t())
            w_ck = g("encoder_attn.k_proj.weight", (H * hd, D))
            w_cv = g("encoder_attn.v_proj.weight", (H * hd, D))
            L["c_kv"] = putw(torch.cat([w_ck, w_cv], 0).t())
            L["c_o"] = putw(g("encoder_attn.o_proj.weight", (D, H * hd)).t())
            L["cqn_rm"] = put(g("encoder_attn.q_norm.weight", (hd,)).reshape(1, hd), BF16, ttnn.ROW_MAJOR_LAYOUT)
            L["ckn_rm"] = put(g("encoder_attn.k_norm.weight", (hd,)).reshape(1, hd), BF16, ttnn.ROW_MAJOR_LAYOUT)

            # Fused SwiGLU MLP gate+up: use 2D-mcast FUSE_GLU when Mt_dec % gy_dec == 0 (B=110,220,440,550)
            wg = g("mlp.gate_proj.weight", (ff, D))
            wu = g("mlp.up_proj.weight", (ff, D))
            Mt_dec0 = -(-self.B // 32)
            gy_dec0 = Mt_dec0 if Mt_dec0 <= chip.grid.y else -(-Mt_dec0 // 2)
            fft0 = ff // 32
            self._glu_cols = 11 if chip.grid.x >= 11 else chip.grid.x
            self._glu_half_pcn = -(-fft0 // self._glu_cols)
            self._use_fuse_glu = (chip.grid.x >= 11 and Mt_dec0 % gy_dec0 == 0 and self._glu_half_pcn <= 9)
            if self._use_fuse_glu:
                b0 = torch.zeros((ff,), dtype=torch.bfloat16)
                w_gu, b_gu = _pack_glu_wb(wg.t(), b0, wu.t(), b0, num_cols=self._glu_cols, half_pcn=self._glu_half_pcn)
                L["w_gate_up"] = putw(w_gu)
                L["b_gate_up"] = put(b_gu.reshape(1, -1), BF16)
            else:
                L["w_gate_up"] = putw(torch.cat([wg, wu], 0).t())
                L["b_gate_up"] = None
            L["w_down"] = putw(g("mlp.down_proj.weight", (D, ff)).t())
            self.layers.append(L)

        # Compact [Lmax, 2*hd] RM BF16 RoPE table (1 page = 512B per position read directly by DecSelfPrepOp!)
        cos, sin = make_llama_rope_tables(self.Lmax, hd, dc.rope_theta)
        self.cossin_rm = chip.put(torch.cat([cos, sin], dim=-1).contiguous(), BF16, ttnn.ROW_MAJOR_LAYOUT)

        n_cores_b = min(self.B, chip.grid.x * chip.grid.y)
        assert self.B % n_cores_b == 0
        bpc = self.B // n_cores_b
        cores_b = ttnn.num_cores_to_corerangeset(n_cores_b, chip.grid, row_wise=True)
        self.sh_q_cfg = ttnn.create_sharded_memory_config(
            shape=(32 * bpc, hd), core_grid=cores_b,
            strategy=ttnn.ShardStrategy.HEIGHT, orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        self.sh_tm_cfg = ttnn.create_sharded_memory_config(
            shape=(32, 32), core_grid=cores_b,
            strategy=ttnn.ShardStrategy.HEIGHT, orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        tm_b = make_llama_trans_mat().repeat(1, 1, n_cores_b, 1)
        self.tm_sh = ttnn.from_torch(
            tm_b, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=chip.mesh, memory_config=self.sh_tm_cfg
        )

        # Hybrid 1D/2D multicast matmul program configs for M = B_dec
        Mt_dec = -(-self.B // 32)
        dt, fft = D // 32, ff // 32
        qkv_nt = (H + 2 * KV) * hd // 32
        if dt == 32 and chip.grid.x >= 11:
            gy_dec = Mt_dec if Mt_dec <= chip.grid.y else -(-Mt_dec // 2)
            pcm_dec = -(-Mt_dec // gy_dec)
            sh_dec = 2 if (pcm_dec == 2 and Mt_dec % gy_dec == 0) else 1
            self.pcfg_d_to_d = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=(11, gy_dec), in0_block_w=16,
                out_subblock_h=sh_dec, out_subblock_w=3, per_core_M=pcm_dec, per_core_N=3,
                transpose_mcast=False, fused_activation=None,
            )
            self.pcfg_mlp_down = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=(11, gy_dec), in0_block_w=24 if fft % 24 == 0 else (28 if fft % 28 == 0 else 16),
                out_subblock_h=sh_dec, out_subblock_w=3, per_core_M=pcm_dec, per_core_N=3,
                transpose_mcast=False, fused_activation=None,
            )
            if Mt_dec > chip.grid.y:
                self.pcfg_self_qkv = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=(11, gy_dec), in0_block_w=16,
                    out_subblock_h=1, out_subblock_w=6, per_core_M=pcm_dec, per_core_N=6,
                    transpose_mcast=False, fused_activation=None,
                )
            else:
                self.pcfg_self_qkv = _make_1d_mcast_cfg(Mt_dec, dt, qkv_nt, chip.grid, fused_silu=False, fp32_acc=False)
        else:
            self.pcfg_self_qkv = _make_1d_mcast_cfg(Mt_dec, dt, qkv_nt, chip.grid, fused_silu=False, fp32_acc=False)
            self.pcfg_d_to_d   = _make_1d_mcast_cfg(Mt_dec, dt, dt, chip.grid, fused_silu=False, fp32_acc=False)
            self.pcfg_mlp_down = _make_1d_mcast_cfg(Mt_dec, fft, dt, chip.grid, fused_silu=False, fp32_acc=False)
        if self._use_fuse_glu:
            gy_dec = Mt_dec if Mt_dec <= chip.grid.y else -(-Mt_dec // 2)
            pcm_dec = -(-Mt_dec // gy_dec)
            glu_sw = 3 if self._glu_half_pcn == 9 else 8
            self.pcfg_mlp_gu = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=(self._glu_cols, gy_dec), in0_block_w=16,
                out_subblock_h=1, out_subblock_w=glu_sw, per_core_M=pcm_dec, per_core_N=2 * self._glu_half_pcn,
                transpose_mcast=False,
                fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU, 2.0, float(fft)),
            )
        else:
            if Mt_dec > chip.grid.y and chip.grid.x >= 11:
                gy_dec = -(-Mt_dec // 2)
                pcm_dec = -(-Mt_dec // gy_dec)
                pcn_gu = -(-(2 * fft) // 11)
                sw_gu = 6 if pcn_gu % 6 == 0 else (4 if pcn_gu % 4 == 0 else (3 if pcn_gu % 3 == 0 else 2))
                self.pcfg_mlp_gu = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=(11, gy_dec), in0_block_w=8,
                    out_subblock_h=1, out_subblock_w=sw_gu, per_core_M=pcm_dec, per_core_N=pcn_gu,
                    transpose_mcast=False, fused_activation=None,
                )
            else:
                self.pcfg_mlp_gu = _make_1d_mcast_cfg(Mt_dec, dt, 2 * fft, chip.grid, fused_silu=False, fp32_acc=False)

        # SDPA decode program configs
        self.sdpa_self_pcfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=chip.grid, q_chunk_size=0, k_chunk_size=256, exp_approx_mode=False
        )
        self.sdpa_cross_pcfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=chip.grid, q_chunk_size=0, k_chunk_size=512, exp_approx_mode=False
        )
        self.cc_lofi_fp32 = ttnn.init_device_compute_kernel_config(
            chip.mesh.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=True,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

        # Allocate persistent KV caches (self unpaged K=BFP8 / V=BFP4_B packed directly in DecSelfPrepOp!)
        zeros_self = torch.zeros((self.B, KV, self.Lmax, hd), dtype=torch.bfloat16)
        self.self_k = [chip.put(zeros_self, BFP8) for _ in range(dc.layers)]
        self.self_v = [chip.put(zeros_self, ttnn.bfloat4_b) for _ in range(dc.layers)]

        total_blocks = self.max_pool_chunks * self.n_cross_blocks
        zeros_cross = torch.zeros((total_blocks, H, self.CROSS_BLOCK, hd), dtype=torch.bfloat16)
        self.cross_k_pool = [chip.put(zeros_cross, ttnn.bfloat4_b) for _ in range(dc.layers)]
        self.cross_v_pool = [chip.put(zeros_cross, ttnn.bfloat4_b) for _ in range(dc.layers)]

        # Static full page table for paged_fill_cache: [max_pool_chunks, n_cross_blocks]
        pt_full = torch.arange(total_blocks, dtype=torch.int32).reshape(self.max_pool_chunks, self.n_cross_blocks)
        self.fill_page_table = ttnn.from_torch(
            pt_full, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=chip.mesh
        )

        # Persistent device input buffers for traced decode step
        self.in_tokens = ttnn.from_torch(
            torch.zeros((1, self.B), dtype=torch.int32), dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT, device=chip.mesh,
        )
        self.in_self_pos = ttnn.from_torch(
            torch.zeros((self.B,), dtype=torch.int32), dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT, device=chip.mesh,
        )
        self.in_enc_pos = ttnn.from_torch(
            torch.zeros((self.B,), dtype=torch.int32), dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT, device=chip.mesh,
        )
        self.in_cross_pt = ttnn.from_torch(
            torch.zeros((self.B, self.n_cross_blocks), dtype=torch.int32), dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT, device=chip.mesh,
        )

        # Persistent zero-copy host buffers for H2D/D2H (eliminates per-step ttnn.Tensor copies & allocations)
        def _mk_host_zc(shape, tt_dtype, torch_dtype):
            ht = ttnn.from_torch(torch.zeros(shape, dtype=torch_dtype), dtype=tt_dtype, layout=ttnn.ROW_MAJOR_LAYOUT)
            shard = ht.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0))
            tv = torch.from_dlpack(shard).view(torch_dtype).reshape(shape)
            return ht, shard, tv

        self._zc_shards = []
        self._ht_tokens, s0, self._tv_tokens = _mk_host_zc((1, self.B), ttnn.uint32, torch.int32)
        self._ht_self_pos, s2, self._tv_self_pos = _mk_host_zc((self.B,), ttnn.int32, torch.int32)
        self._ht_enc_pos, s3, self._tv_enc_pos = _mk_host_zc((self.B,), ttnn.int32, torch.int32)
        self._ht_cross_pt, s4, self._tv_cross_pt = _mk_host_zc((self.B, self.n_cross_blocks), ttnn.int32, torch.int32)
        self._ht_out, s5, self._tv_out = _mk_host_zc((self.B, 16), ttnn.uint32, torch.int32)
        self._zc_shards.extend([s0, s2, s3, s4, s5])
        # Direct zero-copy NumPy views over HostBuffer shards (eliminates per-step copy_ overhead!)
        self.tokens_np = self._tv_tokens[0].numpy()
        self.self_pos_np = self._tv_self_pos.numpy()
        self.enc_pos_np = self._tv_enc_pos.numpy()
        self.cross_pt_np = self._tv_cross_pt.numpy()
        self.out_np = self._tv_out.numpy()

        self._trace_id = None
        self._trace_out = None
        self._compiled = False
        self._lm_h_bfp8 = False
        self.lm_argmax_op = LMArgmaxOp(chip.mesh, B=self.B, D=D, V=V, bfp8=self.lm_bfp8, h_bfp8=self._lm_h_bfp8)
        self.embed_norm_op = DecEmbedNormOp(chip.mesh, B=self.B, D=D)
        self.self_prep_op = DecSelfPrepOp(chip.mesh, B=self.B, hd=hd, Lmax=self.Lmax)
        self.cross_prep_op = DecCrossPrepOp(chip.mesh, B=self.B, hd=hd)
        self.add_rmsnorm_op = DecAddRMSNormOp(chip.mesh, B=self.B, D=D)
        self.mlp_swiglu_op = FusedGLUOp(chip.mesh, Mt=Mt_dec, Wt=fft, is_silu=True, in_bfp8=False, out_bfp8=False)
        self.cross_kv_fill_ops = {}

    # ---------------------------------------------------------------- cross-KV fill
    def fill_cross_kv(self, enc_2d, pool_slots_tt, B_enc, Tp, pcfg_bridge=None, pcfg_cross_kv=None, pcfg_cross_kv3=None):
        """Pure device-only (traceable!) cross-KV fill: projects packed encoder output
        [1, 1, B_enc*Tp, enc_d] through bridge + 4 fused c_kv + 110-core CrossKVFillOp directly into DRAM pools.
        """
        c = self.chip
        dc = self.cfg.dec
        assert Tp % 32 == 0 and Tp <= self.Tp, f"expected Tp<= {self.Tp}, got {Tp}"
        key = (B_enc, Tp)
        fill_op = self.cross_kv_fill_ops.get(key)
        if fill_op is None:
            fill_op = CrossKVFillOp(c.mesh, B_enc=B_enc, Tp=Tp, H=dc.heads, hd=dc.head_dim)
            self.cross_kv_fill_ops[key] = fill_op

        br = c.linear(enc_2d, self.bridge, program_config=pcfg_bridge, memory_config=L1, cc=c.cc_lofi_bf16)
        ttnn.deallocate(enc_2d)
        for j, L in enumerate(self.layers):
            ckv = c.linear(br, L["c_kv"], program_config=pcfg_cross_kv, memory_config=L1, cc=c.cc_lofi_bf16)
            fill_op(ckv, L["ckn_rm"], pool_slots_tt, self.cross_k_pool[j], self.cross_v_pool[j], dc.eps)
            ttnn.deallocate(ckv)
        ttnn.deallocate(br)

    # ---------------------------------------------------------------- decode step
    def _decode_forward_body(self):
        """One batched decode step on persistent input tensors -> [1, 1, B] uint32 argmax tokens."""
        c = self.chip
        dc = self.cfg.dec
        B, D, H, KV, hd = self.B, dc.d, dc.heads, dc.kv_heads, dc.head_dim

        # Fused 110-core Token Embedding + Layer-0 RMSNorm -> [1, 1, B, D] TILE in L1 (18.5us vs 55.5us!)
        n_layers = len(self.layers)
        x, h = self.embed_norm_op(
            self.in_tokens, self.emb, self.layers[0]["input_layernorm_rm"], dc.eps, output_mem_config=L1
        )
        for j, L in enumerate(self.layers):
            # ---- Self-attention ----
            qkv = c.linear(h, L["w_self"], program_config=self.pcfg_self_qkv, memory_config=L1, cc=c.cc_lofi_bf16)
            ttnn.deallocate(h)
            q_rot = self.self_prep_op(
                qkv, L["sqkn_rm"], self.cossin_rm, self.tm_sh,
                self.self_k[j], self.self_v[j], self.in_self_pos, dc.eps, self.sh_q_cfg,
            )
            ttnn.deallocate(qkv)

            # Self-attention SDPA directly outputs concatenated [1, 1, B, D] in L1!
            o_4d = ttnn.transformer.scaled_dot_product_attention_decode(
                q_rot, self.self_k[j], self.self_v[j],
                is_causal=True, cur_pos_tensor=self.in_self_pos,
                scale=self.scale, program_config=self.sdpa_self_pcfg, compute_kernel_config=c.cc,
                memory_config=L1,
            )
            ttnn.deallocate(q_rot)
            a_self = c.linear(o_4d, L["s_o"], program_config=self.pcfg_d_to_d, memory_config=L1, cc=c.cc_lofi_bf16)
            ttnn.deallocate(o_4d)
            h = self.add_rmsnorm_op(x, a_self, L["post_attention_layernorm_rm"], dc.eps, write_x=True, output_mem_config=L1)
            ttnn.deallocate(a_self)

            # ---- Cross-attention (paged Flash-Decode with cur_pos_tensor = T_valid - 1) ----
            cq = c.linear(h, L["c_q"], program_config=self.pcfg_d_to_d, memory_config=L1, cc=c.cc_lofi_bf16)
            ttnn.deallocate(h)
            cq_sh = self.cross_prep_op(cq, L["cqn_rm"], dc.eps, self.sh_q_cfg)
            ttnn.deallocate(cq)

            # Cross-attention paged SDPA directly outputs concatenated [1, 1, B, D] in L1!
            oc_4d = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                cq_sh, self.cross_k_pool[j], self.cross_v_pool[j], self.in_cross_pt,
                is_causal=True, cur_pos_tensor=self.in_enc_pos,
                scale=self.scale, program_config=self.sdpa_cross_pcfg, compute_kernel_config=self.cc_lofi_fp32,
                memory_config=L1,
            )
            ttnn.deallocate(cq_sh)
            a_cross = c.linear(oc_4d, L["c_o"], program_config=self.pcfg_d_to_d, memory_config=L1, cc=c.cc_lofi_bf16)
            ttnn.deallocate(oc_4d)
            h = self.add_rmsnorm_op(x, a_cross, L["final_layernorm_rm"], dc.eps, write_x=True, output_mem_config=L1)
            ttnn.deallocate(a_cross)

            # ---- Fused SwiGLU MLP ----
            if self._use_fuse_glu:
                prod = c.linear(
                    h, L["w_gate_up"], L["b_gate_up"],
                    program_config=self.pcfg_mlp_gu, memory_config=L1, cc=c.cc_hifi2_bf16, dtype=BF16,
                )
                ttnn.deallocate(h)
            else:
                gu = c.linear(h, L["w_gate_up"], program_config=self.pcfg_mlp_gu, memory_config=L1, cc=c.cc_lofi_bf16)
                ttnn.deallocate(h)
                prod = self.mlp_swiglu_op(gu, output_mem_config=L1)
                ttnn.deallocate(gu)
            m = c.linear(prod, L["w_down"], program_config=self.pcfg_mlp_down, memory_config=L1, cc=c.cc_lofi_bf16)
            ttnn.deallocate(prod)
            next_w_rm = self.layers[j + 1]["input_layernorm_rm"] if j + 1 < n_layers else self.norm_rm
            h_mem = L1
            h = self.add_rmsnorm_op(x, m, next_w_rm, dc.eps, write_x=(j + 1 < n_layers), output_mem_config=h_mem)
            ttnn.deallocate(m)

        ttnn.deallocate(x)

        # ---- Fused 110-core Dual-NOC LM head + argmax ----
        if self._lm_h_bfp8:
            h8 = ttnn.typecast(h, BFP8, memory_config=L1)
            ttnn.deallocate(h)
            idxs = self.lm_argmax_op(h8, self.lm)
            ttnn.deallocate(h8)
        else:
            idxs = self.lm_argmax_op(h, self.lm)
            ttnn.deallocate(h)
        return idxs

    def compile(self):
        """Run one untraced decode step to populate the program cache."""
        if not self._compiled:
            out = self._decode_forward_body()
            ttnn.synchronize_device(self.chip.mesh)
            ttnn.deallocate(out)
            self._compiled = True

    def ensure_trace(self):
        """Compile programs once and capture the decode step into a TT-NN trace."""
        if self._trace_id is not None:
            return
        mesh = self.chip.mesh
        self.compile()
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        self._trace_out = self._decode_forward_body()
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.synchronize_device(mesh)
        self._trace_id = tid

    def release_trace(self):
        if self._trace_id is not None:
            ttnn.release_trace(self.chip.mesh, self._trace_id)
            self._trace_id = None
            if self._trace_out is not None:
                ttnn.deallocate(self._trace_out)
                self._trace_out = None
        for attr in (
            "tokens_np", "self_pos_np", "enc_pos_np", "cross_pt_np", "out_np",
            "_tv_tokens", "_tv_self_pos", "_tv_enc_pos", "_tv_cross_pt", "_tv_out",
        ):
            if hasattr(self, attr):
                setattr(self, attr, None)
        if hasattr(self, "_zc_shards"):
            self._zc_shards.clear()

    def launch_step_direct(self, update_cross=True):
        """Zero-copy traced decode launch reading directly from self.*_np HostBuffer views."""
        if self._trace_id is None:
            self.ensure_trace()
        ttnn.copy_host_to_device_tensor(self._ht_tokens, self.in_tokens)
        ttnn.copy_host_to_device_tensor(self._ht_self_pos, self.in_self_pos)
        if update_cross:
            ttnn.copy_host_to_device_tensor(self._ht_enc_pos, self.in_enc_pos)
            ttnn.copy_host_to_device_tensor(self._ht_cross_pt, self.in_cross_pt)
        ttnn.execute_trace(self.chip.mesh, self._trace_id, cq_id=0, blocking=False)
        return self._trace_out

    def read_step_direct(self, out_t):
        """Read argmax token IDs directly into self.out_np[:, 0] as a Python list."""
        ttnn.copy_device_to_host_tensor(out_t, self._ht_out)
        return self.out_np[:, 0].tolist()

    def read_step_direct_np(self, out_t):
        """Read argmax token IDs directly into self.out_np[:, 0] (zero-copy NumPy view)."""
        ttnn.copy_device_to_host_tensor(out_t, self._ht_out)
        return self.out_np[:, 0]

    def launch_step_batch(self, tokens_i32, self_pos_i32, enc_pos_i32, cross_pt_i32, use_trace=True, update_cross=True):
        """Upload decode step metadata and enqueue the traced decode step on CQ0 without blocking."""
        mesh = self.chip.mesh
        if use_trace:
            self.ensure_trace()

        self._tv_tokens[0].copy_(tokens_i32)
        self._tv_self_pos.copy_(self_pos_i32)
        ttnn.copy_host_to_device_tensor(self._ht_tokens, self.in_tokens)
        ttnn.copy_host_to_device_tensor(self._ht_self_pos, self.in_self_pos)
        if update_cross:
            self._tv_enc_pos.copy_(enc_pos_i32)
            self._tv_cross_pt.copy_(cross_pt_i32)
            ttnn.copy_host_to_device_tensor(self._ht_enc_pos, self.in_enc_pos)
            ttnn.copy_host_to_device_tensor(self._ht_cross_pt, self.in_cross_pt)

        if use_trace:
            ttnn.execute_trace(mesh, self._trace_id, cq_id=0, blocking=False)
            return self._trace_out
        return self._decode_forward_body()

    def read_step_batch(self, out_t, use_trace=True):
        """Read argmax token IDs from a launched decode step via zero-copy persistent host buffer."""
        ttnn.copy_device_to_host_tensor(out_t, self._ht_out)
        res = self._tv_out[:, 0].tolist()
        if not use_trace:
            ttnn.deallocate(out_t)
        return res

    def step_batch(self, tokens_i32, self_pos_i32, enc_pos_i32, cross_pt_i32, use_trace=True, sleep_s=0.0, update_cross=True):
        """Copy host step metadata into persistent tensors, run traced decode step,
        and return list[int] of B argmax token IDs.
        """
        out_t = self.launch_step_batch(
            tokens_i32, self_pos_i32, enc_pos_i32, cross_pt_i32, use_trace=use_trace, update_cross=update_cross
        )
        if use_trace and sleep_s > 0.0:
            time.sleep(sleep_s)
        return self.read_step_batch(out_t, use_trace=use_trace)
