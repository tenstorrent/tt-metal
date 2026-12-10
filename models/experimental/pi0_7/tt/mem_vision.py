# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""MEM history video encoder on TT (full_variant/torch_pi07_full.py: encode_frames, mem_attention).

One camera, K frames (oldest first, frame K-1 = now), on the pi0.5 SigLIP tower's block-sharded path, in chunks of B
frames. Temporal layers (MEM-ATTN): query (p, t) softmaxes over its own frame's 1024 keys plus the same patch's
earlier valid frames. Done as stock SDPA + one merge kernel (mem_merge.py), using the head-dim padding (72 -> 96):
  - 32 keys are appended to every frame: a marker (k = KXV e[95], v = e[82]) and 31 pads (k = -30000 e[95]);
  - in temporal layers the q bias is 1 in dim 95 of every head (its weight column is zero), so the marker scores
    mu = scale * KXV for every query and the pads score -3535, i.e. nothing;
  - the SDPA output's dim 82 is then m = e^mu / (Z + e^mu), and mem_merge folds in the temporal keys exactly.
The o-proj's padded rows are zero, so dims 72..95 never reach the residual.
"""

import torch
import ttnn

from models.experimental.pi0_5.tt import ttnn_siglip as sg
from models.experimental.pi0_7.tt.mem_merge import mem_merge

KXV = -85.0  # marker key value in the constant dim: mu = scale * KXV ~ -10, see mem_merge.py
CONST_DIM, MARKER_DIM = 95, 82


class TtMemVision:
    def __init__(self, tower, cfg, num_frames, device, batch=2):
        from models.experimental.pi0_7.full_variant.torch_pi07_full import temporal_embedding

        self.tower, self.cfg, self.K, self.device, self.B = tower, cfg, num_frames, device, batch
        K = num_frames
        assert K % batch == 0
        self.chunks = [(a, a + batch) for a in range(0, K, batch)]
        self.temporal = set(cfg.temporal_layers) if K > 1 else set()
        self.drop = cfg.drop_layer
        at = tower.blocks[0].attention
        self.H, self.d, self.dp, self.scale = at.num_heads, at.head_dim, at.padded_head_dim, at.scale
        assert self.d <= MARKER_DIM < CONST_DIM < self.dp and MARKER_DIM // 32 == self.dp // 32 - 1
        W = cfg.vision_width
        P = (cfg.image_size // cfg.patch_size) ** 2
        self.P, self.W = P, W
        tl = lambda t, dt=ttnn.bfloat16, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(
            t, dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc
        )
        # e(t) per chunk, broadcast over the patches: [B, 1, P, W] rows of frame b hold e(t_b)
        times = -cfg.history_stride_s * torch.arange(K - 1, -1, -1, dtype=torch.float32)
        e = temporal_embedding(times, W, cfg.time_min_period, cfg.time_max_period)
        self.E = [
            tl(e[a:b, None, None, :].expand(b - a, 1, P, W).reshape(1, 1, (b - a) * P, W)) for a, b in self.chunks
        ]
        # marker + pad keys / values, shared by every frame and head
        kx = torch.zeros(1, self.H, 32, self.dp)
        vx = torch.zeros(1, self.H, 32, self.dp)
        kx[..., 0, CONST_DIM] = KXV
        kx[..., 1:, CONST_DIM] = -30000.0
        vx[..., 0, MARKER_DIM] = 1
        self.kx = tl(kx.expand(batch, -1, -1, -1).contiguous())
        self.vx = tl(vx.expand(batch, -1, -1, -1).contiguous())
        self.mu = float(torch.tensor(self.scale, dtype=torch.float32) * KXV)
        # temporal layers: q bias 1 in the constant dim of every head
        self.bqkv = {}
        for i in self.temporal:
            at_i = tower.blocks[i].attention
            bias = ttnn.to_torch(at_i.bqkv).float().contiguous()
            bias.view(*bias.shape[:-1], 3, self.H, self.dp)[..., 0, :, CONST_DIM] = 1.0
            self.bqkv[i] = ttnn.from_torch(bias, at_i.bqkv.dtype, layout=ttnn.TILE_LAYOUT, device=device)
        self.set_frame_valid(torch.ones(K, dtype=torch.bool))

    def set_frame_valid(self, frame_valid):
        """frame_valid [K] bool (frame K-1 must be valid): tile j of the validity tensor is all 1.0 or 0.0."""
        v = torch.tensor([1.0 if bool(x) else 0.0 for x in frame_valid])
        v = v[:, None, None].expand(-1, 32, 32).permute(1, 0, 2).reshape(1, 1, 32, 32 * self.K)
        if getattr(self, "valid", None) is None:
            self.valid = ttnn.from_torch(v, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
        else:  # in place, so a captured trace sees the new mask
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(v, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.valid)

    # ------------------------------------------------------------------ pieces
    def _embed(self, px):
        tw = self.tower
        h = tw.patch_embed.forward(px)
        pos = ttnn.embedding(tw.position_ids, tw.pos_emb_weights, layout=ttnn.TILE_LAYOUT)
        h = ttnn.add(h, pos, memory_config=ttnn.L1_MEMORY_CONFIG)
        b, p, w = h.shape
        return ttnn.reshape(h, (1, 1, int(b) * int(p), int(w)))

    def _mcs(self, b):
        return self.tower._get_bs_memcfgs(b, self.P)

    def _block(self, blk, z, b):
        mh, mq, ma, mi = self._mcs(b)
        return blk.forward_bs(z, mh, mq, ma, mi, n_batch=b, n_seq=self.P)

    def _qkv(self, blk, z, b, i):
        at = blk.attention
        mh = self._mcs(b)[0]
        gx, gy = sg._SIGLIP_BS_GRID
        h = blk._sharded_layer_norm_bs(z, blk.ln1_weight, blk.ln1_bias, mh)
        pc = sg._build_bs_matmul_pcfg(b * self.P // 32, self.W // 32, at._qkv_n_tiles, gx, gy, dst_budget=4)
        x = ttnn.linear(
            h,
            at.wqkv,
            bias=self.bqkv[i],
            dtype=sg._SIGLIP_ACT_DTYPE,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            compute_kernel_config=at.compute_kernel_config_hifi4,
            program_config=pc,
        )
        ttnn.deallocate(h)
        x = ttnn.reshape(x, (b, 1, self.P, int(x.shape[-1])))
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            x, num_heads=self.H, num_kv_heads=self.H, transpose_k_heads=False, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        ttnn.deallocate(x)
        return q, k, v

    def _sdpa(self, blk, q, k, v):
        at = blk.attention
        k2 = ttnn.concat([k, self.kx], dim=2)
        v2 = ttnn.concat([v, self.vx], dim=2)
        pcfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=at.grid_size,
            q_chunk_size=256,
            k_chunk_size=self._kchunk(int(k2.shape[2])),
            exp_approx_mode=False,
        )
        o = ttnn.transformer.scaled_dot_product_attention(
            q,
            k2,
            v2,
            is_causal=False,
            scale=self.scale,
            program_config=pcfg,
            compute_kernel_config=at.compute_kernel_config_sdpa,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(k2)
        ttnn.deallocate(v2)
        return o

    @staticmethod
    def _kchunk(nk):
        for c in (512, 352, 256, 160, 128, 96, 64, 32):
            if nk % c == 0:
                return c
        raise ValueError(nk)

    def _oproj(self, blk, o, b):
        at = blk.attention
        mh = self._mcs(b)[0]
        gx, gy = sg._SIGLIP_BS_GRID
        x = ttnn.experimental.nlp_concat_heads(o, memory_config=ttnn.L1_MEMORY_CONFIG)
        x = ttnn.reshape(x, (1, 1, b * self.P, int(x.shape[-1])))
        pc = sg._build_bs_matmul_pcfg(b * self.P // 32, at._oproj_k_tiles, at._oproj_n_tiles, gx, gy, dst_budget=4)
        return ttnn.linear(
            x,
            at.wo,
            bias=at.bo,
            dtype=sg._SIGLIP_ACT_DTYPE,
            memory_config=mh,
            compute_kernel_config=at.compute_kernel_config_hifi4,
            program_config=pc,
        )

    def _temporal_layer(self, blk, i, zs):
        qs, ks, vs, os_ = [], [], [], []
        for c, (a, b) in enumerate(self.chunks):
            mh = self._mcs(b - a)[0]
            zs[c] = ttnn.add(zs[c], ttnn.to_memory_config(self.E[c], mh), memory_config=mh)  # MEM-EMB: in residual
            q, k, v = self._qkv(blk, zs[c], b - a, i)
            qs.append(q)
            ks.append(k)
            vs.append(v)
            os_.append(self._sdpa(blk, q, k, v))
        mem_merge(qs, ks, vs, os_, self.valid, num_frames=self.K, scale=self.scale, mu=self.mu, marker_dim=MARKER_DIM)
        for t in qs + ks + vs:
            ttnn.deallocate(t)
        for c, (a, b) in enumerate(self.chunks):
            mh, _, _, mi = self._mcs(b - a)
            z = ttnn.add(zs[c], self._oproj(blk, os_[c], b - a), memory_config=mh)
            ttnn.deallocate(os_[c])
            h = blk._sharded_layer_norm_bs(z, blk.ln2_weight, blk.ln2_bias, mh)
            zs[c] = ttnn.add(z, blk.mlp.forward_bs(h, mh, mi), memory_config=mh)
        return zs

    # ------------------------------------------------------------------ forward
    def forward(self, px, upto=None):
        """px: [K, P, 608] host-unfolded patches on device (TtPi07._pixels). -> [1, P, W] features of frame K-1.
        upto=i: return the hidden states after layer i as a list of per-chunk tensors (tests)."""
        tw = self.tower
        zs = []
        for a, b in self.chunks:
            h = self._embed(ttnn.slice(px, (a, 0, 0), (b, *list(px.shape)[1:])))
            zs.append(ttnn.to_memory_config(h, self._mcs(b - a)[0], dtype=ttnn.bfloat16))
        for i, blk in enumerate(tw.blocks):
            if i in self.temporal:
                zs = self._temporal_layer(blk, i, zs)
            else:
                zs = [self._block(blk, z, b - a) for z, (a, b) in zip(zs, self.chunks)]
            if i == upto:
                return zs
            if i == self.drop and len(self.chunks) * self.B > 1:  # MEM-DROP: keep frame K-1 only
                last = ttnn.sharded_to_interleaved(zs[-1], memory_config=ttnn.L1_MEMORY_CONFIG)
                n = int(last.shape[-2])
                last = ttnn.slice(last, (0, 0, n - self.P, 0), (1, 1, n, self.W))
                for z in zs:
                    ttnn.deallocate(z)
                zs = [ttnn.to_memory_config(last, self._mcs(1)[0])]
                self.chunks = [(self.K - 1, self.K)]
        self.chunks = [(a, a + self.B) for a in range(0, self.K, self.B)]
        h = ttnn.sharded_to_interleaved(zs[0], memory_config=ttnn.L1_MEMORY_CONFIG)
        h = ttnn.reshape(h, (1, self.P, self.W))
        return ttnn.layer_norm(
            h,
            weight=tw.post_ln_weight,
            bias=tw.post_ln_bias,
            epsilon=self.cfg_eps(),
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )

    def cfg_eps(self):
        return self.tower.config.layer_norm_eps
