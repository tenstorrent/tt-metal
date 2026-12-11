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

import os

import torch
import ttnn

from models.experimental.pi0_5.tt import ttnn_siglip as sg
from models.experimental.pi0_7.tt.mem_merge import mem_merge

KXV = -85.0  # marker key value in the constant dim: mu = scale * KXV ~ -10, see mem_merge.py
CONST_DIM, MARKER_DIM = 95, 82
# SDPA (q_chunk, k_chunk) per frames in the call, 1024 patches per frame. 16 heads x 2 frames x 4 q chunks of 256 is
# 128 work units on 120 cores (a second, nearly empty round). Traced one-chip sweep (HiFi4, DRAM inputs):
#   plain, 1024 keys:  2 frames 64/256 364 us -> 128/256 251 us
#   temporal, 1056:    2 frames 256/352 411 -> 128/352 318 (128/1056: 296);  1 frame 256/352 204 -> 64/352 166
# k chunks of 1056 (and 1-frame plain 256/512) clash with the L1 buffers in the model; in row 0 of the 16-chip
# pipeline the encoder went 46.4 -> 44.3 ms. Frames not listed keep the tower's / previous chunks.
_PLAIN_CHUNKS = {2: (128, 256)}
_TEMPORAL_CHUNKS = {2: (128, 352), 1: (64, 352)}


def _chunks_env(name, default):
    """PI07_MEM_SDPA_PLAIN / _TEMPORAL = "frames:q,k;frames:q,k" ("" = the tower's / old defaults)"""
    v = os.environ.get(name)
    if v is None:
        return default
    return {int(a): tuple(int(x) for x in b.split(",")) for a, b in (p.split(":") for p in v.split(";") if p)}


_PLAIN_CHUNKS = _chunks_env("PI07_MEM_SDPA_PLAIN", _PLAIN_CHUNKS)
_TEMPORAL_CHUNKS = _chunks_env("PI07_MEM_SDPA_TEMPORAL", _TEMPORAL_CHUNKS)


class TtMemVision:
    """K-frame window, oldest first. One chip: every frame local (pairs=None). Frame split over chip pairs
    (pairs = [(sender socket, receiver socket)] per pair, device 2c / 2c+1 of a 1 x 2n mesh): each chip runs K/2
    frames as window positions K/2..K-1 (even chip: frames 0..K/2-1, odd chip: frames K/2..K-1, by its time
    embedding); at the temporal layers the even chip sends its K/V to the odd one, which merges them as positions
    0..K/2-1. The even chip's own received slots are zeros and masked off, so every chip runs the same program."""

    def __init__(self, tower, cfg, num_frames, device, batch=2, pairs=None, kv_bf8=None):
        from models.experimental.pi0_7.full_variant.torch_pi07_full import temporal_embedding

        self.tower, self.cfg, self.K, self.device, self.pairs = tower, cfg, num_frames, device, pairs
        K = num_frames
        self.L = K // 2 if pairs else K  # local frames per chip
        self.T0 = K - self.L
        self.B = batch  # frames per tower batch: the SigLIP block's buffers clash with L1 at batch 3
        self._chunks0 = [(a, min(a + batch, self.L)) for a in range(0, self.L, batch)]  # local frame ranges
        self.chunks = list(self._chunks0)
        self.temporal = set(cfg.temporal_layers) if K > 1 else set()
        self.drop = cfg.drop_layer
        at = tower.blocks[0].attention
        self.H, self.d, self.dp, self.scale = at.num_heads, at.head_dim, at.padded_head_dim, at.scale
        assert self.d <= MARKER_DIM < CONST_DIM < self.dp and MARKER_DIM // 32 == self.dp // 32 - 1
        W = cfg.vision_width
        P = (cfg.image_size // cfg.patch_size) ** 2
        self.P, self.W = P, W
        self.ndev = device.get_num_devices() if hasattr(device, "get_num_devices") else 1
        assert not pairs or self.ndev == 2 * len(pairs)
        rep = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(  # noqa: E731
            t, dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        # per device, stacked on dim 0 (pair mode) or one copy (one chip)
        self.per_dev = lambda ts: (  # noqa: E731
            ttnn.from_torch(
                torch.cat(ts),
                ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0),
            )
            if self.ndev > 1
            else ttnn.from_torch(ts[0], ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        )
        # e(t) per local chunk, broadcast over the patches: rows of local frame b hold e(t_b) for this chip's frames
        times = -cfg.history_stride_s * torch.arange(K - 1, -1, -1, dtype=torch.float32)
        e = temporal_embedding(times, W, cfg.time_min_period, cfg.time_max_period)

        def e_rows(f0, a, b):  # frames f0 + a .. f0 + b - 1
            return e[f0 + a : f0 + b, None, None, :].expand(b - a, 1, P, W).reshape(1, 1, (b - a) * P, W)

        firsts = [0 if d % 2 == 0 else self.L for d in range(self.ndev)] if pairs else [0]
        self.E = [self.per_dev([e_rows(f, a, b) for f in firsts]) for a, b in self.chunks]
        # marker + pad keys / values, shared by every frame and head
        kx = torch.zeros(1, self.H, 32, self.dp)
        vx = torch.zeros(1, self.H, 32, self.dp)
        kx[..., 0, CONST_DIM] = KXV
        kx[..., 1:, CONST_DIM] = -30000.0
        vx[..., 0, MARKER_DIM] = 1
        self.kx = {n: rep(kx.expand(n, -1, -1, -1).contiguous()) for n in {b - a for a, b in self.chunks}}
        self.vx = {n: rep(vx.expand(n, -1, -1, -1).contiguous()) for n in {b - a for a, b in self.chunks}}
        self.mu = float(torch.tensor(self.scale, dtype=torch.float32) * KXV)
        # temporal layers: q bias 1 in the constant dim of every head
        self.bqkv = {}
        for i in self.temporal:
            at_i = tower.blocks[i].attention
            bq = ttnn.get_device_tensors(at_i.bqkv)[0] if self.ndev > 1 else at_i.bqkv
            bias = ttnn.to_torch(bq).float().contiguous()
            bias.view(*bias.shape[:-1], 3, self.H, self.dp)[..., 0, :, CONST_DIM] = 1.0
            self.bqkv[i] = rep(bias, at_i.bqkv.dtype)
        # pair mode: the earlier half's K/V arrive here (zeros, and masked off, on the even chips)
        # the K/V the merge reads (and the pairs send): bf8 halves the chip-to-chip bytes (2 fabric links: 17 GB/s)
        self.kv_dt = ttnn.bfloat8_b if (bool(pairs) if kv_bf8 is None else kv_bf8) else ttnn.bfloat16
        if pairs:
            zs = [torch.zeros(b - a, self.H, P, self.dp) for a, b in self.chunks]
            self.kr, self.vr = [rep(z, self.kv_dt) for z in zs], [rep(z, self.kv_dt) for z in zs]
        self.valid = None
        self.set_frame_valid(torch.ones(K, dtype=torch.bool))

    def set_frame_valid(self, frame_valid):
        """frame_valid [K] bool (frame K-1 must be valid): tile j of the validity tensor is all 1.0 or 0.0."""
        fv = [1.0 if bool(x) else 0.0 for x in frame_valid]
        tiles = lambda v: torch.tensor(v)[:, None, None].expand(-1, 32, 32).permute(1, 0, 2).reshape(1, 1, 32, -1)
        if self.pairs:  # window positions: even chip [nothing | its frames], odd chip [even's frames | its frames]
            L = self.L
            per = [tiles([0.0] * L + fv[:L]) if d % 2 == 0 else tiles(fv) for d in range(self.ndev)]
        else:
            per = [tiles(fv)]
        if self.valid is None:
            self.valid = self.per_dev(per)
        else:  # in place, so a captured trace sees the new mask
            src = torch.cat(per)
            mapper = ttnn.ShardTensorToMesh(self.device, dim=0) if self.ndev > 1 else None
            t = ttnn.from_torch(src, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper, device=None)
            ttnn.copy_host_to_device_tensor(t, self.valid)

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
        return blk.forward_bs(z, mh, mq, ma, mi, n_batch=b, n_seq=self.P, sdpa_chunks=_PLAIN_CHUNKS.get(b))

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
        n = int(k.shape[0])
        k2 = ttnn.concat([k, self.kx[n]], dim=2)
        v2 = ttnn.concat([v, self.vx[n]], dim=2)
        qc, kc = _TEMPORAL_CHUNKS.get(n, (256, self._kchunk(int(k2.shape[2]))))
        pcfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=at.grid_size,
            q_chunk_size=qc,
            k_chunk_size=kc,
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
        if self.kv_dt != ttnn.bfloat16:
            km = [ttnn.typecast(k, self.kv_dt, memory_config=ttnn.DRAM_MEMORY_CONFIG) for k in ks]
            vm = [ttnn.typecast(v, self.kv_dt, memory_config=ttnn.DRAM_MEMORY_CONFIG) for v in vs]
        else:
            km, vm = ks, vs
        # even chip -> odd chip: its frames' K/V. A send blocks until the odd chip's recv runs, so the recvs come
        # before the local SDPA: posted after it, the even chip waited out the odd chip's SDPA at the first temporal
        # layer and stayed that far behind until the gather at the end of the encoder
        # (0.9 ms of row 0)
        if self.pairs:
            for snd, _ in self.pairs:
                for c in range(len(self.chunks)):
                    ttnn.experimental.send_direct_async(km[c], snd)
                    ttnn.experimental.send_direct_async(vm[c], snd)
            for _, rcv in self.pairs:
                for c in range(len(self.chunks)):
                    ttnn.experimental.recv_direct_async(self.kr[c], rcv)
                    ttnn.experimental.recv_direct_async(self.vr[c], rcv)
        for c in range(len(self.chunks)):
            os_.append(self._sdpa(blk, qs[c], ks[c], vs[c]))
        frames = lambda xs: [(x, b) for x, (a, e) in zip(xs, self.chunks) for b in range(e - a)]  # noqa: E731
        kv = [(k, v, b) for (k, b), (v, _) in zip(frames(km), frames(vm))]
        if self.pairs:
            kv = [(k, v, b) for (k, b), (v, _) in zip(frames(self.kr), frames(self.vr))] + kv
        qo = [(q, o, b) for (q, b), (o, _) in zip(frames(qs), frames(os_))]
        mem_merge(kv, qo, self.valid, scale=self.scale, mu=self.mu, marker_dim=MARKER_DIM)
        for t in qs + ks + vs + (km + vm if km is not ks else []):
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
        """px: [L, P, 608] host-unfolded patches of the local frames on device (TtPi07._pixels).
        -> [1, P, W] features of the newest local frame (frame K-1 on one chip / on the odd chip of a pair).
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
            if i == self.drop and self.L > 1:  # MEM-DROP: keep the newest local frame only
                last = ttnn.sharded_to_interleaved(zs[-1], memory_config=ttnn.L1_MEMORY_CONFIG)
                n = int(last.shape[-2])
                last = ttnn.slice(last, (0, 0, n - self.P, 0), (1, 1, n, self.W))
                for z in zs:
                    ttnn.deallocate(z)
                zs = [ttnn.to_memory_config(last, self._mcs(1)[0])]
                self.chunks = [(self.L - 1, self.L)]
        self.chunks = list(self._chunks0)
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
