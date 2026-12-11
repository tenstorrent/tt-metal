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
# PI07_MEM_GRID10=1: 2-frame chunks (64 tile rows) on the whole 12 x 10 grid, 7 tile rows per core (the last core row
# gets 1; uneven block shards), instead of the tower's 12 x 8 (8 rows). One chip, traced: QKV 108 -> 97 us, fc1 + GELU
# 192 -> 172, fc2 112 -> 100, O 40 -> 36, layer norm 37 -> 29; outputs identical.
GRID10 = os.environ.get("PI07_MEM_GRID10", "1") == "1"


# the 2-frame layer norms with bf16 DST (HiFi4) instead of fp32: 29.6 -> 21.2 us, PCC 0.99999 vs torch on its own,
# MEM and actions PCC both slightly up; PI07_MEM_LN_FP32=1 restores fp32
_LN2_CFG = (
    ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True
    )
    if os.environ.get("PI07_MEM_LN_FP32", "0") == "0"
    else sg._SIGLIP_LN_CFG
)


# chips holding only past frames (MemLayout.stop_at_drop) run fc1 with the fast-approximate GELU instead of the tanh
# form: 175 -> 110 us per 2-frame fc1 on the MEM critical path; those frames reach the output only through their
# temporal-layer K/V. PI07_MEM_GELU_PAST=0 keeps the tanh GELU there.
_GELU_PAST = (
    ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU, 1.0) if os.environ.get("PI07_MEM_GELU_PAST", "1") == "1" else None
)


_LOFI = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True, fp32_dest_acc_en=True, packer_l1_acc=True
)
_LOFI_PAST = ttnn.WormholeComputeKernelConfig(  # bf16 DST: 3-6 us less per 2-frame matmul than fp32 DST
    math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True, fp32_dest_acc_en=False, packer_l1_acc=True
)


_SDPA_PAST = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True
)


def _chunks_env(name, default):
    """PI07_MEM_SDPA_PLAIN / _TEMPORAL = "frames:q,k;frames:q,k" ("" = the tower's / old defaults)"""
    v = os.environ.get(name)
    if v is None:
        return default
    return {int(a): tuple(int(x) for x in b.split(",")) for a, b in (p.split(":") for p in v.split(";") if p)}


_PLAIN_CHUNKS = _chunks_env("PI07_MEM_SDPA_PLAIN", _PLAIN_CHUNKS)
_TEMPORAL_CHUNKS = _chunks_env("PI07_MEM_SDPA_TEMPORAL", _TEMPORAL_CHUNKS)


class MemLayout:
    """How the chips of one mesh take part in a camera's K-frame window (positions 0..K-1, oldest first).
    L: local frames per chip; firsts[d]: window position of device d's first local frame (its time embedding);
    recv: frames per received K/V slot; the merge sees [received frames..., local frames] in window order;
    kv_pos[d]: window position of each of those entries on device d (None: masked off, e.g. zero slots on a chip
    that receives nothing); plan: what every temporal layer moves, in queue order (sends block until the receiving
    chip runs its recv, so the order across chips must not form a cycle):
        ("send", sender socket)              every local chunk's K, then V
        ("recv", receiver socket, [slot..])  one (K, V) per listed slot (the sender's chunks)
        ("send_h", ...) / ("recv_h", ...)    the same with each chunk's layer-norm output h (bf8, [n, 1, P, W]): 2.7x
                                             fewer bytes than K and V; the receiver computes K | V from h itself
    stop_at_drop: these chips' frames are done after the drop layer (the newest frame lives on another chip); they
    then only send that layer's K/V (their outputs of it would never be read).
    plan_last: the drop layer's plan, if different (only the chip with the newest frame still needs K/V there)."""

    def __init__(self, L, firsts, recv=(), kv_pos=None, plan=(), stop_at_drop=False, plan_last=None):
        self.L, self.firsts, self.recv, self.plan, self.stop_at_drop = (
            L,
            list(firsts),
            list(recv),
            list(plan),
            stop_at_drop,
        )
        self.plan_last = None if plan_last is None else list(plan_last)
        self.kv_pos = kv_pos if kv_pos is not None else [list(range(f, f + L)) for f in self.firsts]
        assert all(len(k) == sum(self.recv) + L for k in self.kv_pos)

    @staticmethod
    def pairs(K, pairs, batch):
        """devices 2c / 2c+1 of a 1 x 2n mesh split the window in halves; the even chip sends its K/V to the odd one.
        The even chip's own receive slots stay zero and masked off, so every chip runs the same program."""
        L = K // 2
        nch = len(range(0, L, batch))
        chunks = [min(a + batch, L) - a for a in range(0, L, batch)]
        firsts = [0 if d % 2 == 0 else L for d in range(2 * len(pairs))]
        kv_pos = [[None] * L + list(range(L)) if d % 2 == 0 else list(range(K)) for d in range(2 * len(pairs))]
        plan = [("send", s) for s, _ in pairs] + [("recv", r, list(range(nch))) for _, r in pairs]
        return MemLayout(L, firsts, chunks, kv_pos, plan)


class TtMemVision:
    """K-frame window, oldest first, on the pi0.5 SigLIP tower's block-sharded path. One chip: every frame local
    (layout=None, pairs=None). Otherwise each chip of the mesh runs layout.L frames and the temporal layers exchange
    K/V over sockets (MemLayout; pairs = [(sender socket, receiver socket)] is the chip-pair split)."""

    def __init__(self, tower, cfg, num_frames, device, batch=2, pairs=None, kv_bf8=None, layout=None):
        from models.experimental.pi0_7.full_variant.torch_pi07_full import temporal_embedding

        K = num_frames
        if layout is None:
            layout = MemLayout.pairs(K, pairs, batch) if pairs else MemLayout(K, [0])
        self.tower, self.cfg, self.K, self.device, self.lay = tower, cfg, num_frames, device, layout
        self._mc_own = {}  # _mcs for chunk sizes off the tower's grid
        self.gelu = (_GELU_PAST if layout.stop_at_drop else None) or sg._SIGLIP_GELU_ACT  # the 2-frame fc1's
        # past-frame chips: the matmuls at LoFi (2-frame QKV / fc1 96 -> 59 us, fc2 101 -> 85, O 36 -> 24);
        # PI07_MEM_LOFI_PAST=0 keeps the tower's fidelity
        mm_past = layout.stop_at_drop and os.environ.get("PI07_MEM_LOFI_PAST", "1") == "1"
        self._ck = (lambda d: _LOFI_PAST) if mm_past else (lambda d: d)  # noqa: E731  the 2-frame matmuls' config
        # past-frame chips: wider K blocks and 8-tile subblocks (bf16 DST): fc2 55.5 -> 48.2 us, fc1 66.5 -> 64.3 alone;
        # PI07_MEM_IBW sets the K block cap there (4 elsewhere)
        self.mm_past, self.ibw_max = mm_past, int(os.environ.get("PI07_MEM_IBW", "12")) if mm_past else 4
        # past-frame chips: fc1 writes bf8 (fc2 reads half the bytes: 90 -> 61 us); PI07_MEM_FC1_BF8=0 keeps bf16
        self.fc1_dt = ttnn.bfloat8_b if mm_past and os.environ.get("PI07_MEM_FC1_BF8", "1") == "1" else None
        # past-frame chips, plain layers: bf8 q / k / v and the SDPA at HiFi2 with bf16 DST (2 frames: 238 -> 125 us
        # alone); PI07_MEM_SDPA_PAST=0 keeps bf16 / HiFi4 / fp32 DST
        sdpa_past = layout.stop_at_drop and os.environ.get("PI07_MEM_SDPA_PAST", "1") == "1"
        self.qkv_dt = ttnn.bfloat8_b if sdpa_past else sg._SIGLIP_ACT_DTYPE
        self.sdpa_ck = _SDPA_PAST if sdpa_past else None
        # temporal layers too (q / o bf8 through mem_merge); PI07_MEM_TEMPORAL_BF8=0 keeps them bf16
        self.tq_dt = (
            ttnn.bfloat8_b
            if sdpa_past and os.environ.get("PI07_MEM_TEMPORAL_BF8", "1") == "1"
            else sg._SIGLIP_ACT_DTYPE
        )
        # chips holding the newest frame (row 0), plain layers: bf8 q / k / v and the SDPA at HiFi2 with bf16 DST,
        # through _block / _mlp here instead of the tower's forward_bs (row 0 41.2 -> 39.9 ms, actions PCC 0.99918 ->
        # 0.99931, one-chip MEM test 0.95383 -> 0.95339); PI07_MEM_NEW_BF8=0 keeps the tower's path.
        # PI07_MEM_NEW_TBF8=1 (opt-in): the temporal layers too (row 0 -0.2 ms more, but the MEM test 0.94568)
        self.own = not layout.stop_at_drop and os.environ.get("PI07_MEM_NEW_BF8", "1") == "1"
        if self.own:
            self.sdpa_ck, self.qkv_dt = _SDPA_PAST, ttnn.bfloat8_b
            if os.environ.get("PI07_MEM_NEW_TBF8") == "1":
                self.tq_dt = ttnn.bfloat8_b
        self.L = layout.L  # local frames per chip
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
        assert len(layout.firsts) == self.ndev and len(layout.kv_pos) == self.ndev
        rep = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(  # noqa: E731
            t, dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        # per device, stacked on dim 0 (mesh) or one copy (one chip)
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

        self.E = [self.per_dev([e_rows(f, a, b) for f in layout.firsts]) for a, b in self.chunks]
        # marker + pad keys / values, shared by every frame and head
        kx = torch.zeros(1, self.H, 32, self.dp)
        vx = torch.zeros(1, self.H, 32, self.dp)
        kx[..., 0, CONST_DIM] = KXV
        kx[..., 1:, CONST_DIM] = -30000.0
        vx[..., 0, MARKER_DIM] = 1
        # marker keys in the temporal q / k / v dtype (bf8 on past-frame chips: -85, -30000 and 1 survive)
        nks = {b - a for a, b in self.chunks}
        self.kx = {n: rep(kx.expand(n, -1, -1, -1).contiguous(), self.tq_dt) for n in nks}
        self.vx = {n: rep(vx.expand(n, -1, -1, -1).contiguous(), self.tq_dt) for n in nks}
        self.mu = float(torch.tensor(self.scale, dtype=torch.float32) * KXV)
        # temporal layers: q bias 1 in the constant dim of every head
        self.bqkv = {}
        for i in self.temporal:
            at_i = tower.blocks[i].attention
            bq = ttnn.get_device_tensors(at_i.bqkv)[0] if self.ndev > 1 else at_i.bqkv
            bias = ttnn.to_torch(bq).float().contiguous()
            bias.view(*bias.shape[:-1], 3, self.H, self.dp)[..., 0, :, CONST_DIM] = 1.0
            self.bqkv[i] = rep(bias, at_i.bqkv.dtype)
        # the K/V the merge reads (and the sockets carry): bf8 halves the chip-to-chip bytes
        self.kv_dt = (
            ttnn.bfloat8_b if (bool(layout.recv or layout.plan) if kv_bf8 is None else kv_bf8) else ttnn.bfloat16
        )
        # received K/V slots (zeros, and masked off, where a chip receives nothing)
        zs = [torch.zeros(n, self.H, P, self.dp) for n in layout.recv]
        self.kr, self.vr = [rep(z, self.kv_dt) for z in zs], [rep(z, self.kv_dt) for z in zs]
        self._rep, self.hslots = rep, None  # h slots: set up at the first temporal layer (plans are set late)
        self.valid = None
        self.set_frame_valid(torch.ones(K, dtype=torch.bool))

    def set_frame_valid(self, frame_valid):
        """frame_valid [K] bool (frame K-1 must be valid): tile j of the validity tensor is all 1.0 or 0.0."""
        fv = [1.0 if bool(x) else 0.0 for x in frame_valid]
        tiles = lambda v: torch.tensor(v)[:, None, None].expand(-1, 32, 32).permute(1, 0, 2).reshape(1, 1, 32, -1)
        per = [tiles([0.0 if p is None else fv[p] for p in pos]) for pos in self.lay.kv_pos]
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

    def _grid(self, b):
        return (12, 10) if b == 2 and GRID10 else sg._SIGLIP_BS_GRID

    def _mcs(self, b):
        """(hidden, qkv, attn, intermediate) block-sharded memory configs for b frames"""
        gx, gy = self._grid(b)
        if (gx, gy) == sg._SIGLIP_BS_GRID:
            return self.tower._get_bs_memcfgs(b, self.P)
        if b not in self._mc_own:
            grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
            h = -(-b * self.P // (32 * gy)) * 32  # the last core row holds the remainder
            mk = lambda n: ttnn.MemoryConfig(  # noqa: E731
                ttnn.TensorMemoryLayout.BLOCK_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(grid, [h, n // gx], ttnn.ShardOrientation.ROW_MAJOR),
            )
            self._mc_own[b] = (mk(self.W), mk(144 * 32), mk(48 * 32), mk(sg._SIGLIP_INTERMEDIATE_PADDED))
        return self._mc_own[b]

    def _pc(self, b, kt, nt, act=None):
        """block-sharded matmul config, b frames x kt -> nt tiles, on _grid(b)"""
        gx, gy = self._grid(b)
        mt = b * self.P // 32
        if (gx, gy) == sg._SIGLIP_BS_GRID:
            return sg._build_bs_matmul_pcfg(mt, kt, nt, gx, gy, activation=act, dst_budget=4)
        pm, pn, pk = -(-mt // gy), nt // gx, kt // gx
        ibw = min(pk, self.ibw_max)
        while pk % ibw:
            ibw -= 1
        dst = 8 if self.mm_past else 4  # bf16 DST holds 8 tiles
        sw = min(pn, dst)
        while pn % sw:
            sw -= 1
        sh = max(1, dst // sw)
        while pm % sh:
            sh -= 1
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(gx, gy),
            in0_block_w=ibw,
            out_subblock_h=sh,
            out_subblock_w=sw,
            per_core_M=pm,
            per_core_N=pn,
            transpose_mcast=False,
            fused_activation=act,
        )

    def _ln(self, blk, z, w, bias, b):
        gx, gy = self._grid(b)
        if (gx, gy) == sg._SIGLIP_BS_GRID:
            return blk._sharded_layer_norm_bs(z, w, bias, self._mcs(b)[0])
        bw = self.W // 32 // gx
        pc = ttnn.LayerNormShardedMultiCoreProgramConfig(
            compute_with_storage_grid_size=(gx, gy),
            subblock_w=bw,
            block_h=-(-b * self.P // 32 // gy),
            block_w=bw,
            inplace=False,
        )
        return ttnn.layer_norm(
            z,
            weight=w,
            bias=bias,
            epsilon=blk.config.layer_norm_eps,
            program_config=pc,
            memory_config=self._mcs(b)[0],
            compute_kernel_config=_LN2_CFG,
        )

    def _mlp(self, blk, h, b):
        mh, _, _, mi = self._mcs(b)
        if self._grid(b) == sg._SIGLIP_BS_GRID and not self.own:
            return blk.mlp.forward_bs(h, mh, mi)
        m, n = blk.mlp, sg._SIGLIP_INTERMEDIATE_PADDED_TILES
        x = ttnn.linear(
            h,
            m.fc1_weight,
            bias=m.fc1_bias,
            dtype=self.fc1_dt or sg._SIGLIP_ACT_DTYPE,
            memory_config=mi,
            compute_kernel_config=self._ck(m.compute_kernel_config),
            program_config=self._pc(b, self.W // 32, n, act=self.gelu),
        )
        y = ttnn.linear(
            x,
            m.fc2_weight,
            bias=m.fc2_bias,
            dtype=sg._SIGLIP_ACT_DTYPE,
            memory_config=mh,
            compute_kernel_config=self._ck(m.compute_kernel_config),
            program_config=self._pc(b, n, self.W // 32),
        )
        ttnn.deallocate(x)
        return y

    def _block(self, blk, z, b):
        mh, mq, ma, mi = self._mcs(b)
        if (self._grid(b) == sg._SIGLIP_BS_GRID and not self.own) or not sg._SIGLIP_QKV_IL:
            return blk.forward_bs(z, mh, mq, ma, mi, n_batch=b, n_seq=self.P, sdpa_chunks=_PLAIN_CHUNKS.get(b))
        # the tower's forward_bs (QKV to L1 interleaved) on _grid(b)
        at = blk.attention
        h = self._ln(blk, z, blk.ln1_weight, blk.ln1_bias, b)
        x = ttnn.linear(
            h,
            at.wqkv,
            bias=at.bqkv,
            dtype=self.qkv_dt,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            compute_kernel_config=self._ck(at.compute_kernel_config_hifi4),
            program_config=self._pc(b, self.W // 32, at._qkv_n_tiles),
        )
        ttnn.deallocate(h)
        x = ttnn.reshape(x, (b, 1, self.P, int(x.shape[-1])))
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            x, num_heads=self.H, num_kv_heads=self.H, transpose_k_heads=False, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        ttnn.deallocate(x)
        qc, kc = _PLAIN_CHUNKS.get(b) or sg.sdpa_prefill_chunk_sizes(self.P, self.P)
        o = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=False,
            scale=self.scale,
            program_config=ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=at.grid_size,
                q_chunk_size=qc,
                k_chunk_size=kc,
                exp_approx_mode=sg.get_sdpa_exp_approx_mode(self.P),
            ),
            compute_kernel_config=self.sdpa_ck or at.compute_kernel_config_sdpa,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        for t in (q, k, v):
            ttnn.deallocate(t)
        z = ttnn.add(z, self._oproj(blk, o, b), memory_config=mh)
        ttnn.deallocate(o)
        h = self._ln(blk, z, blk.ln2_weight, blk.ln2_bias, b)
        y = self._mlp(blk, h, b)
        ttnn.deallocate(h)
        out = ttnn.add(z, y, memory_config=mh)
        ttnn.deallocate(y)
        return out

    def _qkv(self, blk, z, b, i, keep_h=False):
        """-> q, k, v [b, H, P, dp] in DRAM; with keep_h also the layer norm output h, bf8 [b, 1, P, W] in DRAM"""
        at = blk.attention
        h = self._ln(blk, z, blk.ln1_weight, blk.ln1_bias, b)
        pc = self._pc(b, self.W // 32, at._qkv_n_tiles)
        x = ttnn.linear(
            h,
            at.wqkv,
            bias=self.bqkv[i],
            dtype=self.tq_dt,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            compute_kernel_config=self._ck(at.compute_kernel_config_hifi4),
            program_config=pc,
        )
        hk = None
        if keep_h:
            hk = ttnn.sharded_to_interleaved(h, ttnn.DRAM_MEMORY_CONFIG, output_dtype=self.kv_dt)
            hk = ttnn.reshape(hk, (b, 1, self.P, self.W))
        ttnn.deallocate(h)
        x = ttnn.reshape(x, (b, 1, self.P, int(x.shape[-1])))
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            x, num_heads=self.H, num_kv_heads=self.H, transpose_k_heads=False, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        ttnn.deallocate(x)
        return q, k, v, hk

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
            compute_kernel_config=(self.sdpa_ck if self.tq_dt == ttnn.bfloat8_b else None)
            or at.compute_kernel_config_sdpa,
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
        x = ttnn.experimental.nlp_concat_heads(o, memory_config=ttnn.L1_MEMORY_CONFIG)
        x = ttnn.reshape(x, (1, 1, b * self.P, int(x.shape[-1])))
        pc = self._pc(b, at._oproj_k_tiles, at._oproj_n_tiles)
        return ttnn.linear(
            x,
            at.wo,
            bias=at.bo,
            dtype=sg._SIGLIP_ACT_DTYPE,
            memory_config=mh,
            compute_kernel_config=self._ck(at.compute_kernel_config_hifi4),
            program_config=pc,
        )

    def _init_h(self):
        """receive slots for the plans' recv_h ops, and the K | V columns of the temporal layers' qkv weights / bias"""
        lay = self.lay
        self.hslots = {j for op in lay.plan + (lay.plan_last or []) if op[0] == "recv_h" for j in op[2]}
        self.hr = {j: self._rep(torch.zeros(lay.recv[j], 1, self.P, self.W), self.kv_dt) for j in self.hslots}
        self.wkv, self.bkv = {}, {}
        for i in self.temporal if self.hslots else ():
            at = self.tower.blocks[i].attention
            n = int(at.wqkv.shape[-1])
            self.wkv[i] = ttnn.slice(at.wqkv, [0, n // 3], [int(at.wqkv.shape[0]), n])
            b = self.bqkv[i]
            self.bkv[i] = ttnn.slice(b, [0] * (len(b.shape) - 1) + [n // 3], list(b.shape))

    def _send_h_only(self, blk, plan, zs):
        """the drop layer on a chip that stops there and only sends h: the layer norm, no q / k / v"""
        hs = []
        for c, (a, b) in enumerate(self.chunks):
            mh = self._mcs(b - a)[0]
            z = ttnn.add(zs[c], ttnn.to_memory_config(self.E[c], mh), memory_config=mh)  # MEM-EMB: in residual
            h = self._ln(blk, z, blk.ln1_weight, blk.ln1_bias, b - a)
            hk = ttnn.sharded_to_interleaved(h, ttnn.DRAM_MEMORY_CONFIG, output_dtype=self.kv_dt)
            hs.append(ttnn.reshape(hk, (b - a, 1, self.P, self.W)))
            for t in (z, h, zs[c]):
                ttnn.deallocate(t)
        for op in plan:
            for h in hs:
                ttnn.experimental.send_direct_async(h, op[1])
        for h in hs:
            ttnn.deallocate(h)
        return []

    def _temporal_layer(self, blk, i, zs):
        if self.hslots is None:
            self._init_h()
        last = i == self.drop
        plan = self.lay.plan_last if last and self.lay.plan_last is not None else self.lay.plan
        keep_h = any(op[0] == "send_h" for op in plan)
        if last and self.lay.stop_at_drop and all(op[0] == "send_h" for op in plan):
            return self._send_h_only(blk, plan, zs)
        qs, ks, vs, hs, os_ = [], [], [], [], []
        for c, (a, b) in enumerate(self.chunks):
            mh = self._mcs(b - a)[0]
            zs[c] = ttnn.add(zs[c], ttnn.to_memory_config(self.E[c], mh), memory_config=mh)  # MEM-EMB: in residual
            q, k, v, h = self._qkv(blk, zs[c], b - a, i, keep_h)
            qs.append(q)
            ks.append(k)
            vs.append(v)
            hs.append(h)
        if ks[0].dtype != self.kv_dt:  # the qkv output is already bf8 with the default SigLIP activations
            km = [ttnn.typecast(k, self.kv_dt, memory_config=ttnn.DRAM_MEMORY_CONFIG) for k in ks]
            vm = [ttnn.typecast(v, self.kv_dt, memory_config=ttnn.DRAM_MEMORY_CONFIG) for v in vs]
        else:
            km, vm = ks, vs
        # the K/V exchange (MemLayout.plan) before the local SDPA: a send blocks until the receiving chip runs its recv;
        # with the recvs after the SDPA the even chips of the chip-pair split waited out the odd chips' SDPA at the first
        # temporal layer and stayed that far behind until the gather at the end of the encoder (0.9 ms of row 0)
        for op in plan:
            if op[0] == "send":
                for c in range(len(self.chunks)):
                    ttnn.experimental.send_direct_async(km[c], op[1])
                    ttnn.experimental.send_direct_async(vm[c], op[1])
            elif op[0] == "send_h":
                for h in hs:
                    ttnn.experimental.send_direct_async(h, op[1])
            elif op[0] == "recv":
                for j in op[2]:
                    ttnn.experimental.recv_direct_async(self.kr[j], op[1])
                    ttnn.experimental.recv_direct_async(self.vr[j], op[1])
            else:
                for j in op[2]:
                    ttnn.experimental.recv_direct_async(self.hr[j], op[1])
        hs = [h for h in hs if h is not None]
        if last and self.lay.stop_at_drop:  # nothing reads these frames past the drop layer: their K/V are sent
            for t in qs + ks + vs + hs + (km + vm if km is not ks else []) + zs:
                ttnn.deallocate(t)
            return []
        at = blk.attention
        kvf = {  # K | V of the frames received as h
            j: ttnn.linear(
                self.hr[j],
                self.wkv[i],
                bias=self.bkv[i],
                dtype=self.kv_dt,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=_LOFI,  # past frames only (2 frames: 107 -> 64 us with the 12 x 10 grid)
                core_grid=ttnn.CoreGrid(y=10, x=12),
            )
            for j in sorted(self.hslots)
        }
        for c in range(len(self.chunks)):
            os_.append(self._sdpa(blk, qs[c], ks[c], vs[c]))
        frames = lambda xs: [(x, b) for x, (a, e) in zip(xs, self.chunks) for b in range(e - a)]  # noqa: E731
        kv = [
            (kvf[j], None, b) if j in kvf else (self.kr[j], self.vr[j], b)
            for j, n in enumerate(self.lay.recv)
            for b in range(n)
        ]
        kv += [(k, v, b) for (k, b), (v, _) in zip(frames(km), frames(vm))]
        qo = [(q, o, b) for (q, b), (o, _) in zip(frames(qs), frames(os_))]
        mem_merge(kv, qo, self.valid, scale=self.scale, mu=self.mu, marker_dim=MARKER_DIM)
        for t in qs + ks + vs + hs + list(kvf.values()) + (km + vm if km is not ks else []):
            ttnn.deallocate(t)
        for c, (a, b) in enumerate(self.chunks):
            mh, _, _, mi = self._mcs(b - a)
            z = ttnn.add(zs[c], self._oproj(blk, os_[c], b - a), memory_config=mh)
            ttnn.deallocate(os_[c])
            h = self._ln(blk, z, blk.ln2_weight, blk.ln2_bias, b - a)
            zs[c] = ttnn.add(z, self._mlp(blk, h, b - a), memory_config=mh)
        return zs

    # ------------------------------------------------------------------ forward
    def forward(self, px, upto=None):
        """px: [L, P, 608] host-unfolded patches of the local frames on device (TtPi07._pixels).
        -> [1, P, W] features of the newest local frame (frame K-1 on one chip / on the odd chip of a pair); None
        with layout.stop_at_drop.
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
            if i == self.drop and self.lay.stop_at_drop:  # the newest frame is another chip's
                for z in zs:
                    ttnn.deallocate(z)
                return None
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
