# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Device primitives and 1x2 SPMD mesh helpers for Cohere Transcribe 2 on Blackhole."""
import torch
import ttnn

F32 = ttnn.float32
BF16 = ttnn.bfloat16
BFP8 = ttnn.bfloat8_b
BFP4 = ttnn.bfloat4_b
TILE = 32


def round_up(n, m=TILE):
    return -(-n // m) * m


def interleave_half_perm(heads, hd):
    """Permute [0..h-1, h..2h-1] -> [0, h, 1, h+1, ...] per head so HF rotate_half RoPE
    becomes bit-equivalent to Llama interleaved RoPE (compatible with rotary_embedding_llama
    for any tile-aligned head_dim, including head_dim=160 and head_dim=128)."""
    h = hd // 2
    p = []
    for i in range(h):
        p.extend([i, i + h])
    p = torch.tensor(p, dtype=torch.long)
    full = torch.cat([p + k * hd for k in range(heads)])
    return p, full


def llama_rope_tables(T, hd, theta):
    """Precomputed cos/sin tables [T, hd] in Llama interleaved pair order."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float) / hd))
    freqs = torch.arange(T, dtype=torch.float)[:, None] * inv_freq[None, :]
    emb = freqs.repeat_interleave(2, dim=-1)
    return emb.cos(), emb.sin()


def get_trans_mat():
    """32x32 transformation matrix mapping [x0, x1, ...] -> [-x1, x0, ...] on right-multiply."""
    m = torch.zeros(1, 1, 32, 32)
    for i in range(0, 32, 2):
        m[0, 0, i, i + 1] = 1.0
        m[0, 0, i + 1, i] = -1.0
    return m


def prepare_swiglu_weight(wg, wu, bg=None, bu=None):
    """Tile-pair interleave gate and up projection weights/biases for minimal_matmul_split(fuse_swiglu=True).
    wg, wu: [K, ff] (transposed linear weights); bg, bu: [1, ff] or None."""
    K, ff = wg.shape
    nt = ff // 32
    w = torch.stack([wg.reshape(K, nt, 32), wu.reshape(K, nt, 32)], dim=2).reshape(K, 2 * ff).contiguous()
    b = None
    if bg is not None and bu is not None:
        b = torch.stack([bg.reshape(1, nt, 32), bu.reshape(1, nt, 32)], dim=2).reshape(1, 1, 1, 2 * ff).contiguous()
    return w, b


def make_core_range_set(n_cores, grid):
    """Build a CoreRangeSet of exactly `n_cores` cores in row-major order inside `grid`."""
    gx, gy = grid.x, grid.y
    assert n_cores <= gx * gy, f"requested {n_cores} cores > grid {gx}x{gy}"
    full_rows = n_cores // gx
    rem = n_cores % gx
    ranges = set()
    if full_rows > 0:
        ranges.add(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, full_rows - 1)))
    if rem > 0:
        ranges.add(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem - 1, full_rows)))
    return ttnn.CoreRangeSet(ranges)


class MeshCtx:
    """Shared device context for 1x2 SPMD (or 1x1) execution."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.num_devices = mesh.get_num_devices()
        self.grid = mesh.compute_with_storage_grid_size()
        self.rep = ttnn.ReplicateTensorToMesh(mesh) if self.num_devices > 1 else None
        self.shard0 = ttnn.ShardTensorToMesh(mesh, dim=0) if self.num_devices > 1 else None

        # Compute kernel configs tuned for Blackhole
        self.cc_lofi = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True,
            fp32_dest_acc_en=False, packer_l1_acc=True)
        self.cc_hifi2 = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
            fp32_dest_acc_en=False, packer_l1_acc=True)
        self.cc_sdpa_enc = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True,
            fp32_dest_acc_en=False, packer_l1_acc=False)
        self.cc_sdpa_dec = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
            fp32_dest_acc_en=False, packer_l1_acc=False)
        self.cc_norm = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=False)

        # Fixed MinimalMatmul configs (subsampler pointwise convs, decoder, and fallbacks when no per-bucket
        # config is passed; the encoder's per-bucket configs come from enc_mm_cfgs below)
        self.mm_cfg_enc = ttnn.MinimalMatmulConfig(
            M_block_size=14, K_block_size=10, N_block_size=8,
            subblock_h=2, subblock_w=4,
            compute_with_storage_grid_size=self.grid,
        )
        self.mm_cfg_enc_qkv = ttnn.MinimalMatmulConfig(
            M_block_size=14, K_block_size=10, N_block_size=4,
            subblock_h=2, subblock_w=4,
            compute_with_storage_grid_size=self.grid,
        )
        self.mm_cfg_enc_n4 = ttnn.MinimalMatmulConfig(
            M_block_size=14, K_block_size=10, N_block_size=4,
            subblock_h=2, subblock_w=4,
            compute_with_storage_grid_size=self.grid,
        )
        self.mm_cfg_enc_pw2 = ttnn.MinimalMatmulConfig(
            M_block_size=14, K_block_size=20, N_block_size=4,
            subblock_h=2, subblock_w=4,
            compute_with_storage_grid_size=self.grid,
        )
        self.mm_cfg_sub_pw = ttnn.MinimalMatmulConfig(
            M_block_size=16, K_block_size=8, N_block_size=1,
            subblock_h=8, subblock_w=1,
            compute_with_storage_grid_size=self.grid,
        )
        self.mm_cfg_enc_swiglu = ttnn.MinimalMatmulConfig(
            M_block_size=14, K_block_size=8, N_block_size=8,
            subblock_h=2, subblock_w=4,
            compute_with_storage_grid_size=self.grid,
        )
        self.mm_cfg_enc_down = ttnn.MinimalMatmulConfig(
            M_block_size=14, K_block_size=20, N_block_size=4,
            subblock_h=1, subblock_w=4,
            compute_with_storage_grid_size=self.grid,
        )
        self.mm_cfg_dec = ttnn.MinimalMatmulConfig(
            M_block_size=2, K_block_size=8, N_block_size=4,
            subblock_h=2, subblock_w=4,
            compute_with_storage_grid_size=self.grid,
        )
        self.mm_cfg_dec_swiglu = ttnn.MinimalMatmulConfig(
            M_block_size=2, K_block_size=8, N_block_size=8,
            subblock_h=1, subblock_w=8,
            compute_with_storage_grid_size=self.grid,
        )
        self.mm_cfg_dec_lm = ttnn.MinimalMatmulConfig(
            M_block_size=2, K_block_size=8, N_block_size=8,
            subblock_h=1, subblock_w=8,
            compute_with_storage_grid_size=self.grid,
        )

    def enc_mm_cfgs(self, Ht, big=True):
        """Per-bucket MinimalMatmulConfigs (tuned for B_enc=55 on 11x10 grid + DIRECT_DST REUSE_IN1 pw1)."""
        sh = 2 if (Ht % 2 == 0) else 1
        sw8 = 4 if sh == 2 else 8
        m_qkv = ((5 * Ht + 1) // 2) if big else Ht
        sh_qkv = 2 if (m_qkv % 2 == 0 and (not big or (5 * Ht) % 2 == 0)) else 1
        # DIRECT_DST + REUSE_IN1_ACROSS_M with double-buffered in0 for big pw1 (K=40, N_blocks=1)
        pw1_m_map = {7: 7, 10: 10, 11: 11, 12: 10, 13: 5, 14: 7}
        if big and Ht in pw1_m_map:
            pw1_cfg = ttnn.MinimalMatmulConfig(
                M_block_size=pw1_m_map[Ht], K_block_size=40, N_block_size=8,
                subblock_h=1, subblock_w=8, compute_with_storage_grid_size=self.grid)
        else:
            pw1_cfg = ttnn.MinimalMatmulConfig(
                M_block_size=Ht, K_block_size=10, N_block_size=8,
                subblock_h=sh, subblock_w=sw8, compute_with_storage_grid_size=self.grid)
        return {
            "enc": ttnn.MinimalMatmulConfig(
                M_block_size=Ht, K_block_size=10, N_block_size=8,
                subblock_h=sh, subblock_w=sw8, compute_with_storage_grid_size=self.grid),
            "pw1": pw1_cfg,
            "lin": ttnn.MinimalMatmulConfig(
                M_block_size=Ht, K_block_size=16, N_block_size=4,
                subblock_h=sh, subblock_w=4, compute_with_storage_grid_size=self.grid),
            "ckv": ttnn.MinimalMatmulConfig(
                M_block_size=Ht, K_block_size=16, N_block_size=8,
                subblock_h=sh, subblock_w=sw8, compute_with_storage_grid_size=self.grid),
            "qkv": ttnn.MinimalMatmulConfig(
                M_block_size=m_qkv, K_block_size=10, N_block_size=4,
                subblock_h=sh_qkv, subblock_w=4, compute_with_storage_grid_size=self.grid),
            "n4": ttnn.MinimalMatmulConfig(
                M_block_size=Ht, K_block_size=10, N_block_size=4,
                subblock_h=sh, subblock_w=4, compute_with_storage_grid_size=self.grid),
            "pw2": ttnn.MinimalMatmulConfig(
                M_block_size=Ht, K_block_size=20, N_block_size=4,
                subblock_h=sh, subblock_w=4, compute_with_storage_grid_size=self.grid),
            "swiglu": ttnn.MinimalMatmulConfig(
                M_block_size=Ht, K_block_size=8, N_block_size=8,
                subblock_h=1, subblock_w=8, compute_with_storage_grid_size=self.grid),
            "down": ttnn.MinimalMatmulConfig(
                M_block_size=Ht, K_block_size=20, N_block_size=4,
                subblock_h=1, subblock_w=4, compute_with_storage_grid_size=self.grid),
        }

    def put_rep(self, t, dtype=BF16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, on_device=True):
        t = t.contiguous()
        if dtype == BF16:
            t = t.bfloat16()
        elif dtype == F32:
            t = t.float()
        kw = {"dtype": dtype, "layout": layout}
        if self.rep is not None:
            kw["mesh_mapper"] = self.rep
        if on_device:
            kw["device"] = self.mesh
            kw["memory_config"] = memory_config
        return ttnn.from_torch(t, **kw)

    def put_shard(self, t, dtype=BF16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG):
        t = t.contiguous()
        if dtype == BF16:
            t = t.bfloat16()
        elif dtype == F32:
            t = t.float()
        kw = {"dtype": dtype, "layout": layout, "device": self.mesh, "memory_config": memory_config}
        if self.shard0 is not None:
            kw["mesh_mapper"] = self.shard0
        return ttnn.from_torch(t, **kw)

    def make_host_shard(self, t, dtype=BF16, layout=ttnn.ROW_MAJOR_LAYOUT):
        t = t.contiguous()
        if dtype == BF16:
            t = t.bfloat16()
        elif dtype == F32:
            t = t.float()
        kw = {"dtype": dtype, "layout": layout}
        if self.shard0 is not None:
            kw["mesh_mapper"] = self.shard0
        return ttnn.from_torch(t, **kw)

    def get_shards(self, t):
        if self.num_devices == 1:
            return [ttnn.to_torch(t)]
        return [ttnn.to_torch(s) for s in ttnn.get_device_tensors(t)]

    def rmsnorm(self, x, w, eps, memory_config=None):
        kw = {"epsilon": eps, "weight": w, "compute_kernel_config": self.cc_norm}
        if memory_config is not None:
            kw["memory_config"] = memory_config
        return ttnn.rms_norm(x, **kw)

    def mm(self, x, w, b=None, dtype=BF16, cfg=None, cc=None, memory_config=None, fused_activation=None, residual=None):
        kw = {"compute_kernel_config": cc or self.cc_lofi, "dtype": dtype}
        if b is not None:
            kw["bias_tensor"] = b
        if cfg is not None:
            kw["config"] = cfg
        if memory_config is not None:
            kw["memory_config"] = memory_config
        if fused_activation is not None:
            kw["fused_activation"] = fused_activation
        if residual is not None:
            kw["residual_tensor"] = residual
        return ttnn.experimental.minimal_matmul(x, w, **kw)

    def mm_swiglu(self, x, w, b=None, dtype=BFP8, cfg=None, cc=None, memory_config=None):
        kw = {"chunks": 1, "compute_kernel_config": cc or self.cc_lofi, "dtype": dtype, "fuse_swiglu": True}
        if b is not None:
            kw["bias_tensor"] = b
        if cfg is not None:
            kw["config"] = cfg
        if memory_config is not None:
            kw["memory_config"] = memory_config
        return ttnn.experimental.minimal_matmul_split(x, w, **kw)[0]

    def mm_split(self, x, w, chunks=2, dim=-1, b=None, dtype=BF16, cfg=None, cc=None, memory_config=None):
        kw = {"chunks": chunks, "dim": dim, "compute_kernel_config": cc or self.cc_lofi, "dtype": dtype}
        if b is not None:
            kw["bias_tensor"] = b
        if cfg is not None:
            kw["config"] = cfg
        if memory_config is not None:
            kw["memory_config"] = memory_config
        return ttnn.experimental.minimal_matmul_split(x, w, **kw)

    def mm_res_rmsnorm(self, x, w, b=None, residual=None, norm_w=None, eps=1e-5, dtype=BF16, norm_dtype=BFP8, cfg=None, cc=None):
        kw = {
            "chunks": 1,
            "dim": -1,
            "compute_kernel_config": cc or self.cc_lofi,
            "dtype": dtype,
            "norm_weight": norm_w,
            "norm_eps": eps,
            "norm_output_dtype": norm_dtype,
        }
        if b is not None:
            kw["bias_tensor"] = b
        if residual is not None:
            kw["residual_tensor"] = residual
        if cfg is not None:
            kw["config"] = cfg
        return ttnn.experimental.minimal_matmul_split(x, w, **kw)
