# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Device primitives and helpers for Cohere Transcribe 2.0 on Tenstorrent Blackhole (ttnn)."""
import torch
import ttnn

F32 = ttnn.float32
BF16 = ttnn.bfloat16
BFP8 = ttnn.bfloat8_b
TILE = 32


def round_up(n, m=TILE):
    return -(-n // m) * m


def rope_tables_llama(T, head_dim, theta):
    """Interleaved cos/sin tables [T, head_dim] matching ttnn.experimental.rotary_embedding_llama."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = torch.arange(T, dtype=torch.float32)[:, None] * inv_freq[None, :]
    cos = freqs.cos().repeat_interleave(2, dim=-1)
    sin = freqs.sin().repeat_interleave(2, dim=-1)
    return cos, sin


def interleave_perm(hd):
    """Permutation mapping split-half [0..hd/2-1, hd/2..hd-1] -> interleaved [0, hd/2, 1, hd/2+1, ...]."""
    h = hd // 2
    p = torch.empty(hd, dtype=torch.long)
    p[0::2] = torch.arange(h)
    p[1::2] = torch.arange(h, hd)
    return p


def perm_heads_weight(w, heads, hd):
    """Permute output rows of [heads*hd, in] from split-half to interleaved per head."""
    perm = interleave_perm(hd)
    return w.reshape(heads, hd, -1)[:, perm, :].reshape(heads * hd, -1)


def get_trans_mat():
    """32x32 adjacent-pair rotation matrix for ttnn.experimental.rotary_embedding_llama."""
    m = torch.zeros(1, 1, 32, 32)
    m[..., torch.arange(0, 32, 2), torch.arange(1, 32, 2)] = 1.0
    m[..., torch.arange(1, 32, 2), torch.arange(0, 32, 2)] = -1.0
    return m


class Chip:
    """Thin wrapper around a 1x1 ttnn submesh for uploading/downloading tensors."""

    def __init__(self, mesh, index):
        self.mesh = mesh
        self.index = index
        grid = mesh.compute_with_storage_grid_size()
        self.grid = grid
        self.core_grid = ttnn.CoreGrid(y=grid.y, x=grid.x)
        self.cc_mm = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )
        self.cc_enc_mm = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.cc_enc_hifi2 = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.cc_norm = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.cc_sdpa = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )

    def put(self, t, dtype=BF16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG):
        t = t.contiguous()
        if dtype in (F32, BF16, BFP8):
            t = t.float()
        return ttnn.from_torch(t, dtype=dtype, layout=layout, device=self.mesh, memory_config=memory_config)

    def get(self, t):
        return ttnn.to_torch(t).float()
