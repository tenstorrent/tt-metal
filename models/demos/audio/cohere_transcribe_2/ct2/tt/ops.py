# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Device primitives for Cohere Transcribe 2 Nano on a Blackhole chip (ttnn).

Uses native bfloat16 activations, bfloat8_b / bfloat16 weights, HiFi2/LoFi + fp32_dest_acc_en + packer_l1_acc,
L1 SRAM intermediates, fused TT-NN operations, and Llama-interleaved weight permutation.
"""
import torch
import ttnn

F32 = ttnn.float32
BF16 = ttnn.bfloat16
BFP8 = ttnn.bfloat8_b
DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG
TILE = 32


def round_up(n, m=TILE):
    return -(-n // m) * m


def interleaved_perm_indices(hd):
    """Permutation mapping HF rotate_half layout [0..h-1, h..2h-1] -> Llama interleaved [0, h, 1, h+1, ...]."""
    h = hd // 2
    idx = torch.empty(hd, dtype=torch.long)
    idx[0::2] = torch.arange(h)
    idx[1::2] = torch.arange(h, hd)
    return idx


def to_interleaved_rows(w, heads, hd):
    """Permute output rows of a projection weight [heads*hd, in] to Llama interleaved RoPE order per head."""
    idx = interleaved_perm_indices(hd)
    return w.reshape(heads, hd, -1)[:, idx, :].reshape(heads * hd, -1).contiguous()


def to_interleaved_vec(v):
    """Permute a 1D per-head vector [hd] (e.g. q_norm / k_norm weight) to Llama interleaved RoPE order."""
    return v[interleaved_perm_indices(v.shape[-1])].contiguous()


def make_llama_rope_tables(T, head_dim, theta):
    """Interleaved cos/sin tables [T, head_dim] matching rotary_embedding_llama."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = torch.arange(T, dtype=torch.float32)[:, None] * inv_freq[None, :]
    emb = freqs.repeat_interleave(2, dim=-1)
    return emb.cos(), emb.sin()


def make_llama_trans_mat():
    """[1, 1, 32, 32] transformation matrix for rotary_embedding_llama."""
    tm = torch.zeros(1, 1, 32, 32, dtype=torch.float32)
    for i in range(0, 32, 2):
        tm[0, 0, i, i + 1] = 1.0
        tm[0, 0, i + 1, i] = -1.0
    return tm


class Chip:
    """One Blackhole chip (1x1 mesh) with fast bfloat16/bfloat8_b primitives."""

    def __init__(self, mesh, index, weight_dtype=BFP8):
        self.mesh = mesh
        self.index = index
        self.weight_dtype = weight_dtype
        self.grid = mesh.compute_with_storage_grid_size()
        self.cc = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.cc_lofi = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.cc_lofi_bf16 = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=True,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )
        self.cc_hifi2_bf16 = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )
        self.cc_norm = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

    def put(self, t, dtype=BF16, layout=ttnn.TILE_LAYOUT, memory_config=DRAM):
        t = t.contiguous()
        if dtype == F32:
            t = t.float()
        elif dtype in (BF16, BFP8):
            t = t.bfloat16()
        return ttnn.from_torch(t, dtype=dtype, layout=layout, device=self.mesh, memory_config=memory_config)

    def put_w(self, t, dtype=None):
        return self.put(t, dtype=self.weight_dtype if dtype is None else dtype, layout=ttnn.TILE_LAYOUT)

    def get(self, t):
        return ttnn.to_torch(t).float()

    def linear(self, x, w, b=None, activation=None, memory_config=None, program_config=None, dtype=BF16, cc=None):
        kwargs = {
            "compute_kernel_config": self.cc if cc is None else cc,
            "dtype": dtype,
        }
        if b is not None:
            kwargs["bias"] = b
        if activation is not None:
            kwargs["activation"] = activation
        if memory_config is not None:
            kwargs["memory_config"] = memory_config
        if program_config is not None:
            kwargs["program_config"] = program_config
        return ttnn.linear(x, w, **kwargs)

    def rmsnorm(self, x, w, eps, memory_config=None):
        kwargs = {"epsilon": eps, "weight": w, "compute_kernel_config": self.cc_norm}
        if memory_config is not None:
            kwargs["memory_config"] = memory_config
        return ttnn.rms_norm(x, **kwargs)

    def silu(self, x, memory_config=None):
        return ttnn.silu(x) if memory_config is None else ttnn.silu(x, memory_config=memory_config)

    def glu(self, x, memory_config=None):
        return ttnn.glu(x, dim=-1) if memory_config is None else ttnn.glu(x, dim=-1, memory_config=memory_config)
