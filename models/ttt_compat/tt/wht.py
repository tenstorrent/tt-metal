# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Walsh-Hadamard transform (WHT) of the dense MLP weights, to cut the error of block-float (BFP4_b) weights.

An orthonormal H (H @ H.T = I) leaves the MLP's math unchanged while spreading the weights' outliers over each block,
so a coarse block-float format loses less of them. With y = (silu(x @ W1) * (x @ W3)) @ W2 (weights stored [in, out]):

    w1 / w3 (W: [dim, hidden_dim]):  W' = H.T @ W,  input x' = x @ H      (one rotation of the MLP input)
    w2      (W: [hidden_dim, dim]):  W' = W @ H,    output y' = y @ H     -> y = y' @ H.T (one rotation of the output)

The w2 rotation acts on the output side because the silu(.) * (.) between the matmuls blocks any rotation of the
hidden_dim activations. Both online rotations act on [tokens, dim] tensors and commute with the multi-device
all-reduce of the w2 output (it is a sum, and the rotation is linear), so they sit outside the sharded matmuls.

H = block_diag(H_b, ...) with a Sylvester H_b of order `block` (a power of 2 dividing dim). A block of 16 matches the 16
values that share an exponent in BFP4_b. H_b has entries +-1/sqrt(block); for block 16 (+-1/4) H is exact in bfloat4_b.

Only the weights are transformed; their BFP4 quantization stays with ttnn's host packer (ttnn.as_tensor).

Environment:
    TTT_MLP_WHT_BLOCK   Hadamard block size (power of 2 dividing dim). Unset or "0": off.
"""

import os

import torch

import ttnn


def mlp_wht_block():
    return int(os.getenv("TTT_MLP_WHT_BLOCK", "0"))


def mlp_wht_cache_tag():
    """Weight-cache-name suffix of the transformed MLP weights ('' when the WHT is off)."""
    block = mlp_wht_block()
    return f".wht{block}" if block > 0 else ""


def hadamard_block(block):
    """Orthonormal Sylvester Hadamard matrix of order `block` (float64)."""
    assert block > 0 and block & (block - 1) == 0, f"WHT block {block} is not a power of 2"
    H = torch.ones(1, 1, dtype=torch.float64)
    while H.shape[0] < block:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / block**0.5


def hadamard_rotation(n, block):
    """Orthonormal [n, n] block-diagonal Hadamard rotation (float64). Symmetric, so H.T == H."""
    assert n % block == 0, f"WHT block {block} does not divide {n}"
    return torch.block_diag(*([hadamard_block(block)] * (n // block)))


def rotate_rows(w, block):
    """H.T @ w for H = block_diag(H_b, ...): rotates dim -2 of w block by block."""
    Hb = hadamard_block(block).float()
    *lead, K, N = w.shape
    assert K % block == 0, f"WHT block {block} does not divide {K}"
    return torch.einsum("ji,...gjn->...gin", Hb, w.float().reshape(*lead, K // block, block, N)).reshape(w.shape)


def rotate_cols(w, block):
    """w @ H for H = block_diag(H_b, ...): rotates dim -1 of w block by block."""
    Hb = hadamard_block(block).float()
    *lead, N = w.shape
    assert N % block == 0, f"WHT block {block} does not divide {N}"
    return torch.matmul(w.float().reshape(*lead, N // block, block), Hb).reshape(w.shape)


def transform_mlp_weight(name, w, block):
    """Rotate one MLP weight stored [in, out] (name: "w1", "w2" or "w3"); w1/w3: H.T @ W, w2: W @ H."""
    if name in ("w1", "w3"):
        return rotate_rows(w, block).to(w.dtype)
    assert name == "w2", name
    return rotate_cols(w, block).to(w.dtype)


class MLPRotation:
    """The online rotations of a WHT'd MLP: rotate_input (x @ H) before w1/w3, unrotate_output (y' @ H.T) after w2.

    H is held on every device as a dense [dim, dim] block-diagonal matrix in bfloat4_b (a +-1/sqrt(block) matrix is
    exact in it when sqrt(block) is a power of 2, otherwise bfloat8_b is used). H is symmetric, so one copy serves both.
    """

    ROWS_PER_CHUNK = 1024

    def __init__(self, mesh_device, dim, block):
        H = hadamard_rotation(dim, block).float()
        assert torch.equal(H, H.T)
        exact_in_bfp4 = int(block**0.5) ** 2 == block  # entries +-2^-k share one magnitude
        self.H = ttnn.from_torch(
            H,
            dtype=ttnn.bfloat4_b if exact_in_bfp4 else ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        self.compute_kernel_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

    def _apply(self, x, dtype):
        mem = x.memory_config()
        x_in = ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG) if mem.is_sharded() else x
        # Long prefills: the default matmul config for one [rows, dim] x [dim, dim] product overflows L1 (32K rows
        # on N150), so fold the rows into a batch of ROWS_PER_CHUNK-row matmuls against the same H.
        shape = x_in.shape
        rows = shape[-2] * shape[-3] * shape[-4] if len(shape) == 4 else shape[-2]
        chunked = rows > self.ROWS_PER_CHUNK and rows % self.ROWS_PER_CHUNK == 0
        mm_in = ttnn.reshape(x_in, [1, rows // self.ROWS_PER_CHUNK, self.ROWS_PER_CHUNK, shape[-1]]) if chunked else x_in
        y = ttnn.matmul(
            mm_in,
            self.H,
            dtype=dtype,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_kernel_config,
        )
        if chunked:
            y = ttnn.reshape(y, shape)
        if x_in is not x:
            ttnn.deallocate(x_in)
        if mem.is_sharded():
            y = ttnn.to_memory_config(y, mem)
        return y

    def rotate_input(self, x):
        return self._apply(x, ttnn.bfloat16)  # feeds w1/w3: keep the rotated activations in bf16

    def unrotate_output(self, y):
        # The MLP's output dtype is the caller's contract (e.g. bfloat8_b from the prefill minimal matmul), so keep it.
        return self._apply(y, y.dtype)
