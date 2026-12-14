# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Walsh-Hadamard transform (WHT) of the MoE expert weights, for 2-bit block-float (BFP2) expert weights.

An orthonormal H (H @ H.T = I) leaves an expert's math unchanged while spreading its weights' outliers, so a coarse
block-float format loses less of them:

    gate / up (y = x @ W, W: [hidden, inter]):  W' = H.T @ W,  input x' = x @ H   (one rotation of the MoE input)
    down      (y = a @ W, W: [inter, hidden]):  W' = W @ H, b' = b @ H,  output y = y' @ H.T

The down rotation is on the output side because the MoE output is a linear (score-weighted) sum of the experts'
outputs: every expert's y' is rotated by the same H, so one H.T after the combine un-rotates them all. Both online
rotations therefore act on [tokens, hidden] tensors outside the expert kernels (MLP.__call__), and the expert kernels
are untouched.

BFP2_b (tt-metal DataFormat::Bfp2_b, blockfloat_common.cpp) stores a sign and 1 magnitude bit per value with one
8-bit exponent per 16 values along the tensor's last dim (a tile face row): every value of a block is 0 or +-2^e.
That set is a subset of what BFP4_b holds with the same block exponent, so BFP2-quantized weights packed as
ttnn.bfloat4_b are bit-exact BFP2 numerics on the device (ttnn has no bfloat2_b DataType yet). The quantization here
is done in the [K, N] layout of each weight; every later relayout of the expert weights (fused moe_gpt packing,
padding, sharding) moves whole 32-column tiles, so the device's 16-value blocks are exactly these blocks.

Environment:
    GPT_OSS_EXPERT_BFP2       unset/"0": off (BFP4 experts, as before). "rtn": round-to-nearest BFP2 (what the
                              host packer would produce). "opt": per block, the BFP2 exponent and ternary codes with the
                              least squared error (still exact BFP2; default when "1").
    GPT_OSS_EXPERT_WHT_BLOCK  Hadamard block size (power of 2 dividing hidden_size, or hidden_size for the full Paley
                              matrix). Default 16 when BFP2 is on; "0" disables the WHT.
    GPT_OSS_EXPERT_WHT_CACHE  "0": do not cache the transformed expert weights (saves ~190 GB of disk for 120b).
"""

import os

import torch

import ttnn

BFP2_MANTISSA_BITS = 1
BFP_BLOCK = 16


def expert_bfp2_mode():
    mode = os.getenv("GPT_OSS_EXPERT_BFP2", "0").strip().lower()
    if mode in ("", "0", "off", "false"):
        return None
    if mode in ("1", "on", "true"):
        return "opt"
    assert mode in ("rtn", "opt"), f"GPT_OSS_EXPERT_BFP2={mode!r}: expected rtn or opt"
    return mode


def expert_wht_block():
    default = "16" if expert_bfp2_mode() else "0"
    return int(os.getenv("GPT_OSS_EXPERT_WHT_BLOCK", default))


def expert_transform_enabled():
    return expert_bfp2_mode() is not None or expert_wht_block() > 0


def expert_transform_tag():
    """Cache-name suffix of the transformed expert weights ('' when the transform is off)."""
    if not expert_transform_enabled():
        return ""
    return f"_wht{expert_wht_block()}_bfp2{expert_bfp2_mode() or 'off'}"


def expert_transform_cache_enabled():
    return os.getenv("GPT_OSS_EXPERT_WHT_CACHE", "1") != "0"


# ---------------------------------------------------------------------------------------------------------------------
# Hadamard matrices
# ---------------------------------------------------------------------------------------------------------------------


def _sylvester(n):
    H = torch.ones(1, 1, dtype=torch.float64)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    assert H.shape[0] == n, f"{n} is not a power of 2"
    return H


def _paley1(n):
    """Paley construction I: a +-1 Hadamard matrix of order n = q + 1 for a prime q = 3 (mod 4) (2880 = 2879 + 1)."""
    q = n - 1
    assert q > 2 and q % 4 == 3 and all(q % p for p in range(2, int(q**0.5) + 1)), f"no Paley I Hadamard of order {n}"
    residues = {(i * i) % q for i in range(1, q)}
    chi = torch.tensor([0] + [1 if i in residues else -1 for i in range(1, q)], dtype=torch.float64)
    Q = chi[(torch.arange(q)[None, :] - torch.arange(q)[:, None]) % q]
    S = torch.zeros(n, n, dtype=torch.float64)
    S[0, 1:] = 1
    S[1:, 0] = -1
    S[1:, 1:] = Q
    return torch.eye(n, dtype=torch.float64) + S


def hadamard_rotation(n, block):
    """Orthonormal [n, n] block-diagonal Hadamard rotation (float64)."""
    assert n % block == 0, f"WHT block {block} does not divide {n}"
    Hb = _paley1(block) if block & (block - 1) else _sylvester(block)
    Hb = Hb / block**0.5
    return torch.block_diag(*([Hb] * (n // block)))


# ---------------------------------------------------------------------------------------------------------------------
# BFP2 quantization (values exactly representable in DataFormat::Bfp2_b; blocks of 16 along the last dim)
# ---------------------------------------------------------------------------------------------------------------------


def bfp_quantize_rtn(x, mant_bits=BFP2_MANTISSA_BITS, block=BFP_BLOCK):
    """The tt-metal host BFP*_b packer (convert_u32_to_bfp) as float math: shared exponent e = the block's largest
    exponent, values rounded to nearest-even on the grid 2^(e - mant_bits + 1) and saturated at (2^mant_bits - 1)
    steps. Bit-exact with the packer for bf16 inputs (the packer's pre-rounding truncation drops no bf16 bits)."""
    shape = x.shape
    xf = x.float().reshape(-1, block)
    _, E = torch.frexp(xf.abs().amax(-1, keepdim=True))  # amax = m * 2^E, m in [0.5, 1): block exponent E - 1
    unit = torch.ldexp(torch.ones_like(xf[:, :1]), E - 1 - (mant_bits - 1))
    qmax = (1 << mant_bits) - 1
    q = torch.clamp(torch.round(xf / unit), -qmax, qmax) * unit
    return q.reshape(shape)


def bfp2_quantize_opt(x, block=BFP_BLOCK, candidates=(0, 1, 2, 3)):
    """Least-squares BFP2: per block, the scale 2^(e_max - c) and ternary codes clamp(round(x / scale), -1, 1) with
    the smallest squared error. Every result is a BFP2_b block (its largest nonzero is the block exponent)."""
    shape = x.shape
    xf = x.float().reshape(-1, block)
    _, E = torch.frexp(xf.abs().amax(-1, keepdim=True))
    one = torch.ones_like(xf[:, :1])
    best = best_err = None
    for c in candidates:
        s = torch.ldexp(one, E - 1 - c)
        q = torch.clamp(torch.round(xf / s), -1, 1) * s
        err = ((q - xf) ** 2).sum(-1, keepdim=True)
        if best is None:
            best, best_err = q, err
        else:
            better = err < best_err
            best = torch.where(better, q, best)
            best_err = torch.where(better, err, best_err)
    return best.reshape(shape)


def bfp2_quantize(x, mode):
    return bfp_quantize_rtn(x) if mode == "rtn" else bfp2_quantize_opt(x)


# ---------------------------------------------------------------------------------------------------------------------
# State-dict transform and the online rotations
# ---------------------------------------------------------------------------------------------------------------------


def _chunked(fn, t, chunk=16):
    return torch.cat([fn(t[i : i + chunk]) for i in range(0, t.shape[0], chunk)], dim=0)


def _rotate_rows(w, Hb):
    """H.T @ w for H = block_diag(Hb, ...): rotates dim -2 block by block."""
    *lead, K, N = w.shape
    b = Hb.shape[0]
    return torch.einsum("ji,...gjn->...gin", Hb, w.reshape(*lead, K // b, b, N)).reshape(w.shape)


def _rotate_cols(w, Hb):
    """w @ H for H = block_diag(Hb, ...): rotates dim -1 block by block."""
    *lead, N = w.shape
    b = Hb.shape[0]
    return torch.matmul(w.reshape(*lead, N // b, b), Hb).reshape(w.shape)


def transform_expert_state_dict(experts_state_dict, hidden_size, block, bfp2_mode):
    """Rotate (block > 0) and BFP2-quantize (bfp2_mode) the HF expert weights of one layer.

    gate_up_proj [E, hidden, 2 * inter] (gate / up columns interleaved) -> H.T @ W; down_proj [E, inter, hidden] ->
    W @ H; down_proj_bias [E, hidden] -> b @ H. Quantization is per 16 consecutive output columns of each of the
    w1 (gate), w3 (up) and w2 (down) matrices, i.e. the device's BFP blocks. Biases are not quantized here."""
    Hb = hadamard_rotation(block, block).float() if block > 0 else None  # one diagonal block of H
    H = hadamard_rotation(hidden_size, block).float() if block > 0 else None
    out = dict(experts_state_dict)
    gu = experts_state_dict["gate_up_proj"]
    dn = experts_state_dict["down_proj"]
    dtype = gu.dtype

    def gate_up_fn(w):
        w = w.float()
        if Hb is not None:
            w = _rotate_rows(w, Hb)
        if bfp2_mode:
            w1 = bfp2_quantize(w[..., ::2].contiguous(), bfp2_mode)
            w3 = bfp2_quantize(w[..., 1::2].contiguous(), bfp2_mode)
            w = torch.stack([w1, w3], dim=-1).reshape(w.shape)
        return w

    def down_fn(w):
        w = w.float()
        if Hb is not None:
            w = _rotate_cols(w, Hb)
        if bfp2_mode:
            w = bfp2_quantize(w, bfp2_mode)
        return w

    # BFP2 values are +-2^e, exact in bf16, so casting back to the checkpoint dtype is lossless.
    out["gate_up_proj"] = _chunked(gate_up_fn, gu).to(dtype)
    out["down_proj"] = _chunked(down_fn, dn).to(dtype)
    if H is not None and "down_proj_bias" in experts_state_dict:
        b = experts_state_dict["down_proj_bias"]
        out["down_proj_bias"] = torch.matmul(b.float(), H).to(b.dtype)
    return out


class ExpertRotation:
    """The online rotations of a WHT'd MoE: rotate_input (x @ H) before the experts, unrotate_output (y @ H.T) after.

    H is held on every device as a dense [hidden, hidden] bf16 matrix (block-diagonal; a block-16 Sylvester H has
    entries +-1/4, exact in bf16)."""

    def __init__(self, mesh_device, hidden_size, block):
        H = hadamard_rotation(hidden_size, block).float()
        self.symmetric = torch.equal(H, H.T)

        def to_device(m):
            return ttnn.from_torch(
                m,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )

        self.H = to_device(H)
        self.Ht = self.H if self.symmetric else to_device(H.T.contiguous())
        self.compute_kernel_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

    def _apply(self, x, M):
        shape = tuple(x.shape)
        tokens = 1
        for d in shape[:-1]:
            tokens *= d
        x4 = x if len(shape) == 4 and shape[0] == 1 and shape[1] == 1 else ttnn.reshape(x, (1, 1, tokens, shape[-1]))
        if x4.layout != ttnn.TILE_LAYOUT:
            x4 = ttnn.to_layout(x4, ttnn.TILE_LAYOUT)
        mem = x.memory_config()
        if mem.is_sharded():
            mem = ttnn.L1_MEMORY_CONFIG if mem.buffer_type == ttnn.BufferType.L1 else ttnn.DRAM_MEMORY_CONFIG
        y = ttnn.matmul(
            x4,
            M,
            dtype=x.dtype if x.dtype in (ttnn.bfloat16, ttnn.bfloat8_b) else ttnn.bfloat16,
            memory_config=mem,
            compute_kernel_config=self.compute_kernel_config,
        )
        if tuple(y.shape) != shape:
            y = ttnn.reshape(y, shape)
        return y

    def rotate_input(self, x):
        return self._apply(x, self.H)

    def unrotate_output(self, y):
        return self._apply(y, self.Ht)
