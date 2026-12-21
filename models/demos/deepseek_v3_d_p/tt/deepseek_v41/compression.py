# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Local Flash compression and index projection, including the terminal KV head."""

import ttnn

from .norm import TtLocalRmsNorm


def _pool(values, gates):
    # Serving starts are multiples of 32, ends multiples of 64 and every
    # device owns 160 consecutive rows. A pair never crosses a boundary.
    def pairs(t):
        packed = ttnn.reshape(t, (1, 1, 80, 1024))
        return packed[..., :512], packed[..., 512:]

    v0, v1 = pairs(values)
    g0, g1 = pairs(gates)
    peak = ttnn.maximum(g0, g1)
    a = ttnn.exp(ttnn.subtract(g0, peak))
    b = ttnn.exp(ttnn.subtract(g1, peak))
    total = ttnn.add(a, b)
    return ttnn.add(ttnn.multiply(v0, ttnn.divide(a, total)), ttnn.multiply(v1, ttnn.divide(b, total)))


class HistoryProjection:
    """Compute 512 KV channels and 128 index channels before storage encoding.

    The shared MLA compressor groups four tokens. Flash pools pairs of
    local rows and derives the index key from the normalized KV latent.
    At SP32 each chip owns 160 tokens, so the 80 pooled rows end halfway
    through a tile. Keep exact logical rows when gathering for history.
    The terminal KV head uses all 160 rows without pooling.

    The caller owns the live interval and must exclude padding when writing
    history. Both outputs use the same normalized latent before rotation.
    """

    def __init__(self, mesh, checkpoint, role, text_config):
        if not role.writes_compressed_kv:
            raise ValueError("Expected a compressed KV source layer")
        self.ratio = role.compress_ratio
        prefix = f"layers.{role.layer_id}.attn."
        names = ["compressor.wkv", "compressor.norm", "indexer.wk", "indexer.k_norm"]
        if self.ratio == 2:
            names.append("compressor.wgate")
        weights = checkpoint.load(*(prefix + name + ".weight" for name in names))

        def weight(name):
            return weights[prefix + name + ".weight"].bfloat16()

        def project(name):
            return ttnn.from_torch(weight(name).T.contiguous(), device=mesh, layout=ttnn.TILE_LAYOUT)

        def norm(name):
            return TtLocalRmsNorm(mesh, weight=weight(name), norm_eps=text_config["rms_norm_eps"])

        self.wkv = project("compressor.wkv")
        self.wgate = project("compressor.wgate") if self.ratio == 2 else None
        self.wk = project("indexer.wk")
        self.norm = norm("compressor.norm")
        self.index_norm = norm("indexer.k_norm")
        self.compute = ttnn.types.BlackholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        )

    def __call__(self, x, angles, positions):
        if tuple(x.shape) != (1, 1, 160, 5120) or x.dtype != ttnn.bfloat16:
            raise ValueError("Expected local BF16 normalized input [1, 1, 160, 5120]")
        values = ttnn.matmul(x, self.wkv, dtype=ttnn.float32, compute_kernel_config=self.compute)
        if self.wgate is not None:
            gates = ttnn.matmul(x, self.wgate, dtype=ttnn.float32, compute_kernel_config=self.compute)
            values = _pool(values, gates)
        latent = self.norm(ttnn.typecast(values, ttnn.bfloat16))
        keys = self.index_norm(ttnn.matmul(latent, self.wk, dtype=ttnn.bfloat16, compute_kernel_config=self.compute))
        rope = angles(positions, stride=self.ratio)
        return rope.forward(latent), rope.forward(keys)
