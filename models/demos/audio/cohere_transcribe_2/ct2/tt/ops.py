# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Device primitives of the port, composed from ttnn ops in float32 where precision matters.

Precision facts this module is built on (measured on this build of tt-metal):
- elementwise binary ops on two FLOAT32 tensors run on the SFPU in fp32;
- ttnn.sum / ttnn.max on FLOAT32 with fp32_dest_acc_en use the accurate SFPU path (full fp32 accumulation);
- matmul (FPU): a bf16 x bf16 product is exact, an fp32 operand is truncated to 10 mantissa bits (TF32), the dest
  accumulation across groups is fp32, BUT the products of each group of 8 consecutive inner-dimension elements are
  summed in an adder aligned to the largest product with ~11 bits (2^11 + 1 -> 2050; 256 + 2^-6 at inner positions
  0 and 1 -> 256). That costs ~3e-4 relative (nrmse) on every matmul whatever the operand formats or K.
- Precise matmul (`precise=True`, the default): operands split into bf16 hi + fp32 lo (exact on the FPU / 2^-19), and
  the inner dimension run in 8 masked passes (pass j keeps inner indices k = j mod 8), so every group of 8 holds one
  nonzero product and nothing is lost to the alignment; passes are summed with fp32 adds. Measured nrmse 6e-7
  (K=1280) instead of 3e-4. Cost: 16 matmuls per linear (32 for fp32 x fp32). Bias added with an fp32 add.

Every tensor here is TILE layout, interleaved in DRAM, logical shape padded by the caller to tile multiples (32).
"""
import torch
import ttnn

F32 = ttnn.float32
BF16 = ttnn.bfloat16
TILE = 32


def round_up(n, m=TILE):
    return -(-n // m) * m


class Chip:
    """One chip: a 1x1 mesh or submesh, plus the helpers that put tensors on it."""

    def __init__(self, mesh, index, split=True, precise=True):
        self.mesh = mesh
        self.index = index
        self.split = split  # hi/lo split of fp32 operands (when not precise)
        self.precise = precise  # masked-pass matmuls (see module doc)
        self._mask_cache = {}
        self.cc = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=False)

    # ---- host <-> device
    def put(self, t, dtype=F32, layout=ttnn.TILE_LAYOUT):
        t = t.contiguous()
        t = t.float() if dtype == F32 else (t.bfloat16() if dtype == BF16 else t)
        return ttnn.from_torch(t, dtype=dtype, layout=layout, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def get(self, t):
        return ttnn.to_torch(t).float()

    # ---- matmuls
    GROUP = 8  # inner-dimension elements summed by one aligned FPU adder group (see the module doc)

    def _masks(self, K, dtype):
        key = (K, dtype)
        if key not in self._mask_cache:
            ms = []
            for j in range(self.GROUP):
                m = torch.zeros(1, 1, 1, K)
                m[..., j::self.GROUP] = 1.0
                ms.append(self.put(m, dtype))
            self._mask_cache[key] = ms
        return self._mask_cache[key]

    def _mm_passes(self, a, b, transpose_b=False):
        """a @ b (or b^T) with one nonzero product per FPU adder group: GROUP masked passes, fp32 sums."""
        acc = None
        for m in self._masks(a.shape[-1], a.dtype):
            y = ttnn.matmul(ttnn.multiply(a, m), b, transpose_b=transpose_b, compute_kernel_config=self.cc, dtype=F32)
            acc = y if acc is None else ttnn.add(acc, y)
        return acc

    @staticmethod
    def _split(x):
        hi = ttnn.typecast(x, BF16)
        return hi, ttnn.subtract(x, ttnn.typecast(hi, F32))

    def linear(self, x, w, b=None, split=None, precise=None):
        """x [.., M, K] fp32 @ w [K, N] (bf16, exact checkpoint values) + b [1, N] -> fp32."""
        precise = self.precise if precise is None else precise
        split = self.split if split is None else split
        if precise and x.dtype == F32:
            hi, lo = self._split(x)
            y = ttnn.add(self._mm_passes(hi, w), self._mm_passes(lo, w))
            return y if b is None else ttnn.add(y, b if b.dtype == F32 else ttnn.typecast(b, F32))
        if not split or x.dtype != F32:
            return ttnn.linear(x, w, bias=b, compute_kernel_config=self.cc, dtype=F32)
        hi, lo = self._split(x)
        y = ttnn.linear(hi, w, bias=b, compute_kernel_config=self.cc, dtype=F32)
        return ttnn.add(y, ttnn.linear(lo, w, compute_kernel_config=self.cc, dtype=F32))

    def matmul(self, a, b, transpose_b=False, split=None, precise=None):
        """fp32 @ fp32 (b transposed if asked)."""
        precise = self.precise if precise is None else precise
        split = self.split if split is None else split
        mm = lambda p, q: ttnn.matmul(p, q, transpose_b=transpose_b, compute_kernel_config=self.cc, dtype=F32)
        if precise:
            ah, al = self._split(a)
            bh, bl = self._split(b)
            y = ttnn.add(self._mm_passes(ah, bh, transpose_b), self._mm_passes(al, bh, transpose_b))
            return ttnn.add(y, ttnn.add(self._mm_passes(ah, bl, transpose_b), self._mm_passes(al, bl, transpose_b)))
        if not split:
            return mm(a, b)
        ah, al = self._split(a)
        bh, bl = self._split(b)
        return ttnn.add(mm(ah, bh), ttnn.add(mm(al, bh), mm(ah, bl)))

    # ---- norms and nonlinearities (fp32, SFPU)
    def rmsnorm(self, x, w, eps):
        """w * x * rsqrt(mean(x^2) + eps) over the last dim (as CohereAsrV2RMSNorm, fp32)."""
        n = x.shape[-1]
        ss = ttnn.sum(ttnn.multiply(x, x), dim=-1, keepdim=True, compute_kernel_config=self.cc)
        inv = ttnn.rsqrt(ttnn.add(ttnn.multiply(ss, 1.0 / n), eps))
        y = ttnn.multiply(x, inv)
        return y if w is None else ttnn.multiply(y, w)

    def softmax(self, s):
        """Numerically stable softmax over the last dim, fp32."""
        m = ttnn.max(s, dim=-1, keepdim=True, compute_kernel_config=self.cc)
        e = ttnn.exp(ttnn.subtract(s, m))
        z = ttnn.sum(e, dim=-1, keepdim=True, compute_kernel_config=self.cc)
        return ttnn.multiply(e, ttnn.reciprocal(z))

    def sigmoid(self, x):
        """1 / (1 + exp(-x)), fp32."""
        return ttnn.reciprocal(ttnn.add(ttnn.exp(ttnn.neg(x)), 1.0))

    def silu(self, x):
        return ttnn.multiply(x, self.sigmoid(x))
