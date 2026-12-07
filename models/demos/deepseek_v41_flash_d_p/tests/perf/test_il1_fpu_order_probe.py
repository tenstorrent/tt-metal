# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""IL.1 step 0 (FPU question before any kernel work): are the indexer's qk products at LoFi with q in srcA and the
keys in srcB bit-equal to today's HiFi2 with the keys in srcA and q in srcB?

Stock ttnn.matmul (in0 -> srcB, in1 -> srcA, fp32 DEST, fp32 output), no model:
- old: matmul(q [Nq, 128] bfloat4_b, k^T [128, Nk] bfloat8_b) at HiFi2 / LoFi  (q in srcB, keys in srcA)
- new: matmul(k [Nk, 128] bfloat8_b, q^T [128, Nq] bfloat4_b) at LoFi / HiFi2  (keys in srcB, q in srcA), transposed
Operands are exact in both orientations (a bfp block of 16 is a row of a tile; one orientation of each operand is a
transpose): integers, q in [-7, 7] and keys in [-127, 127], every 16-block of a row and of a column holding one value
of the top binade, so both bfp shared exponents are the same everywhere and every value is exact (q <= 3 significant
bits, keys <= 7: the bfp4 / bfp8 widths). Sums reach 2^17: the worst case of the FPU's in-tile adder. A second set
scales each 16-block of the dims by a power of two (both orientations' blocks are then still exact) for exponent
spread. Compared bytewise; also against float64.

    scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_il1_fpu_order_probe.py   (through resident submit)
"""

from __future__ import annotations

import pytest
import torch

from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True


def _ints(rows: int, cols: int, top: int, gen: torch.Generator) -> torch.Tensor:
    """[rows, cols] integers in [-(2 top - 1), 2 top - 1], one value of magnitude >= top in every aligned 16-block of
    each row and of each column (so the bfp exponent is the same everywhere, in either orientation)."""
    m = 2 * top - 1
    x = torch.randint(-m, m + 1, (rows, cols), generator=gen).float()
    i = torch.arange(rows).unsqueeze(1)
    j = torch.arange(cols).unsqueeze(0)
    pin = ((i + j) % 16) == 0
    sign = torch.where(torch.rand(rows, cols, generator=gen) < 0.5, -1.0, 1.0)
    big = torch.randint(top, m + 1, (rows, cols), generator=gen).float() * sign
    return torch.where(pin, big, x)


@mesh_parametrize(timeout_s=900)
def test_il1_fpu_order_probe(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn

    mesh = mesh_device
    gen = torch.Generator().manual_seed(20261207)
    nq, nk, hd = 256, 1024, 128

    def ckc(fid):
        return ttnn.WormholeComputeKernelConfig(
            math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        )

    def up(t, dtype):
        return ttnn.from_torch(
            t.reshape(1, 1, *t.shape).contiguous(),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def mm(a, b, fid):
        o = ttnn.matmul(a, b, dtype=ttnn.float32, compute_kernel_config=ckc(fid))
        t = ttnn.to_torch(ttnn.get_device_tensors(o)[0]).reshape(o.shape[-2], o.shape[-1]).float()
        ttnn.deallocate(o)
        return t

    def bits(t):
        return t.contiguous().view(torch.int32)

    sets = {}
    q = _ints(nq, hd, 4, gen)
    k = _ints(nk, hd, 64, gen)
    sets["ints"] = (q, k)
    # exponent spread: a power of two per 16-dim block (the same for a whole block in either orientation of q / k
    # only if it depends on the dim block alone: q[:, b] and k[:, b] scaled, rows unchanged -> row blocks (16 dims of a
    # row) share one scale; column blocks (16 rows of one dim) too)
    sq = 2.0 ** torch.randint(-6, 7, (hd // 16,), generator=gen).float().repeat_interleave(16)
    sk = 2.0 ** torch.randint(-6, 7, (hd // 16,), generator=gen).float().repeat_interleave(16)
    sets["spread"] = (q * sq, k * sk)
    lf, h2, h4 = ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4
    fails = []
    for name, (qv, kv) in sets.items():
        qd, qtd = up(qv, ttnn.bfloat4_b), up(qv.t(), ttnn.bfloat4_b)
        kd, ktd = up(kv, ttnn.bfloat8_b), up(kv.t(), ttnn.bfloat8_b)
        # the operands round-trip exactly (the premise)
        for t, ref, nm in ((qd, qv, "q"), (qtd, qv.t(), "qT"), (kd, kv, "k"), (ktd, kv.t(), "kT")):
            back = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).reshape(ref.shape).float()
            assert torch.equal(back, ref), f"{name}: {nm} not exact in its bfp format"
        exact = (qv.double() @ kv.double().t()).float()
        r = {
            "old_hifi2": mm(qd, ktd, h2),
            "old_lofi": mm(qd, ktd, lf),
            "old_hifi4": mm(qd, ktd, h4),
            "new_lofi": mm(kd, qtd, lf).t().contiguous(),
            "new_hifi2": mm(kd, qtd, h2).t().contiguous(),
        }
        ref = r["old_hifi2"]
        for key, v in r.items():
            ndiff = int((bits(v) != bits(ref)).sum())
            nex = int((bits(v) != bits(exact)).sum())
            rel = float((v - exact).norm() / exact.norm())
            print(
                f"IL1FPU {name} {key}: differs from old_hifi2 {ndiff} / {v.numel()}, from float64 {nex}, rel {rel:.3e}",
                flush=True,
            )
        if not torch.equal(bits(r["new_lofi"]), bits(ref)):
            fails.append(f"{name}: new_lofi != old_hifi2")
        for t in (qd, qtd, kd, ktd):
            ttnn.deallocate(t)
    print(f"IL1FPU verdict: {'BIT-EQUAL' if not fails else fails}", flush=True)
