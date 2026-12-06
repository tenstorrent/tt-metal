# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""A float32-Dst accumulation that the Wormhole FPU gets wrong, with ttnn.matmul and with R16.

    python models/experimental/r16_matmul/perf/fp32_glitch_repro.py

One output element is the dot product of 64 bfloat16 pairs, exact value 0.0885. With
fp32_dest_acc_en and HiFi4 the device returns -31.875: the fourth fidelity phase of the last
16 pairs subtracts 32. HiFi3 and a bfloat16 Dst give the right value.

The pairs are spread over the second k half of four k tiles. Both ops then add the same partial
products in the same order: 16 pairs per MVMUL, fidelity phases 0 to 3 for each.
"""

import torch

import ttnn
from models.experimental.r16_matmul.r16_matmul import r16_matmul

# bfloat16 bit patterns: one row of A and one column of B.
A_ROW = (
    "bfb5 bf8c 3ef2 3f3c bfb2 c02f bf52 3e8f bf42 c009 bc80 bd9d bf46 3da5 bf2e 3f87 "
    "be91 bef4 3d0e bf8d 3f45 bf59 bf29 3f4f 3e98 bccc 3e00 3fae be57 be4a bf85 bcab "
    "401b bf7e 3f20 3f62 bf54 3e40 be14 bf8f bed8 bf4a 3fd0 be5e 3f8a 3ee4 bfef 3ed2 "
    "bff6 bf01 3ef8 3f2f bed9 bf1b bea8 3f9a be9c 3f66 3f82 3d97 bf40 be37 bf56 bf96 "
)
B_COL = (
    "3de4 3f65 bdf6 bf57 3f0c bf87 3fb9 3f4a bf09 bf4d bf0a bef5 3d19 3f50 3fb5 3f5d "
    "bea6 3f93 bf92 3f9d 4001 be4f bda5 3f86 bfbb bee0 bf67 bf0b 3f98 4021 bd76 be0f "
    "bf47 3f8b bfa5 bf1b 3f39 3f45 becb 3e82 bfc2 3f51 3e82 be58 3f05 be8a bed3 3f97 "
    "3e4f 3fc2 3fcd 3f8f 3f84 bfc7 be7c 3e89 bec2 3ffd bf46 bf18 3d99 be03 bf7e 3ef1 "
)
ROW, COL = 18, 29


def _bf16(patterns):
    bits = torch.tensor([int(p, 16) << 16 for p in patterns.split()], dtype=torch.int64).to(torch.int32)
    return bits.view(torch.float32).to(torch.bfloat16)


def main():
    a_row, b_col = _bf16(A_ROW), _bf16(B_COL)
    ks = torch.cat([torch.arange(16) + 32 * t + 16 for t in range(4)])
    a = torch.zeros(1, 1, 64, 128, dtype=torch.bfloat16)
    b = torch.zeros(1, 1, 128, 64, dtype=torch.bfloat16)
    a[0, 0, ROW, ks] = a_row
    b[0, 0, ks, COL] = b_col
    print(f"exact: {float((a_row.double() * b_col.double()).sum()):.4f}")

    device = ttnn.open_device(device_id=0)
    try:
        ta = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        tb = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        for fidelity in (ttnn.MathFidelity.HiFi3, ttnn.MathFidelity.HiFi4):
            for fp32 in (False, True):
                config = ttnn.WormholeComputeKernelConfig(math_fidelity=fidelity, fp32_dest_acc_en=fp32)
                stock = ttnn.to_torch(ttnn.matmul(ta, tb, compute_kernel_config=config))
                r16 = ttnn.to_torch(r16_matmul(ta, tb, math_fidelity=fidelity, fp32_dest_acc_en=fp32))
                dst = "float32 " if fp32 else "bfloat16"
                print(
                    f"{fidelity.name} {dst} Dst: ttnn.matmul {float(stock[0, 0, ROW, COL]):9.4f}"
                    f"   r16 {float(r16[0, 0, ROW, COL]):9.4f}"
                )
    finally:
        ttnn.close_device(device)


if __name__ == "__main__":
    main()
