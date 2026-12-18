# SPDX-License-Identifier: Apache-2.0
"""Is a tile matmul's sum over k invariant to where in k the nonzero terms sit? (attention reducer, batch invariance)

C = A @ B with A [32, K] nonzero only in columns [o, o + n) and B [K, 32] nonzero only in rows [o, o + n) (the same
values for every offset o). Prints, per n, the offsets whose C is not bitwise equal to the o = 0 result.
"""
import torch

import ttnn


def main():
    dev = ttnn.open_device(device_id=0)
    try:
        g = torch.Generator().manual_seed(0)
        cfg = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False
        )
        for K in (32, 128):
            for n in (1, 3, 5, 8, 9, 16, 20):
                a0 = (torch.randn(32, n, generator=g) * 3).to(torch.bfloat16).float()
                b0 = (torch.randn(n, 32, generator=g) * 3).to(torch.bfloat16).float()
                ref = None
                bad = []
                for o in range(0, K - n + 1):
                    a = torch.zeros(32, K)
                    b = torch.zeros(K, 32)
                    a[:, o : o + n] = a0
                    b[o : o + n] = b0
                    ta = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                    tb = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                    c = ttnn.to_torch(ttnn.matmul(ta, tb, compute_kernel_config=cfg, dtype=ttnn.float32)).float()
                    if ref is None:
                        ref = c
                    elif not torch.equal(c, ref):
                        bad.append(o)
                print(f"K={K} n={n}: offsets with a different result: {bad[:40]}{' ...' if len(bad) > 40 else ''}")
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
