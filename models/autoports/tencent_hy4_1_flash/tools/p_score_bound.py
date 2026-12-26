# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""How low can a score of the sparse attention's choice get, from the weights and norms alone? Host only, 20 s.

  python -m models.autoports.tencent_hy4_1_flash.tools.p_score_bound

The choice compares the bits of score + 96, so a score below -96 would rank highest. score = sum over 16 heads of relu(q_h . k) w_h, where
w = A u, q = Q z, k = g v with u, z, v behind RMS norms, so |u|, |z|, |v| are at most the roots of their sizes. bound: no input gets below it
(operator norms). reached: some u, z, v on those spheres give it, chosen freely of each other, which no text has to be able to do; rotary
angles left out. A reached value below -96 says only that norms and weights do not prove the limit."""
import torch

from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tt.weights import layout as L


def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    ck, scale, norm = Checkpoint(), 16**-0.5 * 128**-0.5, lambda m: float(torch.linalg.matrix_norm(m, 2))
    onto = lambda x: x * len(x) ** 0.5 / x.norm().clamp(min=1e-9)
    for l in L.DSA:
        w = lambda k: ck.raw(f"model.layers.{l}.{k}.weight").float()
        i = "self_attn.compressed_indexer."
        A, Q, g = w(i + "head_weight_projection") * w("input_layernorm") * scale, w(i + "query_projection") * w("self_attn.q_a_layernorm"), w(i + "key_norm")
        bound = norm(A) * norm(Q) * float(g.abs().max()) * (A.shape[1] * Q.shape[1] * 128) ** 0.5
        q, best = Q.view(16, 128, -1) * g[None, :, None], 0.0
        for _ in range(6):  # each of the three in turn as low as the other two allow
            z, v = onto(torch.randn(Q.shape[1])), onto(torch.randn(128))
            for _ in range(60):
                u = onto(-(A.T @ ((q @ z) @ v).clamp(min=0)))
                s = -(A @ u)
                v = onto(torch.einsum("h,hd->d", (((q @ z) @ v) > 0) * s, q @ z))
                z = onto(torch.einsum("h,d,hdz->z", (((q @ z) @ v) > 0) * s, v, q))
            best = max(best, float((((q @ z) @ v).clamp(min=0) * s).sum()))
        print(f"RES layer {l}: reached {-best:.0f}, bound {-bound:.0f}", flush=True)


if __name__ == "__main__":
    main()
