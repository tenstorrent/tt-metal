"""Which GDN projection weight's bfp8 rounding moves the layer-0 state/output vs fp32 (real embeddings, B=32)."""
import os
import sys

import torch

import ttnn

M = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, M)
sys.path.insert(0, os.path.join(M, "reference"))
sys.path.insert(0, os.path.join(M, "tests"))
os.environ.pop("GQ", None)
import test_fused_gdn_layer as T  # noqa: E402
from tt.weights import WeightLoader  # noqa: E402


def q8(w):
    t = ttnn.from_torch(w.T.contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return ttnn.to_torch(t).float().T.contiguous()


class QL:
    def __init__(self, L, qset):
        self.L, self.qset, self.cfg = L, qset, L.cfg

    def raw(self, n):
        w = self.L.raw(n)
        if any(n.endswith(s + ".weight") for s in self.qset):
            return q8(w.float())
        return w


def main():
    torch.manual_seed(0)
    md = None
    L = WeightLoader(md)
    toks = torch.randint(0, 248320, (32,))
    e = L.raw("embed_tokens.weight")[toks].float()
    h = torch.cat([e] * 4, 1)
    cs = (torch.randn(2, 3, 32, 4096) * 0.5).bfloat16().float()
    rec = torch.randn(2, 32, 16, 128, 128) * 0.02
    ref = T.golden(L, 0, h, cs, rec, 32)
    for qs in [["in_proj_qkv"], ["in_proj_z"], ["in_proj_a"], ["in_proj_b"], ["in_proj_a", "in_proj_b"], ["out_proj"]]:
        g = T.golden(QL(L, qs), 0, h, cs, rec, 32)
        ps = min(T.pcc(g["S"][c], ref["S"][c]) for c in range(2))
        pu = min(T.pcc(g["S"][c][b], ref["S"][c][b]) for c in range(2) for b in range(32))
        po = min(T.pcc(g["o"][c], ref["o"][c]) for c in range(2))
        print(
            f"bfp8 {qs}: state pcc {ps:.7f} worst user {pu:.7f} | o pcc {po:.6f} | hyper delta {T.pcc(g['hn']-h, ref['hn']-h):.6f}"
        )


if __name__ == "__main__":
    main()
