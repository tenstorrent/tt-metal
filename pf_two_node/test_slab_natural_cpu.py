"""CPU (needs torch): slab_natural == the original finalize algorithm (list of shards, strided pick, torch.stack, reshape, slice) for dedup and replicated configs, partial ranges."""
import numpy as np
import torch

from pf_two_node.export import slab_natural


def old(allc, hs, dedup, tp, r0, r1):
    shards = list(allc.reshape(allc.shape[0], hs, -1))
    if not (dedup and tp > 1):
        shards = shards[::tp]
    nat = torch.stack(shards, dim=0).reshape(len(shards) * hs, -1)
    return nat[r0:r1].contiguous()


def test_equal_to_old():
    g = torch.Generator().manual_seed(0)
    for dedup in (True, False):
        for tp in (4, 1):
            for hs, w in ((160, 512), (32, 96)):
                chips = 32
                allc = torch.randint(0, 255, (chips, 1, hs, w), generator=g, dtype=torch.int16).to(torch.bfloat16)
                for r0, r1 in ((0, chips * hs // (1 if dedup and tp > 1 else tp)), (hs, 3 * hs), (5, 37)):
                    lim = (chips if dedup and tp > 1 else -(-chips // tp)) * hs
                    r1 = min(r1, lim)
                    a = old(allc, hs, dedup, tp, r0, r1)
                    b = slab_natural(allc, hs, dedup, tp, r0, r1)
                    assert torch.equal(a, b) and b.is_contiguous(), (dedup, tp, hs, r0, r1)
                    assert torch.equal(a, slab_natural(allc, hs, dedup, tp, r0, r1, view_ok=False))
    print("slab_natural == old finalize algorithm")


if __name__ == "__main__":
    test_equal_to_old()
