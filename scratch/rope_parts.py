import sys, time, torch, ttnn
from models.tt_dit.pipelines.minimax_h3 import packing
from models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3 import prepare_rope_tables

sys.path.insert(0, "scratch")
from rope_fast import layout_pos, reference, F, HEAD

pos = layout_pos(40, 79872)


def best(fn, n=7):
    b = 9
    for _ in range(n):
        t = time.time()
        out = fn()
        b = min(b, time.time() - t)
    return b, out


tu, (vals, inv) = best(lambda: torch.unique(pos[:, 0], return_inverse=True))
print(f"unique+inverse t {tu:.4f}")
tu, (vals_w, inv_w) = best(lambda: torch.unique(pos[:, 2], return_inverse=True))
print(f"unique+inverse w {tu:.4f}")
tu, _ = best(lambda: torch.unique(pos, dim=0, return_inverse=True))
print(f"unique rows {tu:.4f}")
tb = torch.randn(vals.shape[0], 2 * F)
ti, g1 = best(lambda: tb[inv])
print(f"advanced index [N,{2*F}] {ti:.4f}")
ti, g2 = best(lambda: torch.index_select(tb, 0, inv))
print(f"index_select [N,{2*F}] {ti:.4f}")
ti, _ = best(lambda: torch.cat([g1, g1, g1, torch.ones(pos.shape[0], HEAD - 6 * F)], dim=1))
print(f"cat -> [N,{HEAD}] {ti:.4f}")
big = torch.randn(pos.shape[0], HEAD)
ti, _ = best(lambda: big.clone())
print(f"clone [N,{HEAD}] {ti:.4f}")
ti, _ = best(lambda: ttnn.from_torch(big.reshape(1, 1, -1, HEAD), dtype=ttnn.float32))
print(f"ttnn.from_torch host [N,{HEAD}] {ti:.4f}")
ti, _ = best(lambda: packing.build_rope_tables(pos, rope_freq_dim=F, rope_theta=10000.0))
print(f"build_rope_tables {ti:.4f}")
c, s = packing.build_rope_tables(pos, rope_freq_dim=F, rope_theta=10000.0)
ti, _ = best(lambda: prepare_rope_tables(c, s, HEAD))
print(f"prepare_rope_tables {ti:.4f}")
p32 = pos.to(torch.float32)
ti, _ = best(lambda: pos.to(torch.float32))
print(f"to float32 {ti:.4f}")
