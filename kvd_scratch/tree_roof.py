import sys, numpy as np, torch, collections, functools, time
sys.path.insert(0, "/home/pjosipovic/tt-metal-worktrees/kvd-strip/tests/nightly/blackhole/sdpa")
from kvd2d_routing import Routing, hbit, TIE_BIT, ORDER_BIT
STRIPE, N, PAGE = 160, 32, 704
rt = Routing(8, 4, True, True)

@functools.lru_cache(maxsize=None)
def tree_edges(owner, mask, tie, obit):
    # the kernel's choices depend on the row hash only through these two bits
    g = (tie << TIE_BIT) | (obit << ORDER_BIT)
    gg = None
    # find a g with those bits: hbit(g,b) = ((g*K)&0xffffffff)>>b&1; search small g
    for x in range(64):
        if hbit(x, TIE_BIT) == tie and hbit(x, ORDER_BIT) == obit:
            gg = x
            break
    e0, _ = rt.tree(owner, mask, 0, gg)
    e1, _ = rt.tree(owner, mask, 1, gg)
    o = 0 if len(e0) < len(e1) else 1 if len(e1) < len(e0) else obit
    return tuple(e0 if o == 0 else e1)

def roof(natural, max_rows, split=None, label=""):
    t0 = time.time()
    need = {}
    for i in range(N):
        u = np.unique(natural[i].ravel())
        u = u[(u >= 0) & (u < max_rows)]
        if split is not None:
            u = u[u // STRIPE < split // STRIPE]
        for g in u.tolist():
            need[g] = need.get(g, 0) | (1 << i)
    pair = collections.Counter()
    landed = collections.Counter()
    for g, mask in need.items():
        owner = (g // STRIPE) % N
        m = mask & ~(1 << owner)
        if not m:
            continue
        for a, b in tree_edges(owner, m, hbit(g, TIE_BIT), hbit(g, ORDER_BIT)):
            pair[(a, b)] += 1
            landed[b] += 1
    busiest = max(pair.values())
    print(f"{label}: distinct rows {len(need)}, busiest neighbour pair {busiest} rows -> tree roofline "
          f"{busiest * PAGE / 50e3:.0f} us (2 links); busiest chip landed {max(landed.values())} -> transit ingress "
          f"{max(landed.values()) * PAGE / 200e3:.0f} us; packets on the busiest port ~{busiest / 2 / 12:.0f} "
          f"({time.time() - t0:.0f} s)")

if __name__ == "__main__":
    for f in sys.argv[1:]:
        if f.endswith(".pt"):
            d = torch.load(f)
            nat = d["indices"].reshape(N, -1, d["indices"].shape[-1]).numpy().astype(np.int64)
            cs = d["chunk_start"]
            roof(nat, cs + N * STRIPE, cs, f"{f.split('/')[-1]} PREFIX")
            roof(nat, cs + N * STRIPE, None, f"{f.split('/')[-1]} ALL")
        else:
            from safetensors.numpy import load_file
            nat = next(iter(load_file(f).values())).astype(np.int64).reshape(N, STRIPE, -1)
            roof(nat, 1039360 + N * STRIPE, None, f"staged {f.split('/')[-2]} ALL")
