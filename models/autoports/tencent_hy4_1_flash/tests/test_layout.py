"""Every element of every matrix is stored exactly once over chips and cores, except the declared replicas. Host only."""
import collections, glob, json, struct
import numpy as np
from models.autoports.tencent_hy4_1_flash.tt.weights import layout as L

S = glob.glob("/home/ttuser/bringup-hy41-opus56/hf/hub/models--tencent--Hy4.1-flash/snapshots/*/")[0]
IDX = json.load(open(S + "model.safetensors.index.json"))["weight_map"]
REPL = {"q_a_proj": 4, "kv_a_proj_with_mqa": 4, "token_key_projection": 4, "head_weight_projection": 4}


def shape(name, cache={}):
    f = IDX[name]
    if f not in cache:
        with open(S + f, "rb") as h:
            cache[f] = json.loads(h.read(struct.unpack("<Q", h.read(8))[0]))
    return cache[f][name]["shape"][-2:]


def check(what, segs):
    count, stored = {}, collections.Counter()
    for s in segs:
        shp = [shape(t) for t in s.tensor]
        full = (sum(x[0] for x in shp), shp[0][1])
        assert all(x[1] == full[1] for x in shp)
        c = count.setdefault(s.tensor, np.zeros(full, np.uint8))
        o, i = (s.ins, s.outs) if s.transpose else (s.outs, s.ins)
        assert o.max() < full[0] and i.max() < full[1] and len(s.outs) % 32 == 0 and len(s.ins) % s.th == 0
        c[np.ix_(o[o >= 0], i[i >= 0])] += 1
        stored[s.tensor] += s.bytes
    waste = 0
    for t, c in count.items():
        row = 0
        for n in t:
            k = shape(n)[0]
            want = next((v for r, v in REPL.items() if r in n), 1)
            assert (c[row : row + k] == want).all(), (what, n, np.unique(c[row : row + k]), want)
            row += k
    return stored


def cores():
    return ((c, b, r) for c in range(4) for b in range(8) for r in range(4))


if __name__ == "__main__":
    for l, kind in ((2, "SWA+MoE"), (5, "DSA+MoE"), (0, "DSA+dense")):
        st = check(kind, [s for c in cores() for s in L.static(l, *c)])
        per = [sum(s.bytes for s in L.static(l, *c)) for c in cores()]
        print(f"PASS {kind}: static {sum(per) / 4 / 1e6:.2f} MB per chip, per core min {min(per)} max {max(per)} B")
        if l == 2:
            for s in L.static(l, 0, 0, 0):
                print(f"   {s.name:12s} {s.shape[0]:3d} x {s.shape[1]:3d} tiles of {s.th}x32 {s.fmt} {s.bytes:7d} B")
    check("expert", [s for c in range(4) for b in range(8) for s in L.expert(2, c, b)])
    e = [s.bytes for s in L.expert(2, 0, 0)]
    print(f"PASS expert: {e} = {sum(e)} B per bank, 512 experts = {512 * sum(e) / 16384} pages of 16 KB")
    check("head", [s for c in cores() for s in L.head(*c)])
    print("PASS lm_head", L.head(0, 0, 0)[0].shape)
