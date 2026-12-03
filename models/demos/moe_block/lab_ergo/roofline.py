"""Ergo MoE block speed of light + combine L1 cost (lab). Port of the MoE Block Timeline artifact's model (MBT),
with Ergo's non-gated experts (up + down, relu2) and the per-route expert-output RMS norm.

python3 models/demos/moe_block/lab_ergo/roofline.py [--chunks 2560,5120,10240,20480] [--dram 512]
"""
import argparse
import math
import random

# ---- hardware (a Blackhole Galaxy chip, as the artifact) ----
CORES, CLK = 120, 1350.0  # Tensix cores (12 x 10), MHz
FLOP_CYC = 4096  # per core per cycle at LoFi; HiFi2/3/4 = 2/3/4 passes
LINK, PLANES, HOP = 25e3, 2, 0.65  # bytes/us per link per direction (200G), links per direction, us per hop
L1 = 1536 * 1024
BPE = dict(bf16=2, fp32=4, bf8=1.0625, bf4=0.5625)
FID = dict(LoFi=1, HiFi2=2, HiFi3=3, HiFi4=4)


def math_us(flop, fid="LoFi"):
    return flop * FID[fid] / (CORES * FLOP_CYC * CLK)


ERGO = dict(E=256, K=8, H=8192, I=4096, Is=8192, gated=False)
GLM = dict(E=256, K=8, H=6144, I=2048, Is=2048, gated=True)  # (reference: what the block runs today)

STAGES = {  # SP x TP, wrap on SP / TP (the artifact's "sp" layout for the 4x4: SP on the ring)
    "8x4": (8, 4, True, True),
    "4x4": (4, 4, True, False),
    "1x4": (1, 4, False, True),  # (the QuietBox: SP 1 x TP 4 on a ring)
}


def ag_load(n, wrap):
    return 0 if n <= 1 else ((n - 1) / 2 if wrap and n > 2 else n - 1)


def a2a_load(n, wrap):
    if n <= 1:
        return 0
    if wrap and n > 2:
        return sum(min(d, n - d) for d in range(1, n)) / 2
    return max((i + 1) * (n - 1 - i) for i in range(n - 1))


def link_us(shards, shard_bytes):
    return shards * shard_bytes / (PLANES * LINK)


# ---- dispatch / combine busiest-link rows: uniform routing, Monte Carlo (the artifact's sim) ----
def _step(n, a, b, wrap, tie_plus):
    if wrap:
        f = (b - a) % n
        plus = f * 2 < n or (f * 2 == n and tie_plus)
        return (1, f) if plus else (-1, n - f)
    return (1 if b > a else -1), abs(b - a)


def _route(src, dst, SP, TP, wsp, wtp, order, tie_y=False, tie_x=True):
    hops, (r, c) = [], src

    def do_y():
        nonlocal r
        s, k = _step(SP, r, dst[0], wsp, tie_y)
        for _ in range(k):
            hops.append((r, c, "Y+" if s > 0 else "Y-"))
            r = (r + s) % SP

    def do_x():
        nonlocal c
        s, k = _step(TP, c, dst[1], wtp, tie_x)
        for _ in range(k):
            hops.append((r, c, "X+" if s > 0 else "X-"))
            c = (c + s) % TP

    (do_x, do_y) if order == "XY" else None
    if order == "XY":
        do_x(); do_y()
    else:
        do_y(); do_x()
    return hops


def sim(stage, E, K, T=8192, seed=1, presum=True):
    SP, TP, wsp, wtp = STAGES[stage]
    rnd = random.Random(seed)
    chips = [(a, b) for a in range(SP) for b in range(TP)]
    N, epc = len(chips), E // len(chips)
    own = T // N
    d, c = {}, {}
    hosts_tot = 0
    for home in chips:
        for t in range(own):
            ex = rnd.sample(range(E), K)
            per_host = {}
            for e in ex:
                per_host.setdefault(chips[e // epc], 0)
                per_host[chips[e // epc]] += 1
            hosts_tot += len(per_host)
            remote = [h for h in per_host if h != home]
            tie = (t >> 1) & 1 == 1
            best = None
            for order in ("YX", "XY"):
                links = set()
                for h in remote:
                    links.update(_route(home, h, SP, TP, wsp, wtp, order, tie, tie))
                if best is None or len(links) < len(best):
                    best = links
            for hop in best:
                d[(hop, t % PLANES)] = d.get((hop, t % PLANES), 0) + 1
            for k, h in enumerate(remote):  # combine: one row per (token, expert chip) pre-summed, else one per route
                rows = 1 if presum else per_host[h]
                for hop in _route(h, home, SP, TP, wsp, wtp, "YX"):
                    key = (hop, (t + k) % PLANES)
                    c[key] = c.get(key, 0) + rows
    mx = lambda m, ax: max([v for (hop, _), v in m.items() if hop[2][0] == ax] or [0])
    return dict(dX=mx(d, "X"), dY=mx(d, "Y"), cX=mx(c, "X"), cY=mx(c, "Y"), hosts=hosts_tot / (own * N), Tsim=T)


_SIM = {}


def loads(stage, p, T, presum):
    key = (stage, p["E"], p["K"], presum)
    if key not in _SIM:
        _SIM[key] = sim(stage, p["E"], p["K"], presum=presum)
    s = _SIM[key]
    f = T / s["Tsim"]
    return {k: (v if k in ("hosts", "Tsim") else v * f) for k, v in s.items()}


def block(p, stage, T, dram_gbs=512, presum=False, fid_se="HiFi2", fid_router="HiFi3"):
    SP, TP, wsp, wtp = STAGES[stage]
    N, H, I, Is, E, K = SP * TP, p["H"], p["I"], p["Is"], p["E"], p["K"]
    q, o, epc = T / SP, T / N, E / N
    dram = dram_gbs * 1e3
    nmat = 3 if p["gated"] else 2  # weight matrices an expert
    r = {}
    # head (the artifact's ops, the shared expert non-gated for Ergo; each op at its binding resource, summed as a
    # serial lower bound of the parts that cannot overlap: the x all-gather, then the shared expert, then its RS)
    x_ag = link_us(ag_load(TP, wtp), q * (H / TP) * 2)
    se_up = 2 * q * H * ((2 if p["gated"] else 1) * Is / TP)
    se_dn = 2 * q * (Is / TP) * H
    se_w = ((2 if p["gated"] else 1) * H * Is / TP + Is / TP * H) * BPE["bf8"]
    se = max(math_us(se_up + se_dn, fid_se), se_w / dram)
    rlog = max(math_us(2 * q * (H / TP) * E, fid_router), (H / TP) * E * 2 / dram)
    se_rs = link_us(ag_load(TP, wtp), q * (H / TP) * 2)
    r["head"] = x_ag + max(se + rlog, 0) + se_rs
    r["head_parts"] = dict(x_ag=x_ag, shared=se, router=rlog, se_rs=se_rs)
    # window: dispatch, then experts || combine
    L = loads(stage, p, T, presum)
    row_b = H * 2
    disp = max(link_us(L["dX"], row_b * PLANES), link_us(L["dY"], row_b * PLANES))
    comb = max(link_us(L["cX"], row_b * PLANES), link_us(L["cY"], row_b * PLANES))
    rows = T * K / N
    w_bytes = epc * nmat * H * I * BPE["bf4"]
    x_bytes = 2 * rows * H * 2
    e_dram = (w_bytes + x_bytes) / dram
    e_math = math_us(2 * nmat * rows * H * I)
    r.update(disp=disp, exp_dram=e_dram, exp_w_only=w_bytes / dram, exp_math=e_math, comb=comb, hosts=L["hosts"])
    r["win"] = disp + max(e_dram, e_math, comb)
    # tail: TP all-to-all back to the width split
    r["tail"] = link_us(a2a_load(TP, wtp), o * H * 2)
    r["total"] = r["head"] + r["win"] + r["tail"]
    r["tok_per_ms"] = T / r["total"] * 1e3
    r.update(o=o, rows=rows, epc=epc, w_MB=w_bytes / 1e6)
    return r


def combine_l1(p, stage, T, A=32, depth=1, pool_on_flat=False):
    """Bytes a combine accumulator core holds (combine_program.cpp's layout): the fp32 sums (MAXT tokens x H x 4),
    the landing ring (>= N - 1 slots of a bf16 row + 32 B trailer, 64 B aligned) unless the landing pool sits on the flat
    cells, the row / out / weight CBs (row_depth 2)."""
    SP, TP, _, _ = STAGES[stage]
    N, H = SP * TP, p["H"]
    o = T // N
    maxt = math.ceil(o / A)
    sums = maxt * H * 4
    slot = (H * 2 + 63) // 64 * 64 + 64
    landing = 0 if pool_on_flat else depth * (N - 1) * slot
    cbs = 2 * H * 2 + 2 * H * 2 + 2 * 2048  # row CB (2 rows), out (2 x NT tiles bf16), weights
    return dict(o=o, maxt=maxt, sums=sums, landing=landing, cbs=cbs, total=sums + landing + cbs,
                grid_sums=o * H * 4, cores_at_256k=math.ceil(o * H * 4 / (256 * 1024)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="2560,5120,10240,20480,40960")
    ap.add_argument("--dram", type=int, default=512)
    a = ap.parse_args()
    chunks = [int(x) for x in a.chunks.split(",")]
    for name, p in (("Ergo", ERGO), ("GLM-5.3 (today)", GLM)):
        print(f"\n=== {name}: E {p['E']} K {p['K']} H {p['H']} I {p['I']} Is {p['Is']} "
              f"{'gated' if p['gated'] else 'non-gated'}, experts bf4, DRAM {a.dram} GB/s ===")
        for st in STAGES:
            print(f"-- {st}")
            print(f"{'T':>6} {'o':>5} {'rows':>6} | {'head':>6} {'disp':>6} {'expW':>6} {'exp+x':>6} {'math':>6} "
                  f"{'comb':>6} {'comb_ps':>7} | {'win':>6} {'tail':>5} {'total':>6} {'tok/ms':>7} | bound")
            for T in chunks:
                r = block(p, st, T, a.dram)
                rp = block(p, st, T, a.dram, presum=True)
                parts = dict(dram=r["exp_dram"], math=r["exp_math"], links=r["comb"])
                b = max(parts, key=parts.get)
                print(f"{T:>6} {r['o']:>5.0f} {r['rows']:>6.0f} | {r['head']:>6.0f} {r['disp']:>6.0f} "
                      f"{r['exp_w_only']:>6.0f} {r['exp_dram']:>6.0f} {r['exp_math']:>6.0f} {r['comb']:>6.0f} "
                      f"{rp['comb']:>7.0f} | {r['win']:>6.0f} {r['tail']:>5.0f} {r['total']:>6.0f} "
                      f"{r['tok_per_ms']:>7.0f} | {b}")
    print("\n=== combine accumulator L1 (KB per accumulator core; A = 32 accumulators, the kAccMax) ===")
    for name, p in (("Ergo", ERGO), ("GLM-5.3", GLM)):
        for st in STAGES:
            for T in chunks:
                c = combine_l1(p, st, T)
                print(f"{name:8} {st} T {T:>6}: owned {c['o']:>5} maxt {c['maxt']:>3} | sums {c['sums'] / 1024:>6.0f} "
                      f"landing {c['landing'] / 1024:>5.0f} cbs {c['cbs'] / 1024:>3.0f} = {c['total'] / 1024:>6.0f} KB"
                      f" ({100 * c['total'] / L1:>3.0f}% of L1) | chip's sums {c['grid_sums'] / 2**20:>5.1f} MB = "
                      f"{100 * c['grid_sums'] / (CORES * L1):>4.1f}% of the 120-core grid's L1")


if __name__ == "__main__":
    main()
