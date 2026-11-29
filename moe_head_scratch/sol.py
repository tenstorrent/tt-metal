"""Matmul time vs Marko's SOL per phase: python3 sol.py CSV MODEL TOKENS DUMPLOG
MODEL: kimi_k3 | glm53. DUMPLOG: the hx.sh log of the same run with MOE_HEAD_L1_DUMP=1 (pass widths).
Per core (TRISC_0 = unpack): router (SE-RTRMM), gate / up chunks (SE-GU: span, x / W waits), down passes (SE-DP: span,
W / h waits). Cycles a 32x32x32 tile multiply = busy / tiles; HiFi2 peak is 32 (HiFi3 48)."""
import ast, collections, csv, re, statistics as st, sys

csv_path, model, T, dump = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
M = {
    "kimi_k3": dict(E=896, H=7168, Hr=3584, Is=6144, latent=True),
    "glm53": dict(E=256, H=6144, Hr=0, Is=2048, latent=False),
}[model]
TP = SP = 4
q = T // SP
H, Is, Hr, E = M["H"], M["Is"], M["Hr"], M["E"]
CLK = 1350.0
peak = 120 * 4096 * CLK * 1e6  # LoFi FLOP/s a chip
mus = lambda flop, fid: flop * fid / peak * 1e6
sol = {
    "router": mus(2 * q * (H // TP) * E, 3),
    "gate/up": mus(2 * q * H * (2 * Is // TP) + (2 * q * H * (Hr // TP) if M["latent"] else 0), 2),
    "down": mus(2 * q * (Is // TP) * H, 2),
}

line = [l for l in open(dump, errors="ignore") if "L1DUMP pairs" in l][-1]
gate_up = ast.literal_eval(re.search(r"gate_up (\[\[.*?\]\]) down", line).group(1))
down = ast.literal_eval(re.search(r"down (\[\[.*?\]\])", line).group(1))
lay = [l for l in open(dump, errors="ignore") if re.search(r"row_tiles_per_core \d+", l)]
rtpc = int(re.search(r"row_tiles_per_core (\d+)", lay[-1]).group(1)) if lay else 2
K = H // 32  # gate / up K (all of x)
Kd = Is // TP // 32  # down K

f = open(csv_path)
next(f)
rows = [r for r in csv.DictReader(f, skipinitialspace=True) if r["RISC processor type"] == "TRISC_0"]
run = max(int(r["run host ID"]) for r in rows if r["zone name"] == "SE-GU")
rows = [r for r in rows if int(r["run host ID"]) == run]
C = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    k = (r["PCIe slot"], int(r["core_x"]), int(r["core_y"]))
    z, t = r["zone name"], r["type"]
    if z in ("SE-GU", "SE-DP", "SE-RTRMM"):
        C[k][z + t].append(int(r["time[cycles since reset]"]))
    elif z in ("SE-GUXW", "SE-GUWW", "SE-DPWW", "SE-DPHW"):
        C[k][z].append(int(r["data"]))
xs = collections.defaultdict(set)  # (physical x: the harvested column differs a chip)
for k, v in C.items():
    if v["SE-GUZONE_START"]:
        xs[k[0]].add(k[1])
col = {(chip, x): i for chip, chip_xs in xs.items() for i, x in enumerate(sorted(chip_xs))}


def spans(v, z):
    return [(e - s) / CLK for s, e in zip(v[z + "ZONE_START"], v[z + "ZONE_END"])]


per_chip = collections.defaultdict(lambda: collections.defaultdict(list))
for k, v in C.items():
    if not v["SE-GUZONE_START"]:
        continue
    c = col[(k[0], k[1])]
    chunks = len(v["SE-GUZONE_START"])
    gu = sum(spans(v, "SE-GU"))
    gxw, gww = sum(v["SE-GUXW"]) / CLK, sum(v["SE-GUWW"]) / CLK
    dp = sum(spans(v, "SE-DP"))
    dww, dhw = sum(v["SE-DPWW"]) / CLK, sum(v["SE-DPHW"]) / CLK
    rt = sum(spans(v, "SE-RTRMM"))
    gu_tiles = chunks * rtpc * K * sum(gate_up[c])
    dn_tiles = chunks * rtpc * Kd * sum(down[c]) // max(1, 1)
    d = per_chip[k[0]]
    d["router"].append(rt)
    d["gu_span"].append(gu)
    d["gu_wait"].append(gxw + gww)
    d["gu_xw"].append(gxw)
    d["gu_ww"].append(gww)
    d["gu_busy"].append(gu - gxw - gww)
    d["gu_cyc"].append((gu - gxw - gww) * CLK / gu_tiles)
    d["dn_span"].append(dp)
    d["dn_wait"].append(dww + dhw)
    d["dn_busy"].append(dp - dww - dhw)
    d["dn_cyc"].append((dp - dww - dhw) * CLK / dn_tiles if dn_tiles else 0)
    d["chunks"].append(chunks)
slow = max(per_chip, key=lambda s: st.median(per_chip[s]["gu_span"]) + st.median(per_chip[s]["dn_span"]))
d = per_chip[slow]
med = lambda key: st.median(d[key])
mx = lambda key: max(d[key])
cores = len(d["gu_span"])
tot_gu = rtpc * K * sum(map(sum, gate_up)) * len(gate_up[0]) // len(gate_up[0])
print(f"{model} {T}: chip {slow}, {cores} matmul cores, row_tiles_per_core {rtpc}, chunks {int(med('chunks'))}")
print(
    f"  SOL (120 cores): router {sol['router']:.0f}  gate/up{'+latent' if M['latent'] else ''} {sol['gate/up']:.0f}  down {sol['down']:.0f} us"
)
print(f"  router  span med {med('router'):.0f} max {mx('router'):.0f} us  -> x SOL {mx('router')/sol['router']:.2f}")
print(
    f"  gate/up span max {mx('gu_span'):.0f} (x SOL {mx('gu_span')/sol['gate/up']:.2f}); busy med {med('gu_busy'):.0f} max {mx('gu_busy'):.0f}; "
    f"waits med x {med('gu_xw'):.0f} W {med('gu_ww'):.0f}; cycles/tile med {med('gu_cyc'):.1f}"
)
print(
    f"  down    span max {mx('dn_span'):.0f} (x SOL {mx('dn_span')/sol['down']:.2f}); busy med {med('dn_busy'):.0f} max {mx('dn_busy'):.0f}; "
    f"waits med {med('dn_wait'):.0f}; cycles/tile med {med('dn_cyc'):.1f}"
)
# the gap: cores (110 / 120), column imbalance (max / mean tiles), per-tile efficiency (cycles / 32), waits
widths = [sum(w) for w in gate_up]
imb = max(widths) / (sum(widths) / len(widths))
print(f"  gate/up widths a column {widths}: imbalance x{imb:.2f}; cores x{120/cores*1.0:.2f}")
