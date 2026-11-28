#!/usr/bin/env python3
"""cells990.py: the existing dense/arm clip pairs of every cell of task 990, as one pairs file per group
(label dense.mp4 arm.mp4) under /home/smarton/fasth3/data/t990/pairs, in scoring order (order.txt).
A label is <cell>.<group>.<arm>.<seed>; the group names the source task, job type and length."""
import os

D = "/home/smarton/fasth3/data"
P = "/home/smarton/fasth3/private"
OUT = D + "/t990/pairs"
G = []  # (cell, group, [(arm, seed, dense, arm clip)])


def add(cell, group, rows):
    G.append((cell, group, rows))


c = D + "/t979/out/"
case = {4243: "ex2", 4244: "ex3", 4245: "ex6"}
for cell, dirs in (("sol-mystic-i2v-8", ["mystic-i2v-10s-8"]), ("sol-mystic-r2v-8", ["mystic-r2v-10s-8", "mystic-r2v-6s-8"])):
    for d in dirs:
        add(cell, "t979-" + d, [("sol", f"s{s}{case[s]}", f"{c}{d}/dense_s{s}.mp4", f"{c}{d}/sol_s{s}.mp4") for s in case])
c = D + "/t974/out/"
add("sol-lx-image-d1", "t974-i2v-6s", [("def", f"s{s}", f"{c}l/f158_i2v/dense_s{s}.mp4", f"{c}l/f158_i2v/def_s{s}.mp4") for s in (0, 1)])
add("sol-lx-image-d1", "t974-i2v-10s", [("def", f"s{s}", f"{c}k/f243_i2v/dense_s{s}.mp4", f"{c}k/f243_i2v/def_s{s}.mp4") for s in (0, 1)])
for n, L in ((158, "6s"), (243, "10s")):
    add("sol-lx-image-d1", f"t974-fl2v-{L}", [(a, f"s{s}", f"{c}m/f{n}_fl2v/dense_s{s}.mp4", f"{c}m/f{n}_fl2v/{a}_s{s}.mp4") for a in ("d1", "def") for s in (0, 1)])
c = D + "/t972/out/"
for n, L in ((158, "6s"), (243, "10s")):
    add("sol-lx-ref", f"t972-ref-{L}", [("sol", f"s{s}", f"{c}f{n}_ref/dense_s{s}.mp4", f"{c}f{n}_ref/sol_s{s}.mp4") for s in (0, 1)])
c = D + "/t908/out/"
add("sol-hf-image-6s", "t908-fl2v-6s", [("hf3", f"s{s}", f"{c}f158/dense/fl2v_s{s}.mp4", f"{c}f158/hf3/fl2v_s{s}.mp4") for s in (0, 1)])
add("sol-hf-image-6s", "t908-fl2v-10s", [("hf3", f"s{s}", f"{c}f243/dense/fl2v_s{s}.mp4", f"{c}f243/hf3/fl2v_s{s}.mp4") for s in (0, 1)]
    + [("hf3", f"s{s}", f"{c}f243img/dense/fl2v_s{s}.mp4", f"{c}f243img/hf3/fl2v_s{s}.mp4") for s in (2, 3, 4, 5)])
c = D + "/t875/out/eros243f4/"
add("lowres-v1t-10s-4", "t875-t2v-10s", [("k2s23", f"s{s}", f"{c}f4_k0_s{s}.mp4", f"{c}f4_k2s23_s{s}.mp4") for s in range(5)])
add("lowres-v1t-10s-4-first3", "t875-t2v-10s", [("k3s23", f"s{s}", f"{c}f4_k0_s{s}.mp4", f"{c}f4_k3s23_s{s}.mp4") for s in range(5)])
c = D + "/t884/out/"
add("lowres-b7-6s-4", "t884-t2v-6s", [("default", f"s{s}", f"{c}eros158/off_s{s}.mp4", f"{c}eros158/default_s{s}.mp4") for s in (0, 1)])
add("lowres-hf-6s-8", "t884-t2v-6s", [("default", f"s{s}", f"{c}hyperflow158/off_s{s}.mp4", f"{c}hyperflow158/default_s{s}.mp4") for s in (0, 1)])
c = D + "/t875/out/hyperflow243/"
add("lowres-hf-10s-8", "t875-t2v-10s", [("k2s23", f"s{s}", f"{c}f8_k0_s{s}.mp4", f"{c}f8_k2s23_s{s}.mp4") for s in range(5)])
c = D + "/t946/out/f243_t2v/"
add("sol-eros-10s", "t946-v1t-t2v-10s-8", [("sol22", f"s{s}", f"{c}dense_s{s}.mp4", f"{c}sol22_s{s}.mp4") for s in range(5)])
c = D + "/t933/out/default10/clips/"
add("sol-eros-10s", "t933-mystic-i2v-10s-8", [("def", "s0", c + "09_dense.10i.s0.mp4", c + "04_def.10i.s0.mp4"), ("def", "s1", c + "10_dense.10i.s1.mp4", c + "05_def.10i.s1.mp4")])
add("sol-eros-10s", "t933-mystic-t2v-10s-8", [("def", "s0", c + "07_dense.10t.s0.mp4", c + "02_def.10t.s0.mp4"), ("def", "s1", c + "08_dense.10t.s1.mp4", c + "03_def.10t.s1.mp4")])
c = D + "/t908/out/"
for n, L in ((158, "6s"), (243, "10s")):
    add("sol-hf-text", f"t908-t2v-{L}", [("hf3", f"s{s}", f"{c}f{n}/dense/t2v_s{s}.mp4", f"{c}f{n}/hf3/t2v_s{s}.mp4") for s in (0, 1)])
c = P + "/sol-lightx2v-sheet/mp4/"
for n, L in ((158, "6s"), (243, "10s")):
    add("sol-lx-text", f"t941-t2v-{L}", [("d2", f"s{s}", f"{c}f{n}_t2v_s{s}_dense.mp4", f"{c}f{n}_t2v_s{s}_d2.mp4") for s in range(5)])
c = D + "/t979/out/"
for d in ("mystic-i2v-10s-4", "mystic-r2v-10s-4", "mystic-r2v-6s-4", "mystic-t2v-10s-8"):
    cell = "sol-eros-10s" if "t2v" in d else ("sol-mystic-i2v-8" if "i2v" in d else "sol-mystic-r2v-8")
    add(cell, "t979-" + d, [("sol", f"s{s}{case[s]}", f"{c}{d}/dense_s{s}.mp4", f"{c}{d}/sol_s{s}.mp4") for s in case])
c = P + "/lowres-rows-sheet/mp4/eros_f158_sol/"
add("lowres-b7-6s-4", "t832-t2v-6s-solon", [("k2s23", f"s{s}", f"{c}t2v_fox_f4_k0_s{s}.mp4", f"{c}t2v_fox_f4_k2s23_s{s}.mp4") for s in range(5)])

# sulphur's served renders on the F3 boxes (read only): Mystic at 4 and 8 steps, seed 42, fixtures ex1-ex4, with no Sol
# switch in the worker (m4, m8: dense on the tree it served) and with H3_SOL_ATTN=1 (s4, s8: tau 1.13, 3 dense steps).
# ours-s8-ex4-i2v-*_42.mp4 is the clip the user named (case 4, start frame, 8 steps + Sol).
c = "/home/smarton/chili-ours/"
for steps in (8, 4):
    for mode in ("i2v", "r2v", "t2v"):
        for L in ("6s", "10s", "4s"):
            cell = "sol-eros-6s" if L != "10s" else "sol-eros-10s"
            if steps == 8 and mode != "t2v":
                cell = f"sol-mystic-{mode}-8"
            add(cell, f"served-{mode}-{L}-{steps}", [("sol", f"s42{ex}", f"{c}ours-m{steps}-{ex}-{mode}-{L}_42.mp4", f"{c}ours-s{steps}-{ex}-{mode}-{L}_42.mp4") for ex in ("ex4", "ex1", "ex2", "ex3")])
c = D + "/t979/out/"
for d, cell in (("turbo-r2v-10s-4", "sol-eros-10s"), ("turbo-r2v-6s-4", "sol-eros-6s")):
    add(cell, "t979-" + d, [("sol", f"s{s}{e}", f"{c}{d}/dense_s{s}.mp4", f"{c}{d}/sol_s{s}.mp4") for s, e in ((4243, "ex2"), (4244, "ex3"), (4245, "ex6"))])
c = D + "/t927/lp6/"
add("stepcache-h3-6s-text", "t927-t2v-6s", [("cache", f"{ex}s{s}", f"{c}t2v_{ex}_s{s}_off.mp4", f"{c}t2v_{ex}_s{s}_0.06276.mp4") for ex in ("ex1", "ex2") for s in range(5)])

# this task's own renders (run990.sh): Mystic 8 steps on a ref2va pipeline, dense beside Sol (H3_SOL_ATTN=1), fixture 4 first
c = D + "/t990/out/"
for L, cases in (("6s", (("ex4", 42), ("ex4", 43), ("ex5", 42), ("ex6", 42), ("ex1", 43), ("ex2", 43), ("ex3", 43))),
                 ("10s", (("ex4", 42), ("ex4", 43), ("ex5", 42), ("ex6", 42)))):
    for mode in ("i2v", "r2v"):
        d = f"mystic-{mode}-{L}-8"
        add(f"sol-mystic-{mode}-8", f"t990-{mode}-{L}-8", [("sol", f"s{s}{ex}", f"{c}{d}/dense_{ex}_s{s}.mp4", f"{c}{d}/sol_{ex}_s{s}.mp4") for ex, s in cases])
# camera-motion text clips (run990.sh ch6 and cb6; cases-cam.json: a pan, cam1, on even seeds and a tracking shot, cam2, on odd
# ones): HyperFlow 6 s dense beside the served low-res default; the tip's default (low-res and Sol) beside low-res alone (the
# same layout: Sol's first sparse step comes after the low-res steps); base H3 with the step cache off beside its default
for cell, d, arm, a, b, n in (("lowres-hf-6s-8", "hf-t2v-6s-8", "lowres", "dense", "lowres", 6), ("sol-hf-text", "hf-t2v-6s-8", "sol", "lowres", "default", 6),
                              ("stepcache-h3-6s-text", "base-t2v-6s-49", "cache", "full", "default", 4)):
    add(cell, "t990-cam-t2v-6s", [(arm, f"s{s}cam{1 + s % 2}", f"{c}{d}/{a}_cam{1 + s % 2}_s{s}.mp4", f"{c}{d}/{b}_cam{1 + s % 2}_s{s}.mp4") for s in range(n)])

# scoring order: this task's renders of the user's case, then the defaults that are new on the ltx-rt tip, then the rest
FIRST = ["sol-mystic-i2v-8.t990", "sol-mystic-r2v-8.t990", "sol-mystic-i2v-8.served-i2v-6s-8", "sol-mystic-i2v-8.served-i2v-10s-8", "sol-mystic-r2v-8.served-r2v-6s-8",
         "sol-mystic-r2v-8.served-r2v-10s-8", "sol-eros-10s.t979", "sol-eros-10s.t9", "sol-hf-text", "sol-lx-text", "stepcache", "sol-mystic",
         "sol-lx", "sol-hf", "lowres-v1t", "sol-eros-10s.served-i2v", "sol-eros-10s.served-r2v", "sol-eros-6s.served-i2v-6s",
         "sol-eros-6s.served-r2v-6s", "lowres", "sol-eros-10s", "sol-eros-6s.served-t2v-6s"]


def rank(g):
    name = f"{g[0]}.{g[1]}"
    return next((i for i, f in enumerate(FIRST) if name.startswith(f)), len(FIRST))


G.sort(key=rank)

os.makedirs(OUT, exist_ok=True)
order, miss = [], 0
for cell, group, rows in G:
    name = f"{cell}.{group}"
    with open(f"{OUT}/{name}.pairs", "w") as f:
        for arm, seed, dense, clip in rows:
            if not (os.path.exists(dense) and os.path.exists(clip)):
                print("missing:", dense if not os.path.exists(dense) else clip)
                miss += 1
                continue
            f.write(f"{name}.{arm}.{seed} {dense} {clip}\n")
    order.append(name)
open(f"{OUT}/order.txt", "w").write("\n".join(order) + "\n")
print(len(order), "groups,", sum(len(r) for _, _, r in G), "pairs,", miss, "missing")
