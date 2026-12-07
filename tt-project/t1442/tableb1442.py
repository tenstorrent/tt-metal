#!/usr/bin/env python3
"""tableb1442.py [PULSE-ROWS.jsonl]: the one-switch arms of label L (task 1442, order of 12:52 PST 12-07).

Per arm: sign-text and leaves flicker (t1334's rows) on seeds 44 and 42 from the same noise, the share of the
gap between L (the four speed defaults on) and Lo (the four off) that the one switch closes, the pulse on seed
44 (task 1432's tool, one still mask over the group), and the device seconds of each timed clip from its record:
steady forward (lowest of forwards 2-4), set-up (forward 1 less a steady one), the stages, the residue, a
forward over 1.25 x that named as a stall, and the gap to 8.0 s and to 10.0 s.
"""
import json
import os
import statistics
import sys

R = "/home/smarton/fasth3/private/eros-adapters"
R22 = "/home/smarton/fasth3/private/fast-vs-full"
D = "/home/smarton/fasth3/data/t1442"
ARMS = [
    ("S", "srv-ex4fl-10-f4-eu-s{}", R22, "served low-step file, one pass of 4"),
    ("50", "v1n-ex4fl-10-f49-eu-s{}", R22, "50-step file, 49 forwards"),
    ("L", "L-ex4fl-10-f4-eu-s{}", R, "50-step + LightX2V 4, the four speed defaults on"),
    ("Ls", "Ls-ex4fl-10-f4-eu-s{}", R, "L with the attention matmul at hifi2 (MINIMAX_H3_SDPA_MM_FIDELITY)"),
    ("Lf", "Lf-ex4fl-10-f4-eu-s{}", R, "L with the feed-forward matmul at hifi2 (MINIMAX_H3_FF_UP_MM_FIDELITY)"),
    ("La", "La-ex4fl-10-f4-eu-s{}", R, "L with the all-gather matmul accurate (MINIMAX_H3_AGMM_MODE)"),
    ("Lv", "Lv-ex4fl-10-f4-eu-s{}", R, "L with decode overlap 64 (H3_VAE_TILE_OVERLAP)"),
    ("Lo", "Lo-ex4fl-10-f4-eu-s{}", R, "the four off (and step cache, assemble-beside-decode off)"),
]
S_CLEAN = 10.18  # S: 9.87 s and 10.48 s, job 454 of task 1422 (TIMES-L.txt)


def rows(folder):
    out = {}
    try:
        for line in open(f"{folder}/rows.jsonl"):
            r = json.loads(line)
            out[r["name"]] = r
    except OSError:
        pass
    return out


def timing(arm, seed):
    p = f"{D}/out/{arm}/{arm}-ex4fl-10-f4-eu-s{seed}.json"
    if not os.path.exists(p):
        return None
    j = json.load(open(p))
    st, sec = j["step_s"], j["sections_s"]
    med = min(st[1:])  # the lowest of forwards 2-4: a median is itself a stalled value when two of them stall
    stall = sum(max(0.0, x - med) for x in st[1:] if x > 1.25 * med)
    setup = st[0] - med
    if setup > 0.25 * med:  # forward 1 stalled too: set-up as L's clean clip has it
        stall, setup = stall + setup - 0.09, 0.09
    tail = sec["denoising"] - sum(st)
    other = j["render_s"] - sum(sec.values())
    recon = med * len(st) + setup + stall + tail + sec["encoder"] + sec["vae_encode"] + sec["audio"] + sec["vae"] + other
    return dict(whole=j["render_s"], steps=st, med=med, setup=setup, stall=stall, tail=tail, enc=sec["encoder"], pic=sec["vae_encode"],
                audio=sec["audio"], dec=sec["vae"], other=other, residue=j["render_s"] - recon, clean=j["render_s"] - stall,
                load1=(j.get("host") or {}).get("load1"), dev=(j.get("decode_profile") or {}).get("device"))


def main():
    rr = {R: rows(R), R22: rows(R22)}
    pulse = {}
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        for line in open(sys.argv[1]):
            r = json.loads(line)
            pulse[r["name"]] = r
    print("One-switch arms of L: ErosMax 50-step file + LightX2V x1.0, 4 Euler forwards, hedgehog ex4 first+last, 10 s = 243 frames,")
    print("1344x768, blx04, tree ltx-rt 74d30a3909cd, the same start noise per seed, the same raw export for every arm (x264 veryfast crf 17 mbtree=0)")
    for a, _p, _f, t in ARMS:
        print(f"  {a:3} {t}")
    fl = {}
    for seed in (44, 42):
        print(f"\nflicker, seed {seed} (t1334 rows: sign 1150,300,192; leaves 0,270,192)" + ("; pulse amp (pulse1432.py.used, shared still mask)" if seed == 44 else ""))
        print(f"  {'arm':3} {'sign':>6} {'leaves':>6} {'gap closed sign':>16} {'leaves':>7}" + (f" {'pulse':>6} {'of S':>5}" if seed == 44 else ""))
        for a, pat, folder, _t in ARMS:
            r = rr[folder].get(pat.format(seed) + "-raw")
            if r:
                fl[a, seed] = (r["flicker"]["sign"], r["flicker"]["leaves"])
        for a, pat, folder, _t in ARMS:
            if (a, seed) not in fl:
                print(f"  {a:3} no clip")
                continue
            sg, lv = fl[a, seed]
            cl = ""
            if ("L", seed) in fl and ("Lo", seed) in fl and a not in ("S", "50"):
                (ls, ll), (os_, ol) = fl["L", seed], fl["Lo", seed]
                cl = f" {100 * (ls - sg) / (ls - os_):15.0f}% {100 * (ll - lv) / (ll - ol):6.0f}%"
            else:
                cl = f" {'':16} {'':7}"
            pu = ""
            if seed == 44:
                p, ps = pulse.get(pat.format(seed)), pulse.get("srv-ex4fl-10-f4-eu-s44")
                pu = f" {p['still']['amp']:6.3f} {p['still']['amp'] / ps['still']['amp']:5.2f}" if p and ps else "      -     -"
            print(f"  {a:3} {sg:6.3f} {lv:6.3f}{cl}{pu}")
    print("\ndevice seconds per timed clip (s44 = the first timed clip of its process, left out of a mean by addendum A5; s42 = the second)")
    print(f"  {'clip':8} {'whole':>6} {'forwards':28} {'steady':>6} {'set-up':>6} {'stall':>6} {'enc':>5} {'pict':>5} {'audio':>5} {'decode':>6} {'(dev)':>6} {'other':>5} {'residue':>7} {'no-stall':>8} {'load1':>5}")
    tm = {}
    for a in ("L", "Ls", "Lf", "La", "Lv", "Lo"):
        for seed in (44, 42):
            t = timing(a, seed)
            if not t:
                continue
            tm[a, seed] = t
            print(f"  {a + '-s' + str(seed):8} {t['whole']:6.2f} {' + '.join(f'{x:.2f}' for x in t['steps']):28} {t['med']:6.3f} {t['setup']:6.2f} {t['stall']:6.2f} {t['enc']:5.2f} {t['pic']:5.2f} "
                  f"{t['audio']:5.2f} {t['dec']:6.2f} {t['dev'] or 0:6.2f} {t['other'] + t['tail']:5.2f} {t['residue']:7.2f} {t['clean']:8.2f} {t['load1'] or 0:5.0f}")
    print("  reconcile: steady forward x 4 + set-up + stall + encoder + pictures + audio + decode + other (with the denoise tail) = whole; residue as shown.")
    print("  no-stall = whole less the stall seconds (an estimate where a stall is named, measured where it is 0).")
    base = tm.get(("L", 42))
    if base:
        print(f"\ncost of turning one default off, against L's clean clip (s42, {base['clean']:.2f} s; steady forward {base['med']:.3f} s, decode {base['dec']:.2f} s); S as served {S_CLEAN:.2f} s")
        print(f"  {'arm':3} {'clip':>5} {'no-stall s':>10} {'against L':>9} {'in forwards':>11} {'in decode':>9} {'to 8.0 s':>8} {'to 10.0 s':>9} {'measured?':>10}")
        for a in ("L", "Ls", "Lf", "La", "Lv", "Lo"):
            best = None
            for seed in (42, 44):
                t = tm.get((a, seed))
                if t and (best is None or t["stall"] < best[1]["stall"] - 0.05):
                    best = (seed, t)
            if not best:
                continue
            seed, t = best
            print(f"  {a:3} {'s' + str(seed):>5} {t['clean']:10.2f} {t['clean'] - base['clean']:+9.2f} {(t['med'] - base['med']) * 4:+11.2f} {t['dec'] - base['dec']:+9.2f} "
                  f"{t['clean'] - 8.0:+8.2f} {t['clean'] - 10.0:+9.2f} {'clean clip' if t['stall'] < 0.05 else 'stall taken out':>10}")


if __name__ == "__main__":
    main()
