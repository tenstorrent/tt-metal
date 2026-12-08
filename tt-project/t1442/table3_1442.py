#!/usr/bin/env python3
"""table3_1442.py: arm L3 of task 1442 (label L at 3 forwards; coordinator's update of 13:00 PST 12-07).

Beside S (served low-step file, one pass of 4), the 49-forward clip and L (4 forwards), per seed from the same
noise: sign-text and leaves flicker, fur, luma and head shift (t1334's rows), the pulse (task 1432's tool, one
still mask over the group), the colour against frame 0 (colour1442.py), the eye dip at the head turn (task 1448's
rule line H, limit -14.4 %), and the device seconds of each timed L3 clip from its record: steady forward x
forwards + set-up + stall + stages = whole clip, the residue named, the gap to 8.0 s and to 10.0 s.
"""
import json
import os

R = "/home/smarton/fasth3/private/eros-adapters"
R22 = "/home/smarton/fasth3/private/fast-vs-full"
D = "/home/smarton/fasth3/data/t1442"
SEEDS = (44, 42, 43)
ARMS = [
    ("S", "srv-ex4fl-10-f4-eu-s{}", R22, "served low-step file, one pass of 4"),
    ("50", "v1n-ex4fl-10-f49-eu-s{}", R22, "50-step file, 49 forwards"),
    ("L", "L-ex4fl-10-f4-eu-s{}", R, "50-step + LightX2V, 4 forwards, speed defaults on"),
    ("L3", "L3-ex4fl-10-f3-eu-s{}", R, "the same load and switches, 3 forwards"),
]
ARM = os.environ.get("ARM3", "L3")   # Ls3 (order of 16:55 PST 12-07): L3 with the attention matmul at hifi2
PF = "c3" if ARM == "L3" else "c" + ARM
if ARM != "L3":
    ARMS.append((ARM, ARM + "-ex4fl-10-f3-eu-s{}", R, "L3 with only MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 (arm Ls's attention matmul)"))
S_CLEAN = 10.18  # S: 9.87 s and 10.48 s, job 454 of task 1422 (TIMES-L.txt)
DIP_LIMIT = -14.4  # task 1448's rule line H


def jsonl(path, key):
    out = {}
    try:
        for line in open(path):
            r = json.loads(line)
            out[key(r)] = r
    except OSError:
        pass
    return out


def timing(arm, fw, seed):
    p = f"{D}/out/{arm}/{arm}-ex4fl-10-f{fw}-eu-s{seed}.json"
    if not os.path.exists(p):
        return None
    j = json.load(open(p))
    if "render_s" not in j:
        return None
    st, sec = j["step_s"], j["sections_s"]
    med = min(st[1:])  # the lowest of the later forwards: a median is itself a stalled value when two of them stall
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


def f(v, spec="6.3f"):
    return format(v, spec) if isinstance(v, (int, float)) else format("-", ">" + spec.split(".")[0].lstrip("+"))


def main():
    rr = {R: jsonl(f"{R}/rows.jsonl", lambda r: r["name"]), R22: jsonl(f"{R22}/rows.jsonl", lambda r: r["name"])}
    col = jsonl(f"{R}/colour.jsonl", lambda r: (r["arm"], r["seed"]))
    col.update(jsonl(f"{R}/colour3.jsonl", lambda r: (r["arm"], r["seed"])))
    dip = {}
    try:
        for line in open(f"{R}/headturn/dip3.txt" if ARM == "L3" else f"{R}/headturn/dip-{ARM}.txt"):
            if line.startswith("JSON "):
                dip = json.loads(line[5:])
    except OSError:
        pass
    print(f"Arm {ARM}: ErosMax 50-step file + LightX2V x1.0 at 3 Euler forwards (arm L's load and switches"
          + ("" if ARM == "L3" else ", attention matmul at hifi2") + "), hedgehog ex4 first+last,")
    print("10 s = 243 frames, 1344x768, blx04, tree ltx-rt 74d30a3909cd, the same start noise per seed, the same raw export for every arm")
    for a, _p, _f, t in ARMS:
        print(f"  {a:3} {t}")
    for seed in SEEDS:
        pulse = jsonl(f"{R}/pulse/{PF}-s{seed}-rows.jsonl", lambda r: r["name"])
        if not pulse:
            pulse = jsonl(f"{R}/pulse/s{seed}-rows.jsonl", lambda r: r["name"])
        print(f"\nseed {seed}: flicker (sign 1150,300,192; leaves 0,270,192), pulse amp (shared still mask), fur hair/edge against the picture,")
        print("  luma against the picture, head shift in frames 1-8 (px), last frame against the last picture")
        print(f"  {'arm':3} {'sign':>6} {'leaves':>6} {'pulse':>6} {'hair8':>6} {'hair24':>6} {'hair120':>7} {'edge24':>6} {'luma8':>6} {'luma24':>6} {'luma120':>7} {'head':>5} {'sink':>5} {'lastdB':>6}")
        for a, pat, folder, _t in ARMS:
            n = pat.format(seed)
            r = rr[folder].get(n + "-raw")
            if not r:
                print(f"  {a:3} no rows yet")
                continue
            pu = (pulse.get(n) or {}).get("still", {}).get("amp")
            fu, lu, hd = r["fur"], r["luma"], r["head"]
            print(f"  {a:3} {f(r['flicker']['sign'])} {f(r['flicker']['leaves'])} {f(pu, '+6.3f')} {f(fu['8']['hair'])} {f(fu['24']['hair'])} {f(fu['120']['hair'], '7.3f')}"
                  f" {f(fu['24']['edge'])} {f(lu['8'], '+6.2f')} {f(lu['24'], '+6.2f')} {f(lu['120'], '+7.2f')} {f(hd['max_1_8'], '5.1f')} {f(hd['sink'], '5.0f')} {f(r.get('last_psnr'), '6.2f')}")
        print("  colour: saturation and chroma against the clip's own frame 0 (frames 4, 8, 24, 120), and frame 0 against the picture")
        print(f"  {'arm':3} {'sat0/pic':>8} {'sat4':>7} {'sat8':>7} {'sat24':>7} {'sat120':>7} {'chr8':>7} {'chr24':>7} {'chr120':>7}")
        for a, _pat, _folder, _t in ARMS:
            c = col.get((a, seed))
            if not c:
                print(f"  {a:3} no colour row")
                continue
            s0, c0 = c["sat"]["0"], c["chroma"]["0"]
            print(f"  {a:3} {s0 / c['pic_sat']:8.3f} " + " ".join(f"{c['sat'][k] / s0 - 1:+7.1%}" for k in ("4", "8", "24", "120")) + " "
                  + " ".join(f"{c['chroma'][k] / c0 - 1:+7.1%}" for k in ("8", "24", "120")))
    print(f"\nhead turn (task 1448's rule line H: eye detail against the picture, dip at the move; limit {DIP_LIMIT} % mean move)")
    for a in ("S", "F", "50", "L", "Lo", "L3") + (() if ARM == "L3" else (ARM,)):
        d = dip.get(a)
        if not d:
            continue
        per = " ".join(f"s{s} {d['s' + str(s)]['move']:+6.1f} % at {d['s' + str(s)]['move_at']}" for s in SEEDS if "s" + str(s) in d)
        mm = d.get("mean_move")
        print(f"  {a:3} {per} | mean {f(mm, '+6.1f')} %" + ("" if mm is None else ("  within the limit" if mm >= DIP_LIMIT else "  past the limit")))
    print(f"\ndevice seconds of each timed {ARM} clip (its record; a forward over 1.25 x the steady one is named a stall)")
    print(f"  {'seed':>4} {'whole':>6} {'steady':>6} {'x3':>6} {'set-up':>6} {'stall':>6} {'tail':>5} {'text':>5} {'pic':>5} {'audio':>5} {'decode':>6} {'other':>6} {'residue':>7} {'load1':>5}  forwards")
    cl = []
    for seed in SEEDS:
        t = timing(ARM, 3, seed)
        if not t:
            print(f"  {seed:4} no clip record yet")
            continue
        cl.append(t)
        print(f"  {seed:4} {t['whole']:6.2f} {t['med']:6.3f} {3 * t['med']:6.2f} {t['setup']:6.2f} {t['stall']:6.2f} {t['tail']:5.2f} {t['enc']:5.2f} {t['pic']:5.2f} {t['audio']:5.2f}"
              f" {t['dec']:6.2f} {t['other']:6.2f} {t['residue']:+7.3f} {f(t['load1'], '5.1f')}  " + " ".join(f"{x:.2f}" for x in t["steps"]))
    if cl:
        best = min(cl, key=lambda t: t["stall"])
        tl = [timing("L", 4, s) for s in SEEDS]
        tl = [t for t in tl if t]
        lbest = min(tl, key=lambda t: t["stall"]) if tl else None
        print(f"  reconcile (least-stalled clip): {best['med']:.3f} s x 3 forwards = {3 * best['med']:.2f} s + set-up {best['setup']:.2f} + stall {best['stall']:.2f} + tail {best['tail']:.2f}"
              f" + text {best['enc']:.2f} + picture encode {best['pic']:.2f} + audio {best['audio']:.2f} + decode {best['dec']:.2f} + other {best['other']:.2f}"
              f" = {best['whole'] - best['residue']:.2f} s against {best['whole']:.2f} s whole clip, residue {best['residue']:+.3f} s")
        c3 = best["clean"]
        t3 = [t for t in (timing("L3", 3, s) for s in SEEDS) if t] if ARM != "L3" else []
        if t3:
            b3 = min(t3, key=lambda t: t["stall"])
            print(f"  against L3 (least-stalled clip {b3['clean']:.2f} s, steady forward {b3['med']:.3f} s, job of 15:1x PST): whole clip {c3 - b3['clean']:+.2f} s,"
                  f" forward {best['med'] - b3['med']:+.3f} s x 3 = {3 * (best['med'] - b3['med']):+.2f} s; S in the coordinator's order: 9.75 s ({c3 - 9.75:+.2f} s)")
        print(f"  gap: {ARM} without stalls {c3:.2f} s; against the 8.0 s target {c3 - 8.0:+.2f} s; against the 10.0 s one stream box needs {c3 - 10.0:+.2f} s;"
              f" against S as served ({S_CLEAN} s) {c3 - S_CLEAN:+.2f} s" + (f"; against L ({lbest['clean']:.2f} s) {c3 - lbest['clean']:+.2f} s" if lbest else ""))
        if c3 > 8.0:
            print(f"  open cuts toward 8.0 s (estimates from this record, not measured): decode {best['dec']:.2f} s and text {best['enc']:.2f} s are the stages left;"
                  f" one forward less would save {best['med']:.2f} s")


main()
