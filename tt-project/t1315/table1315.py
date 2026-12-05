#!/usr/bin/env python3
"""Task 1315: table and page of the blur arms (ErosMax v1t and old Eros q7a, 10 s first+last-frame clips, 4 steps).

Reads what post1315.sh wrote under /home/smarton/fasth3/private/blur-4step (perframe and bands outputs per clip,
rows.jsonl, pairs.jsonl, bg/rows.jsonl, vb/*.log) and the clip records of the device jobs, and writes TABLE-BLUR.txt
and page.html there. `--brief` prints one line per arm instead. Verdicts follow RULE-BLUR.txt (line 1.40, raw export).
"""
import hashlib
import json
import re
import sys
import time
from pathlib import Path

R = Path("/home/smarton/fasth3/private/blur-4step")
O = Path("/home/smarton/fasth3/data/t1315/out")
CHAT = Path("/home/smarton/chat-run")
SEEDS = (44, 42, 43)
LINE, BUDGET = 1.40, 8.0
FR = (8, 24, 120)
ARMS = [  # cell, label, arm, what runs
    ("erosmax-served", "v1t", "sv", "as served for streams: one pass, 4 Euler forwards (serving adds the sharpen at export)"),
    ("erosmax-refine", "v1t", "r347", "served + 1 full-size refine forward from sigma 0.347"),
    ("erosmax-refine", "v1t", "r533", "served + 1 full-size refine forward from sigma 0.533"),
    ("erosmax-refine", "v1t", "r3", "served + the card's second pass at full size: 3 forwards from 0.3 denoise"),
    ("erosmax-lcm4", "v1t", "lcm4", "4 forwards with the LCM step"),
    ("erosmax-8fwd", "v1t", "e8", "8 Euler forwards, one pass (reference, not a stream candidate)"),
    ("erosmax-card", "v1t", "c8", "the card's one-pass line: 8 LCM forwards"),
    ("erosmax-card", "v1t", "2p4", "two passes: 4 small LCM + learned upscale + 3 full LCM (the chat's rows; cross-check)"),
    ("erosmax-matmul", "v1tm", "sv", "served arm with the tree's own matmul settings for v1t (higher fidelity)"),
    ("erosmax-matmul", "v1tm", "e8", "8 Euler forwards with the tree's own matmul settings"),
    ("erosmax-matmul", "v1tm", "r347", "refine from 0.347 with the tree's own matmul settings"),
    ("olderos-served", "q7a", "sv", "as served for streams: one pass, 4 forwards on its own grid, Euler, no sharpen"),
    ("olderos-refine", "q7a", "p30", "served + 1 forward from grid point 30 (sigma 0.444), by a driver hook"),
    ("olderos-refine", "q7a", "p31", "served + 1 forward from grid point 31 (sigma 0.279), by a driver hook"),
    ("olderos-refine", "q7a", "p28", "served + 1 forward from grid point 28 (sigma 0.631), by a driver hook"),
    ("olderos-card", "q7a", "e8", "the card's line: 8 Euler forwards, shift 12/3"),
    ("olderos-hifi", "q7ah", "sv", "served arm with higher-fidelity matmuls (extra row)"),
    ("olderos-hifi", "q7ah", "e8", "8 forwards with higher-fidelity matmuls (extra row)"),
    ("olderos-hifi", "q7ah", "p30", "refine from point 30 with higher-fidelity matmuls (extra row)"),
]
LOAD = {
    "v1t": "v1t.safetensors, layout comfy_pruned, H3_SOL_ATTN=0, serving's matmul keys (QKV hifi2, AGMM balanced, FF_UP lofi, SDPA lofi), MINIMAX_H3_DYNAMIC_LENGTH=0",
    "v1tm": "v1t.safetensors, layout comfy_pruned, H3_SOL_ATTN=0, no matmul keys (the tree's own defaults for this file), MINIMAX_H3_DYNAMIC_LENGTH=0",
    "q7a": "q7a.safetensors, layout comfy_pruned, MINIMAX_H3_LOWRES_STEPS=0, H3_SOL_ATTN=0, MINIMAX_H3_DYNAMIC_LENGTH=0 (matmuls: the tree's pruned-file speed defaults)",
    "q7ah": "q7a.safetensors as above plus QKV, FF_UP and SDPA matmuls hifi2 and MINIMAX_H3_AGMM_MODE=accurate",
}
CHATROWS = [("ttc", "TT Console LightX2V (console-row; Console's own encode)"), ("sem", "chat: ErosMax through the stream path (served shape, with sharpen)"),
            ("soe", "chat: old Eros through the stream path"), ("em4", "chat: ErosMax two passes 4+3, first+last frame"),
            ("em", "chat: ErosMax two passes 8+3, start picture"), ("oe4", "chat: old Eros 4 forwards")]


def name(label, arm, seed):
    return f"{label}-ex4fl-10-{arm}-s{seed}"


def jl(path, key):
    out = {}
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                out[row[key]] = row
    return out


def pf(stem):
    p = R / "pf" / f"{stem}.txt"
    if not p.exists():
        return None
    out = {}
    for line in p.read_text().splitlines():
        m = re.match(r"\S+ frames (\d+) still ([\d.]+)% flicker ([\d.]+)", line.strip())
        if m:
            out["flicker"] = float(m.group(3))
        m = re.match(r"\s*(frame|detail|luma)\s*:\s*(.*)", line)
        if m:
            out[m.group(1)] = [float(x) for x in m.group(2).split()]
    if "frame" not in out or "detail" not in out or "flicker" not in out:
        return None
    at = {int(f): i for i, f in enumerate(out["frame"])}
    out["d"] = {f: out["detail"][at[f]] for f in (0, 8, 24, 120) if f in at}
    return out if all(f in out["d"] for f in FR) else None


def bd(stem):
    p = R / "bd" / f"{stem}.txt"
    if p.exists():
        for line in p.read_text().splitlines():
            m = re.match(r"\s*finest\s+(.*)", line)
            if m:
                return {int(f): float(v) for f, v in re.findall(r"f(\d+)\s+([\d.]+)", m.group(1))}
    return None


def rec(label, arm, seed):
    p = O / label / f"{name(label, arm, seed)}.json"
    return json.loads(p.read_text()) if p.exists() else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def f2(v, nd=2):
    return "-" if v is None else f"{v:.{nd}f}"


def tri(d):
    return "/".join(f2(d.get(f) if d else None) for f in FR)


def times(r):
    steps, sec = r["step_s"], r["sections_s"]
    return {"clip": r["render_s"], "text": sec["encoder"], "picture": sec["vae_encode"], "forwards": sum(steps),
            "other": sec["denoising"] - sum(steps), "sound": sec["audio"], "decode": sec["vae"],
            "residue": r["render_s"] - sum(sec.values()), "dd": sec["denoising"] + sec["vae"], "n": len(steps),
            "load1": (r.get("host") or {}).get("load1")}


ROWS = jl(R / "rows.jsonl", "name")


def arm_stats(label, arm):
    """Per seed and mean rows of one arm; None when no clip of it is measured."""
    st = {"seeds": {}, "t": []}
    for s in SEEDS:
        n = name(label, arm, s)
        p, ps = pf(n), pf(n + ".sharp")
        if p:
            st["seeds"][s] = {"raw": p["d"], "sharp": ps["d"] if ps else None, "fin": bd(n), "flicker": p["flicker"],
                              "sflicker": ps["flicker"] if ps else None, "row": ROWS.get(n)}
        r = rec(label, arm, s)
        if r:
            st["rec"] = st.get("rec") or r
            if r.get("timed"):
                st["t"].append(times(r))
    if not st["seeds"]:
        return None
    v = list(st["seeds"].values())
    st["raw"] = {f: mean(x["raw"][f] for x in v) for f in FR}
    st["sharp"] = {f: mean(x["sharp"][f] if x["sharp"] else None for x in v) for f in FR}
    st["fin"] = {f: mean((x["fin"] or {}).get(f) for x in v) for f in FR}
    st["flicker"] = mean(x["flicker"] for x in v)
    st["spread"] = max(x["flicker"] for x in v) - min(x["flicker"] for x in v)
    st["dd"] = mean(t["dd"] for t in st["t"])
    return st


def verdict(st, base):
    if len(st["seeds"]) < 3:
        return f"not judged ({len(st['seeds'])} of 3 seeds)"
    raw = all(st["raw"][f] >= LINE for f in FR)
    sharp = all(st["sharp"][f] is not None and st["sharp"][f] >= LINE for f in FR)
    low = min(FR, key=lambda f: st["raw"][f])
    parts = [f"detail raw {'reaches' if raw else 'misses'} {LINE:.2f} (lowest {st['raw'][low]:.2f} at frame {low})"]
    if not raw:
        parts.append("with the sharpen it reaches the line: reaches it only with the sharpen, not a pass" if sharp else "misses with the sharpen too")
    fl = None
    if base and len(base["seeds"]) == 3:
        lim = base["flicker"] + base["spread"]
        fl = st["flicker"] <= lim + 1e-9
        parts.append(f"flicker {st['flicker']:.3f} against served {base['flicker']:.3f} + spread {base['spread']:.3f}: {'not more' if fl else 'MORE'}")
    else:
        parts.append("flicker: no served arm on three seeds to compare")
    tm = None
    if st["dd"] is not None:
        tm = st["dd"] <= BUDGET
        parts.append(f"denoise + decode {st['dd']:.2f} s: " + ("inside 8.0 s" if tm else f"over 8.0 s by {st['dd'] - BUDGET:.2f} s"))
    else:
        parts.append("no timed clip")
    head = "PASS on rows (crops by eye in the hand-off)" if raw and fl and tm else "MISS"
    return head + ": " + "; ".join(parts)


def chat_stats(tag):
    v = {s: pf(f"{tag}-s{s}") for s in SEEDS}
    v = {s: p for s, p in v.items() if p}
    if not v:
        return None
    return {"seeds": v, "d": {f: mean(p["d"][f] for p in v.values()) for f in (0,) + FR if all(f in p["d"] for p in v.values())},
            "flicker": mean(p["flicker"] for p in v.values()),
            "fin": {f: mean((bd(f"{tag}-s{s}") or {}).get(f) for s in v) for f in FR}}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing"


def vb(n):
    p = R / "vb" / f"{n}.log"
    if p.exists():
        for line in p.read_text().splitlines():
            if "VB {" in line:
                d = json.loads(line[line.index("VB {") + 3:])
                d = d.get("scores", d)
                return {k: d[k] for k in ("subject_consistency", "background_consistency", "imaging_quality") if isinstance(d.get(k), (int, float))}
    return None


def main():
    brief = "--brief" in sys.argv
    stats = {(l, a): arm_stats(l, a) for _, l, a, _ in ARMS}
    base = {"v1t": stats[("v1t", "sv")], "v1tm": stats[("v1t", "sv")], "q7a": stats[("q7a", "sv")], "q7ah": stats[("q7a", "sv")]}
    con = chat_stats("ttc")
    if brief:
        if con:
            print(f"console detail 8/24/120 {tri(con['d'])} flicker {f2(con['flicker'], 3)} ({len(con['seeds'])} seeds)")
        for cell, l, a, _ in ARMS:
            st = stats[(l, a)]
            if st:
                print(f"{cell} {l} {a} detail 8/24/120 {tri(st['raw'])} | {tri(st['sharp'])} flicker {f2(st['flicker'], 3)} dn+dec {f2(st['dd'])} s ({len(st['seeds'])} seeds)")
        return
    os_env = time.strftime("%Y-%m-%d %H:%M PST", time.localtime())
    L = []
    L += ["TABLE-BLUR: Eros-family 10 s first+last-frame clips at 4 steps, device arms on blx04 (task 1315)", f"written {os_env}", ""]
    L += [f"The line: perframe.py detail {LINE:.2f} or better at frames 8, 24 and 120 (true units; tools fixed 02:50 PST 12-05), mean of seeds 44, 42, 43,",
          "judged on the raw export (x264 veryfast crf 17, mbtree=0, from lossless frames). The sharpened export (unsharp=5:5:0.5:5:5:0) is a measure, never the fix.",
          "Tree: ltx-rt f08d45a1ebf1 as built (task 1140's build e73131f2687c). Case ex4: 1344x768, 243 frames, start and last picture, same start noise per seed in every arm.",
          "Not applied to these frames (serving adds them after the model): ToneHold (16 frames) and the frame-0 pin. No person has watched these clips.", ""]
    for t in ("perframe.py", "bands.py"):
        p = CHAT / t
        mt = time.strftime("%m-%d %H:%M:%S PST", time.localtime(p.stat().st_mtime)) if p.exists() else "-"
        L.append(f"tool {t}: sha256 {sha(p)} file time {mt}")
    L += ["", "== 1. Rows (detail = perframe.py; finest = bands.py finest band; luma = frame mean minus the start picture's; last = last frame against the last picture) ==",
          f"{'cell':<16}{'arm':<10}{'seed':<5}{'detail raw 8/24/120':<21}{'with sharpen':<17}{'finest 8/24/120':<17}{'luma 8/120':<13}{'flicker':<8}{'sharp fl':<9}{'sign':<7}{'leaves':<7}{'last PSNR/luma'}"]

    def line(cell, arm, seed, raw, sharp, fin, row, fl, sfl):
        lu = (row or {}).get("luma") or {}
        fk = (row or {}).get("flicker") or {}
        last = f"{f2((row or {}).get('last_psnr'), 1)}/{f2((row or {}).get('last_luma'))}"
        return (f"{cell:<16}{arm:<10}{str(seed):<5}{tri(raw):<21}{tri(sharp):<17}{tri(fin):<17}{f2(lu.get('8'), 1) + '/' + f2(lu.get('120'), 1):<13}"
                f"{f2(fl, 3):<8}{f2(sfl, 3):<9}{f2(fk.get('sign'), 2):<7}{f2(fk.get('leaves'), 2):<7}{last}")

    for tag, what in CHATROWS:
        cs = chat_stats(tag)
        if not cs:
            continue
        for s, p in cs["seeds"].items():
            L.append(line(tag, "chat clip", s, p["d"], None, bd(f"{tag}-s{s}"), ROWS.get(f"{tag}-s{s}"), p["flicker"], None))
        L.append(line(tag, "chat clip", "mean", cs["d"], None, cs["fin"], None, cs["flicker"], None) + f"   frame 0: {f2(cs['d'].get(0))}   <- {what}")
    L.append("Console's export differs from ours: x264 superfast, film tune, crf 23 (its file header, read by task 1321; not ultrafast), bf16 VAE, a rendered frame 0, and the whole picture stretched where serving crops 6 columns a side. With a 16-pixel margin left out Console reads 1.25/1.37/1.27 at frames 8/24/120 (inside.txt; as served and two passes 4+3 read the same either way). The chat's clips are measured as they are.")
    L.append("")
    for cell, l, a, what in ARMS:
        st = stats[(l, a)]
        if not st:
            L.append(f"{cell:<16}{l + ' ' + a:<10}no clip measured   <- {what}")
            continue
        for s, x in st["seeds"].items():
            L.append(line(cell, l + " " + a, s, x["raw"], x["sharp"], x["fin"], x["row"], x["flicker"], x["sflicker"]))
        L.append(line(cell, l + " " + a, "mean", st["raw"], st["sharp"], st["fin"], None, st["flicker"], mean(x["sflicker"] for x in st["seeds"].values())) + f"   <- {what}")
    L += ["", "== 2. Device seconds (timed clips only: an arm's first clip in the process is warm-up; mean of the timed clips) ==",
          f"{'cell':<16}{'arm':<10}{'n':<3}{'fwd':<4}{'text':<6}{'picture':<8}{'forwards':<9}{'set-up':<7}{'sound':<6}{'decode':<7}{'residue':<8}{'clip':<7}{'dn+dec':<7}{'vs 8.0':<8}{'load1'}"]
    for cell, l, a, _ in ARMS:
        st = stats[(l, a)]
        if not st or not st["t"]:
            continue
        t = {k: mean(x[k] for x in st["t"]) for k in st["t"][0]}
        L.append(f"{cell:<16}{l + ' ' + a:<10}{len(st['t']):<3}{int(t['n']):<4}{f2(t['text']):<6}{f2(t['picture']):<8}{f2(t['forwards']):<9}{f2(t['other']):<7}{f2(t['sound']):<6}"
                 f"{f2(t['decode']):<7}{f2(t['residue']):<8}{f2(t['clip']):<7}{f2(t['dd']):<7}{t['dd'] - BUDGET:+.2f}   {f2(t['load1'], 0)}")
    L += ["text + picture + forwards + set-up + sound + decode + residue = clip. set-up = the denoise stage minus its forwards. dn+dec = denoise stage + decode,",
          "the number the rule holds against the 8.0 s stream target. load1 = host load while the clip ran (decode joins on the host; it was high during these jobs).", "",
          "== 3. Switches of each arm (load keys per model file, then the request keys the driver sent) =="]
    for l, txt in LOAD.items():
        L.append(f"load {l}: {txt}")
    for cell, l, a, what in ARMS:
        st = stats[(l, a)]
        r = st and st.get("rec")
        if not r:
            continue
        env = " ".join(f"{k}={v}" for k, v in (r.get("request_env") or {}).items()) or "(none)"
        sig = "video sigmas " + " ".join(f"{x:.3f}" for x in (r.get("video_sigmas") or []))
        if r.get("refine_video_sigmas"):
            sig += " | refine " + " ".join(f"{x:.3f}" for x in r["refine_video_sigmas"])
        if r.get("pdd_refine_node") is not None:
            sig += f" | driver hook: one more forward from grid point {r['pdd_refine_node']}"
        L.append(f"{cell} {l} {a}: forwards run {r.get('ran_forwards')}, sampler {r.get('sampler')}, request keys: {env}; {sig}")
    L += ["", "== 4. Verdict of each arm by RULE-BLUR.txt (rows only; the crops are judged by eye in the hand-off) =="]
    for cell, l, a, _ in ARMS:
        st = stats[(l, a)]
        L.append(f"{cell} {l} {a}: " + (verdict(st, base[l]) if st else "no clip measured"))
    L += ["", "== 5. Checks =="]
    for s in SEEDS:
        seen = {}
        for _, l, a, _ in ARMS:
            r = rec(l, a, s)
            if r and r.get("noise_sha256"):
                seen.setdefault(r["noise_sha256"][0]["video"], []).append(f"{l} {a}")
        L.append(f"start noise seed {s}: " + ("same in every arm: " if len(seen) == 1 else "DIFFERS: ") + "; ".join(f"{k[:12]} = {', '.join(v)}" for k, v in seen.items()))
    for n in (name("v1t", "sv", 44), "ttc-s44"):
        p, row = pf(n), ROWS.get(n)
        if p and row and row.get("whole"):
            L.append(f"raw-Y check on {n}: perframe.py detail {'/'.join(f2(p['d'].get(f)) for f in (0, 8, 24, 120))} beside my own read of the stored Y plane "
                     f"{'/'.join(f2((row['whole'].get(str(f)) or {}).get('hair')) for f in (0, 8, 24, 120))} at frames 0/8/24/120")
    for tag, mine, how in (("sem", ("v1t", "sv"), "sharp"), ("soe", ("q7a", "sv"), "raw"), ("em4", ("v1t", "2p4"), "raw")):
        cs, st = chat_stats(tag), stats.get(mine)
        if cs and st:
            L.append(f"cross-check {tag} (chat) {tri(cs['d'])} flicker {f2(cs['flicker'], 3)} beside my {mine[0]} {mine[1]} {how} export {tri(st[how])}")
    pairs, bg = jl(R / "pairs.jsonl", "label"), jl(R / "bg" / "rows.jsonl", "label")
    L += ["", "== 6. Each arm beside the served clip of the same model and seed (first pass PSNR / PCC; background swim served -> arm; VBench subject / background / imaging) =="]
    for cell, l, a, _ in ARMS:
        for s in SEEDS:
            n = name(l, a, s)
            pr = pairs.get(n) or pairs.get(n + ".sharp")
            b, v = bg.get(n), vb(n)
            if not (pr or b or v):
                continue
            sw = "-"
            if b:
                blocks = [x for k, x in b.items() if isinstance(x, dict) and "swim_mean" in x and k != "dense"]
                sw = f"{f2((b.get('dense') or {}).get('swim_mean'), 3)} -> {f2(blocks[0].get('swim_mean'), 3) if blocks else '-'}"
            L.append(f"{cell:<16}{l + ' ' + a:<10}{s:<4}{'PSNR ' + f2(pr['psnr'], 1) + ' PCC ' + f2(pr['pcc'], 4) if pr else '-':<26}{('(raw against its sharpened export) ' if pr and n not in pairs else '')}"
                     f"swim {sw:<18}VBench {'/'.join(f2(x, 3) for x in v.values()) if v else '-'}")
    tmp = R / "TABLE-BLUR.txt.tmp"
    tmp.write_text("\n".join(L) + "\n")
    tmp.rename(R / "TABLE-BLUR.txt")
    # the page: each pair video (served left, arm right) with its difference video under it, the crop sheets, Console's clips
    H = ["<!doctype html><meta charset=utf-8><title>blur arms, task 1315</title><body style='font-family:sans-serif;max-width:1400px'>",
         f"<h2>Eros-family 10 s first+last-frame clips at 4 steps: device arms (task 1315), {os_env}</h2>",
         "<p>Each colour video shows the served clip of the same model and seed on the left and the arm on the right; its difference video is under it. "
         "Rows and verdicts: <a href='TABLE-BLUR.txt'>TABLE-BLUR.txt</a>. Rule: <a href='RULE-BLUR.txt'>RULE-BLUR.txt</a>.</p><h3>Fur crops at frames 8, 24, 120 (2x)</h3>"]
    for s in SEEDS:
        for m in ("erosmax", "olderos"):
            if (R / f"crops-s{s}-{m}.jpg").exists():
                H.append(f"<p>seed {s}, {m}<br><img src='crops-s{s}-{m}.jpg' style='max-width:100%'></p>")
    H.append("<h3>TT Console LightX2V (Console's own encode)</h3>")
    for s in SEEDS:
        if (R / "console" / f"ttc-s{s}.mp4").exists():
            H.append(f"<p>seed {s}<br><video controls loop muted preload=none width=672 src='console/ttc-s{s}.mp4'></video></p>")
    for cell, l, a, what in ARMS:
        vids = []
        for s in SEEDS:
            n = name(l, a, s)
            n = n if (R / "pairs" / f"{n}.mp4").exists() else n + ".sharp"
            if (R / "pairs" / f"{n}.mp4").exists():
                vids.append(f"<p>seed {s}{' (raw left, sharpened export right)' if n.endswith('.sharp') else ''}<br><video controls loop muted preload=none width=1280 src='pairs/{n}.mp4'></video><br>"
                            f"<video controls loop muted preload=none width=1280 src='pairs/{n}.diff.mp4'></video></p>")
        if vids:
            H += [f"<h3>{cell}: {l} {a}</h3><p>{what}</p>"] + vids
    tmp = R / "page.html.tmp"
    tmp.write_text("\n".join(H) + "</body>\n")
    tmp.rename(R / "page.html")
    print(f"wrote {R / 'TABLE-BLUR.txt'} ({len(L)} lines) and page.html")


if __name__ == "__main__":
    main()
