#!/usr/bin/env python
"""t1048 exact-math split (SPLIT-RULE.txt; the coordinator's update of 08:44 PST 11-30): rows of the five exactness
switches, each alone on the served math (Turbo, 8 forwards, Euler, Sol), and of the confirm arm (Mystic 0.25, dense,
the picked switches), beside the base and full-exact rows of the switch table. RULES.txt unchanged.
  split1048.py score   measure the new clips, write exact-split/{SPLIT.txt,split.json,index.html}, the pick, a ROWS: line
  split1048.py pairs   side-by-sides (base left, arm right), bg-pairs.txt, vbench.list
  split1048.py page    the table again (with background and VBench rows once they exist)
A dry run on other clips: T1048_SPLIT_DEST, T1048_SPLIT_PICK and T1048_SPLIT_FAKE='{"sdpa": "turbo-lcm-served-sol", ...}'."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("post1048", HERE / "post1048.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)
OUT = P.DATA / "out"
DEST = Path(os.environ.get("T1048_SPLIT_DEST", P.DEST / "exact-split"))
PICK = Path(os.environ.get("T1048_SPLIT_PICK", P.DATA / "subset.pick"))
FAKE = json.loads(os.environ.get("T1048_SPLIT_FAKE", "{}"))
SW = {"agmm": "MINIMAX_H3_AGMM_MODE=accurate", "qkv": "MINIMAX_H3_QKV_MM_FIDELITY=hifi4", "ffup": "MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4",
      "sdpa": "MINIMAX_H3_SDPA_MM_FIDELITY=hifi4", "vae": "H3_VAE_DECODER_MM_FIDELITY=HiFi4"}
LABEL = {x: (f"turbo-split_{x}", f"turbo-euler-split_{x}-sol") for x in SW} | {"subset": ("mystic-subset", "mystic-euler-subset-dense")}
SOL, DENSE = "Sol (3 dense forwards, then 5 sparse)", "dense (all 8 forwards dense)"
TKEYS = ("render_s", "export_s", "dense_forward_s", "sparse_forward_s", "forwards_s", "setup_s", "step_jitter_s", "denoise_other_s", "encoder_s",
         "audio_s", "vae_s", "other_sections_s", "residue_s", "reconcile_gap_s")
MEANS = ("shimmer", "shimmer_p90", "spike_height", "between", "detail")
DIMS = "subject_consistency,background_consistency,imaging_quality"
FFMPEG, FONT = "/usr/bin/ffmpeg", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
OLD_T = json.loads((P.DEST / "times.json").read_text())
JUDGE = json.loads((P.DEST / "judge.json").read_text())


def save(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + ".part")
    t.write_text(text)
    t.rename(p)


def old(prefix):
    """An arm of the switch table: (case, seed) -> {name, path, t}."""
    out = {}
    for k in P.CLIPS:
        n = f"{prefix}-c{k[0]}-s{k[1]}"
        if n in OLD_T["clips"] and (P.DEST / "clips" / f"{n}.mp4").exists():
            out[k] = {"name": n, "path": str(P.DEST / "clips" / f"{n}.mp4"), "t": OLD_T["clips"][n]}
    return out


def new(key):
    """A split arm or the confirm arm: its kept clips on disk."""
    if key in FAKE:
        return old(FAKE[key])
    label, prefix = LABEL[key]
    d = OUT / f"{P.SHA}-{label}"
    recs = {r["name"]: r for r in P.rows(d / "results.jsonl") if "error" not in r and not r.get("warm_up")}
    out = {}
    for k in P.CLIPS:
        n = f"{prefix}-c{k[0]}-s{k[1]}"
        if n in recs and (d / f"{n}.mp4").exists():
            out[k] = {"name": n, "path": str(d / f"{n}.mp4"), "t": P.timing(recs[n]), "env": recs[n].get("math_env")}
    return out


def measure(arms):
    have = {r["name"]: r for r in P.rows(P.DEST / "shimmer.jsonl")}
    have.update({r["name"]: r for r in P.rows(DEST / "shimmer.jsonl")})
    (DEST / "clips").mkdir(parents=True, exist_ok=True)
    todo = []
    for a in arms.values():
        for c in a.values():
            dst = DEST / "clips" / f"{c['name']}.mp4"
            if not dst.exists():
                shutil.copy2(c["path"], dst.with_suffix(".part"))
                dst.with_suffix(".part").rename(dst)
            if c["name"] not in have:
                todo.append(c)
    if todo:
        m1, m2 = P.tool("shimmer.py"), P.tool("shimser.py")
        from concurrent.futures import ThreadPoolExecutor

        def one(c):
            a, b = m1.measure(c["path"]), m2.measure(c["path"])
            rec = {"name": c["name"], "clip": c["path"], "group": "t1048-split", **{k: a[k] for k in ("frames", "shimmer", "shimmer_p90", "noise_rms", "detail")},
                   **P.spike(b["sh"]), "encode": P.encode(c["path"]), "measured": P.now()}
            return rec, {"name": c["name"], "sh": b["sh"], "ns": b.get("ns")}

        with ThreadPoolExecutor(4) as pool:
            for rec, series in pool.map(one, todo):
                with (DEST / "shimser.jsonl").open("a") as f:
                    f.write(json.dumps(series) + "\n")
                with (DEST / "shimmer.jsonl").open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                have[rec["name"]] = rec
                print("measured", rec["name"], rec["shimmer"], rec["shimmer_p90"], rec["spike_height"], rec["detail"], P.now(), flush=True)
    return have


def secs(arm):
    ts = [c["t"] for c in arm.values()]
    if not ts:
        return None
    a = {k: P.med([t[k] for t in ts]) for k in TKEYS}
    a["clips"] = len(ts)
    a["clip_s"] = P.med([t["render_s"] + (t["export_s"] or 0.0) for t in ts])
    a["over_target_s"] = round(a["clip_s"] - P.TARGET_S, 3)
    return a


def background():
    out = {}
    for r in P.rows(DEST / "bg-rows.jsonl"):
        if not r.get("valid", True) or r.get("ratio_own") is None:
            out[r["label"]] = None
        else:
            out[r["label"]] = bool(r["ratio_own"] - 1 > 0.5 or r["arm"]["static_frac"] < 0.7 * r["dense"]["static_frac"])
    return out


def vbench(names):
    """Mean of each VBench dimension over the named clips (logs of this folder, else of the switch table's)."""
    got = {}
    for n in names:
        for d in (DEST / "vb", P.DEST / "vb"):
            p = d / f"{n}.log"
            if p.exists():
                for line in p.read_text(errors="replace").splitlines():
                    if line.startswith("VB "):
                        got[n] = json.loads(line[3:])
                break
    out = {"n": len(got)}
    for dim in DIMS.split(","):
        xs = [v[dim] for v in got.values() if isinstance(v.get(dim), (int, float))]
        out[dim] = round(sum(xs) / len(xs), 4) if xs else None
    return out


def row(arm, have, base, full, chili, N, n_chili, base_t, full_t, bg, dense_names):
    recs = {k: have[c["name"]] for k, c in arm.items() if c["name"] in have}
    r = {"n": len(recs), **{k: P.mean_of(recs, k) for k in MEANS}, "times": secs(arm), "clips": [c["name"] for c in arm.values()]}
    if not recs:
        return r
    for k in P.RULED:
        c = P.compare(recs, base, chili, N[k], k)
        common = [q for q in P.CLIPS if q in recs and q in base and q in full]
        b, a, f = (P.mean_of(x, k, common) for x in (base, recs, full))
        c["share_pct"] = 100 * (b - a) / (b - f) if common and b - f > 0 else None
        r[f"vs_{k}"] = c
    det = P.compare(recs, base, chili, N["detail"], "detail")
    r["softer"] = bool(det and det["base"] and det["arm"] < 0.95 * det["base"])
    r["detail_pct"] = det and det["pct"]
    cm = {k: P.mean_of(chili, k) for k in P.RULED}
    r["at_chili"] = len(recs) == 4 and len(chili) == 4 and all(r[k] - cm[k] <= n_chili[k] for k in P.RULED)
    if r["times"] and base_t:
        r["added_s"] = round(r["times"]["clip_s"] - base_t["clip_s"], 3)
        r["share_of_full_s_pct"] = round(100 * r["added_s"] / (full_t["clip_s"] - base_t["clip_s"]), 1) if full_t else None
    o = [bg[c["name"]] for c in arm.values() if c["name"] in bg]
    r["bg"] = {"n": len(o), "outside": sum(x is True for x in o), "not_valid": sum(x is None for x in o)} if o else None
    r["vbench"], r["vbench_dense"] = vbench(r["clips"]), vbench(dense_names)
    return r


def pick(rows):
    """SPLIT-RULE.txt, on the worst tenth: one switch with >= 67% of the full gain, lower in >= 3 of 4 clips; else the two
    largest shares when they add to >= 67% and each is lower in >= 3 of 4; else none."""
    if any(rows[x]["n"] < 4 for x in SW):
        return None, "split not complete: " + ", ".join(f"{x} {rows[x]['n']} of 4 clips" for x in SW if rows[x]["n"] < 4)
    sh = {x: rows[x]["vs_shimmer_p90"]["share_pct"] or 0.0 for x in SW}
    ok = {x: rows[x]["vs_shimmer_p90"]["lower"] >= 3 for x in SW}
    top = sorted(SW, key=lambda x: -sh[x])
    one = [x for x in top if sh[x] >= 67 and ok[x]]
    if one:
        also = f"; {', '.join(one[1:])} also reach 67% alone" if one[1:] else ""
        return [one[0]], f"{one[0]} alone has {sh[one[0]]:.0f}% of the full exact-math gain, lower in {rows[one[0]]['vs_shimmer_p90']['lower']} of 4 clips{also}"
    a, b = top[:2]
    if sh[a] + sh[b] >= 67 and ok[a] and ok[b]:
        return [a, b], f"{a} ({sh[a]:.0f}%) and {b} ({sh[b]:.0f}%) add to {sh[a] + sh[b]:.0f}% of the full exact-math gain, each lower in at least 3 of 4 clips"
    return [], (f"none: the two largest shares are {a} {sh[a]:.0f}% (lower in {rows[a]['vs_shimmer_p90']['lower']} of 4) and {b} {sh[b]:.0f}% "
                f"(lower in {rows[b]['vs_shimmer_p90']['lower']} of 4): no one or two switches carry 67% of the gain")


def build(have):
    bg = background()
    j = {"made": P.now(), "export": P.EXPORT, "rule": "RULE.txt (SPLIT-RULE.txt, written before any split clip); RULES.txt unchanged", "rows": {}, "cells": {}}
    tf, mf = JUDGE["files"]["turbo"], JUDGE["files"]["mystic"]
    chili = P.side(have, [f"chili-c{c}-s{s}" for c, s in P.CLIPS])
    j["chili"] = {k: P.mean_of(chili, k) for k in MEANS}
    side = lambda arm: {k: have[c["name"]] for k, c in arm.items() if c["name"] in have}
    # Turbo: base and full rows on Sol, the five split arms
    b_arm, f_arm, d_arm = old("turbo-euler-served-sol"), old("turbo-euler-exact-sol"), old("turbo-euler-served-dense")
    base, full = side(b_arm), side(f_arm)
    N = {k: P.floor(base, k) for k in MEANS}
    j["N"] = N
    bt, ft = secs(b_arm), secs(f_arm)
    dn = [c["name"] for c in d_arm.values()]
    args = (have, base, full, chili, N, N, bt, ft, bg, dn)
    j["rows"]["base"] = {"label": "served math (base)", "attention": SOL, **row(b_arm, *args)}
    for x in SW:
        j["rows"][x] = {"label": f"{x}: {SW[x]} alone", "attention": SOL, "cell": f"split-{x}", **row(new(x), *args)}
    j["rows"]["full"] = {"label": "all five switches (full exact math)", "attention": SOL, **row(f_arm, *args)}
    # can 4 clips separate the switches
    done = [x for x in SW if j["rows"][x]["n"] == 4]
    wt = {x: j["rows"][x]["shimmer_p90"] for x in done}
    j["separated"] = [[a, b] for i, a in enumerate(done) for b in done[i + 1:] if abs(wt[a] - wt[b]) > N["shimmer_p90"]]
    j["not_separated"] = [[a, b] for i, a in enumerate(done) for b in done[i + 1:] if abs(wt[a] - wt[b]) <= N["shimmer_p90"]]
    j["sum_added_s"] = round(sum(j["rows"][x].get("added_s") or 0.0 for x in done), 3)
    j["sum_share_pct"] = round(sum(j["rows"][x]["vs_shimmer_p90"]["share_pct"] or 0.0 for x in done), 1)
    j["pick"], j["pick_why"] = pick(j["rows"])
    # Mystic 0.25 confirm arm on dense
    s_arm = new("subset")
    mb_arm, mf_arm = old("mystic-euler-served-dense"), old("mystic-euler-exact-dense")
    mbase, mfull = side(mb_arm), side(mf_arm)
    Nm = {k: P.floor(mbase, k) for k in MEANS}
    j["N_mystic_dense"], j["N_mystic_sol"] = Nm, mf["floor"]["sol"]
    margs = (have, mbase, mfull, chili, Nm, mf["floor"]["sol"], secs(mb_arm), secs(mf_arm), bg, [c["name"] for c in mb_arm.values()])
    j["rows"]["mystic-base"] = {"label": "Mystic 0.25, served math", "attention": DENSE, **row(mb_arm, *margs)}
    env = next((c.get("env") for c in s_arm.values() if c.get("env")), None)
    on = [x for x in SW if env and env.get(SW[x].split("=")[0])] if env else (PICK.read_text().split()[0].split(",") if PICK.exists() and PICK.read_text().strip() else j["pick"] or [])
    j["subset"] = on
    j["rows"]["subset"] = {"label": f"Mystic 0.25, {' + '.join(on) or 'no pick'}", "attention": DENSE, "cell": "split-subset-mystic", **row(s_arm, *margs)}
    j["rows"]["mystic-full"] = {"label": "Mystic 0.25, all five switches", "attention": DENSE, **row(mf_arm, *margs)}
    # proposal: the fewest clip seconds among every row at Chili's level, not softer, not outside on the background
    cand = []
    for file, f in JUDGE["files"].items():
        for arm, a in f["arms"].items():
            if a.get("at_chili") and a.get("times") and not (a.get("vs_base") or {}).get("softer") and not (a.get("bg") or {}).get("outside"):
                cand.append((a["times"]["clip_s"], f"{f['label']}, {a['label']}", a["shimmer_p90"], a["spike_height"]))
    for key in (*SW, "subset"):
        r = j["rows"][key]
        if r["n"] == 4 and r["at_chili"] and not r["softer"] and not (r["bg"] or {}).get("outside"):
            cand.append((r["times"]["clip_s"], f"{'10Eros-Max v1.0 Turbo, Euler, ' if key in SW else ''}{r['label']}, {r['attention']}", r["shimmer_p90"], r["spike_height"]))
    cand.sort()
    j["proposal"] = [{"clip_s": c[0], "over_target_s": round(c[0] - P.TARGET_S, 3), "row": c[1], "shimmer_p90": c[2], "spike_height": c[3]} for c in cand]
    for key in (*SW, "subset"):
        r = j["rows"][key]
        if r["n"] == 0:
            why = "not rendered yet" if key in SW or j["pick"] is None else ("not rendered: no pick by the rule (" + j["pick_why"] + ")" if not on else "not rendered yet")
            j["cells"][r["cell"]] = {"state": why}
            continue
        v = r["vs_shimmer_p90"]
        j["cells"][r["cell"]] = {"state": "done" if r["n"] == 4 else f"first look ({r['n']} of 4 clips)", "attention": r["attention"], "switches": on if key == "subset" else [key],
                                 "worst_tenth": round(r["shimmer_p90"], 4), "spike_height": round(r["spike_height"], 4), "lower_of_4": v["lower"],
                                 "verdict": v["verdict"], "share_of_full_gain_pct": v["share_pct"] and round(v["share_pct"], 1),
                                 "clip_s": r["times"]["clip_s"], "added_s": r.get("added_s"), "over_target_s": r["times"]["over_target_s"], "at_chili": r["at_chili"], "softer": r["softer"]}
    return j


def f4(x):
    return "-" if x is None else f"{x:.4f}"


def line(key, r):
    if r["n"] == 0:
        return f"  {key:11s} | {r['label']} | {r['attention']} | not rendered"
    t, v, s = r["times"], r.get("vs_shimmer_p90"), r.get("vs_spike_height")
    base = key in ("base", "mystic-base")
    out = f"  {key:11s} | {r['label']} | {r['attention']} | worst tenth {f4(r['shimmer_p90'])} | spike height {f4(r['spike_height'])} | clips {r['n']}"
    if not base:
        pc = lambda c: "-" if c["share_pct"] is None else f"{c['share_pct']:.0f}%"
        out += f" | lower in {v['lower']} / {s['lower']} of {v['n']} | {v['verdict']} / {s['verdict']} | share of the full gain {pc(v)} / {pc(s)}"
        out += f" | detail {r['detail_pct']:+.1f}%{' SOFTER' if r['softer'] else ''}"
    out += f" | {t['clip_s']:.1f} s a clip" + ("" if base else f" ({r['added_s']:+.1f} s)") + f" | {t['over_target_s']:.1f} s over 3.7 s"
    if r.get("at_chili"):
        out += " | at Chili's level"
    if r.get("bg"):
        out += f" | background outside in {r['bg']['outside']} of {r['bg']['n']}"
    vb, vd = r.get("vbench") or {}, r.get("vbench_dense") or {}
    if vb.get("n"):
        out += " | VBench " + ", ".join(f"{d.split('_')[0]} {vb[d]} (dense base {vd.get(d)})" for d in DIMS.split(",") if vb.get(d) is not None)
    return out


def recon(t):
    sp = "" if t["sparse_forward_s"] is None else f" + 5 x {t['sparse_forward_s']}"
    return (f"{3 if sp else 8} x {t['dense_forward_s']}{sp} = {t['forwards_s']} s forwards, set-up {t['setup_s']}, jitter {t['step_jitter_s']}, "
            f"other denoise {t['denoise_other_s']}, encoder {t['encoder_s']}, audio {t['audio_s']}, VAE {t['vae_s']}, other {t['other_sections_s']}, "
            f"residue {t['residue_s']} = render {t['render_s']} (gap {t['reconcile_gap_s']}), export {t['export_s']}")


def text(j):
    R, N, c = j["rows"], j["N"], j["chili"]
    L = [f"t1048 exact-math split, made {j['made']}. Rule: {j['rule']}.",
         f"{j['export']} in every row; Chili's clips keep Chili's own encode. 4 clips a row: wording s4, cases 4 and 1, seeds 42 and 43.",
         "Arms: each exactness switch alone on top of the served math (cheaper than leave-one-out, and each switch's own seconds are read directly).",
         "Earlier per-switch rows: none (EXACT.txt of #1030 measured the five together; approximations.md of #1033 lists them without a measurement each).",
         f"Chili: worst tenth {f4(c['shimmer_p90'])}, spike height {f4(c['spike_height'])}. Seed spread N of the base row: {f4(N['shimmer_p90'])} / {f4(N['spike_height'])}.",
         "", "10Eros-Max v1.0 Turbo, 8 forwards, Euler; attention Sol in every row (worst tenth / spike height in each pair of figures):"]
    L += [line(k, R[k]) for k in ("base", *SW, "full")]
    done = [x for x in SW if R[x]["n"] == 4]
    if done:
        L += ["", f"The switches rendered so far add {j['sum_added_s']:+.1f} s a clip together against the full set's {R['full']['added_s']:+.1f} s; their shares of the full gain add to {j['sum_share_pct']:.0f}%."]
        L += ["Separated by the 4 clips (worst tenths more than N apart): " + (", ".join(f"{a} from {b}" for a, b in j["separated"]) or "no pair") + ".",
              "Not separated (worst tenths within N): " + (", ".join(f"{a} and {b}" for a, b in j["not_separated"]) or "no pair") + ". No more clips are rendered for it."]
        L += ["Reconcile (medians over the arm's clips): " + "; ".join(f"{x}: {recon(R[x]['times'])}" for x in ("base", *done, "full")) + "."]
    L += ["", "Pick for the confirm arm: " + (j["pick_why"] if j["pick"] is not None else j["pick_why"]) + "."]
    L += ["", "Mystic 0.25, 8 forwards, Euler, dense (confirm arm against the Mystic dense rows; at Chili's level uses the Mystic base row's N "
          f"{f4(j['N_mystic_sol']['shimmer_p90'])} / {f4(j['N_mystic_sol']['spike_height'])}, as the switch table does):"]
    L += [line(k, R[k]) for k in ("mystic-base", "subset", "mystic-full")]
    if R["subset"]["n"]:
        L += ["Reconcile: " + "; ".join(f"{x}: {recon(R[x]['times'])}" for x in ("mystic-base", "subset", "mystic-full")) + "."]
    p = j["proposal"]
    L += ["", "Proposal (the fewest clip seconds among all rows of this task at Chili's level on both measures, not softer, background not outside; no default changes): "
          + (f"{p[0]['row']}: {p[0]['clip_s']:.1f} s a clip, {p[0]['over_target_s']:.1f} s over the 3.7 s target (worst tenth {f4(p[0]['shimmer_p90'])}, spike height {f4(p[0]['spike_height'])})."
             + (" Next: " + "; ".join(f"{q['row']} {q['clip_s']:.1f} s" for q in p[1:4]) + "." if p[1:] else "") if p else "none.")]
    L += ["Gap: every row's clip seconds are beside it with its distance to the 3.7 s target; the open cuts are those of SWITCH.txt (none of them is an exactness switch)."]
    return "\n".join(L) + "\n"


def rows_line(j):
    R = j["rows"]
    def one(k):
        r = R[k]
        if r["n"] == 0:
            return None
        v = r.get("vs_shimmer_p90")
        extra = "" if k in ("base", "mystic-base") else f", lower in {v['lower']} of {v['n']}, {v['verdict']}, {'-' if v['share_pct'] is None else format(v['share_pct'], '.0f')}% of the full gain, {r['added_s']:+.1f} s"
        return f"{k} {f4(r['shimmer_p90'])}/{f4(r['spike_height'])} ({r['n']} clips, {r['times']['clip_s']:.1f} s{extra})"
    parts = [x for x in (one(k) for k in ("base", *SW, "full", "mystic-base", "subset", "mystic-full")) if x]
    p = j["proposal"]
    return (f"Turbo 8 forwards Euler, Sol attention in every split row, [{j['export']}], worst tenth/spike height (Chili {f4(j['chili']['shimmer_p90'])}/{f4(j['chili']['spike_height'])}): "
            + "; ".join(parts) + f". Pick: {j['pick_why']}. Proposal: " + (f"{p[0]['row']} at {p[0]['clip_s']:.1f} s a clip" if p else "none") + ".")


def write(j):
    t = text(j)
    save(DEST / "split.json", json.dumps(j, indent=1) + "\n")
    save(DEST / "SPLIT.txt", t)
    if (HERE / "SPLIT-RULE.txt").exists() and not (DEST / "RULE.txt").exists():
        shutil.copy2(HERE / "SPLIT-RULE.txt", DEST / "RULE.txt")
    vids = "".join(f'<h4>{p.stem}</h4><video controls loop muted preload="none" width="1280" src="pairs/{p.name}"></video>\n' for p in sorted((DEST / "pairs").glob("*.mp4")))
    esc = t.replace("&", "&amp;").replace("<", "&lt;")
    save(DEST / "index.html", f"<!doctype html><meta charset=utf-8><title>t1048 exact-math split</title><pre style='white-space:pre-wrap'>{esc}</pre>\n"
         f"<h3>Side-by-sides: base row left, arm right</h3>\n{vids}")


def score():
    arms = {k: new(k) for k in (*SW, "subset")}
    j = build(measure(arms))
    if j["pick"] is not None and not arms["subset"] and not PICK.exists():
        save(PICK, ",".join(j["pick"]) + "\n")
    write(j)
    print("ROWS: " + rows_line(j), flush=True)


def pairs():
    (DEST / "pairs").mkdir(parents=True, exist_ok=True)
    bgl, vbl = [], []
    for key in (*SW, "subset"):
        base = old("mystic-euler-served-dense" if key == "subset" else "turbo-euler-served-sol")
        dense = old("mystic-euler-served-dense" if key == "subset" else "turbo-euler-served-dense")
        lb = "Mystic 0.25 served math, dense" if key == "subset" else "Turbo served math, Sol"
        la = "Mystic 0.25 picked switches, dense" if key == "subset" else f"Turbo {key} alone, Sol"
        for k, c in new(key).items():
            a = DEST / "clips" / f"{c['name']}.mp4"
            vbl.append(f"{a} {a.stem} {DIMS} {DEST / 'vb' / (a.stem + '.log')}")
            if k in dense:
                bgl.append(f"{c['name']} {dense[k]['path']} {a}")
            out = DEST / "pairs" / f"{c['name']}.mp4"
            if k not in base or out.exists():
                continue
            lab = lambda s: f"drawtext=fontfile={FONT}:text='{s}':x=10:y=8:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=6"
            graph = f"[0:v]scale=640:-2,{lab(lb)}[l];[1:v]scale=640:-2,{lab(la)}[r];[l][r]hstack=inputs=2[v]"
            tmp = out.with_suffix(".part.mp4")
            subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", base[k]["path"], "-i", str(a), "-filter_complex", graph, "-map", "[v]", "-c:v", "libx264",
                            "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv",
                            "-threads", "4", "-filter_complex_threads", "2", "-an", "-movflags", "+faststart", str(tmp)], check=True)
            tmp.rename(out)
    save(DEST / "bg-pairs.txt", "\n".join(bgl) + "\n")
    save(DEST / "vbench.list", "\n".join(vbl) + "\n")
    print(f"pairs: {len(list((DEST / 'pairs').glob('*.mp4')))}; bg-pairs {len(bgl)}; vbench.list {len(vbl)}", flush=True)


if __name__ == "__main__":
    {"score": score, "pairs": pairs, "page": score}[sys.argv[1]]()
