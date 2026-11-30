#!/usr/bin/env python3
"""t1048 row 4 of the bug hunt: the table of Turbo at 8, 12, 16 and 24 forwards (dense, exact math, 1344x768,
hedgehog seeds 42 and 43), read by ROW4-RULE.txt (written before any row 4 clip existed, never rewritten).
Measures come from score1048l.py (T1048_ROW=r4: export, measure). Run from tt-project:
  harness/bin/fasth3-cpu $PY -I t1048/row4_1048.py sheet|table|notes
Writes only under /home/smarton/fasth3/private/fine-noise/row4-forwards/."""
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["T1048_ROW"] = "r4"
sys.path.insert(0, str(Path(__file__).resolve().parent))  # our own folder (python -I leaves it out)
import score1048l as S  # noqa: E402

DEST = S.DEST
LR = DEST.parent / "lowres-upscale"
FW = (8, 12, 16, 24)
SEEDS = (42, 43)
H3 = "ref:h3-slo-ex4-t2v-10s_42.mp4"
EXPORT = ("export: one export for all rows of ours: the driver's lossless frames to x264 veryfast crf 17, no sharpen, no grain, no scaling; "
          "full H3's and Chili's clips are their own files as they are")
MEASURES = (("tex_ratio", "tex_ratio (whole frame)", 3), ("fur_f", "fur flicker", 2), ("fur_a", "fur amount", 2))


def name(fw, seed):
    return S.name_of("turbo", fw, S.CTL, "4", seed, exact=True)


def gather():
    have, recs = S.measured(), S.records()
    g = {"clips": {(fw, s): S.figs(have, name(fw, s)) for fw in FW for s in SEEDS},
         "chili": {s: S.figs(have, f"ref:{S.REFS[('4', s)]}") for s in SEEDS}, "h3": S.figs(have, H3),
         "timing": {fw: S.timing(recs, "turbo", fw, S.CTL, exact=True) for fw in FW}}
    lr = {(r["key"], r["kind"]): r for r in S.rows(LR / "measures.jsonl")}
    g["served8"] = {s: S.figs(lr, S.name_of("turbo", 8, S.CTL, "4", s)) for s in SEEDS}  # the low-res row's 8-forward control: the tree's default math
    g["mean"] = {fw: {k: S.mean([g["clips"][(fw, s)].get(k) for s in SEEDS]) for k in ("tex_ratio", "fur_f", "fur_a", "whole_f", "whole_a", "shimmer_p90")} for fw in FW}
    g["n"] = {fw: sum("fur_f" in g["clips"][(fw, s)] and "whole_f" in g["clips"][(fw, s)] for s in SEEDS) for fw in FW}
    g["ref"] = {"tex_ratio": g["h3"].get("tex_ratio"), "fur_f": S.mean([g["chili"][s].get("fur_f") for s in SEEDS]),
                "fur_a": 1.05 * S.mean([g["chili"][s].get("fur_a") for s in SEEDS]) if all("fur_a" in g["chili"][s] for s in SEEDS) else None}
    return g


def reading(g, k):
    """ROW4-RULE.txt's reading of one measure, or None while a forward count lacks one of its two clips."""
    if any(g["n"][fw] < 2 for fw in FW):
        return None
    m = [g["mean"][fw][k] for fw in FW]
    d = abs(g["clips"][(8, 42)][k] - g["clips"][(8, 43)][k])  # how far the two seeds differ at 8 forwards
    rise = max(b - a for a, b in zip(m, m[1:]))
    falls = m[0] - m[-1] > d and rise <= d and all(x <= m[0] + d for x in m[1:3])
    out = {"means": m, "seed_diff_8f": d, "ref": g["ref"][k], "falls": falls, "largest_step_up": rise}
    if falls:
        out["word"] = "falls and reaches the reference" if g["ref"][k] is not None and m[-1] <= g["ref"][k] else "falls, does not reach the reference"
    elif m[-1] - m[0] > d:
        out["word"] = "does not fall: it rises"
    else:
        out["word"] = "does not fall"
    return out


def fig_line(label, f):
    f2 = S.f2
    return (f"  {label}: tex_ratio {f2(f.get('tex_ratio'), 3)}, fur {f2(f.get('fur_f'))} / {f2(f.get('fur_a'))} (strand band amount {f2(f.get('fur_b2a'))}), "
            f"whole frame {f2(f.get('whole_f'))} / {f2(f.get('whole_a'))}, shimmer worst tenth {f2(f.get('shimmer_p90'), 3)}")


def cell_text(g, fw):
    f2, m, t = S.f2, g["mean"][fw], g["timing"][fw]
    s = (f"Turbo {fw} forwards, dense, exact math, 1344x768, hedgehog ({g['n'][fw]} of 2 seeds measured): tex_ratio {f2(m['tex_ratio'], 3)} "
         f"(full H3 {f2(g['h3'].get('tex_ratio'), 3)}, Chili {f2(S.mean([g['chili'][s].get('tex_ratio') for s in SEEDS]), 3)}), "
         f"bandnoise fur {f2(m['fur_f'])} / {f2(m['fur_a'])} ("
         + ", ".join(f"seed {s} {f2(g['clips'][(fw, s)].get('fur_f'))} / {f2(g['clips'][(fw, s)].get('fur_a'))}" for s in SEEDS)
         + f"; Chili {f2(g['ref']['fur_f'])} / {f2(S.mean([g['chili'][s].get('fur_a') for s in SEEDS]))}, full H3 seed 42 {f2(g['h3'].get('fur_f'))} / {f2(g['h3'].get('fur_a'))}), "
         f"whole frame {f2(m['whole_f'])} / {f2(m['whole_a'])}, shimmer worst tenth {f2(m['shimmer_p90'], 3)}")
    if t:
        s += f", device {f2(t['forward_s'])} s per forward and {f2(t['clip_s'], 1)} s a clip"
    return s + ". Figures are flicker / amount of the pixel-size band."


def table():
    g, f2 = gather(), S.f2
    extra = lambda f: (DEST / f).read_text().rstrip() if (DEST / f).exists() else None
    L = [f"Row 4 of the bug hunt: does the fine noise fall with more forwards? Written {S.now()}.", ""]
    if extra("conclusion.txt"):
        L += [extra("conclusion.txt"), ""]
    L += [EXPORT + ".",
          "attention: every row of ours is dense on every forward (H3_SOL_DENSE_JOB=1 for the request). Sampler Euler, no refine, MINIMAX_H3_LOWRES_STEPS=0, step cache off.",
          "math: exact (MINIMAX_H3_AGMM_MODE=accurate, MINIMAX_H3_QKV_MM_FIDELITY=hifi4, MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4, MINIMAX_H3_SDPA_MM_FIDELITY=hifi4, H3_VAE_DECODER_MM_FIDELITY=HiFi4).",
          "model: 10Eros-Max v1.0 Turbo, 1344x768, 10 s, hedgehog slow-camera prompt, seeds 42 and 43, the same start noise at every forward count.",
          "AdaLN: 16 and 24 forwards need 144 and 216 table rows, more than the 128 the tree keeps, so those clips ran on the tree's on-device projection (same math, no table).",
          "measure: the chat agent's finenoise.py tex_ratio (whole frame) and bandnoise.py pixel-size band, flicker / amount (gray levels), whole frame and in a 128x128 fur window",
          "         (seed 42: x 330, y 510, the chat agent's window; seed 43: x 300, y 492, the 1344x768 control's window; both sit on the belly at frame 100 and hold a paw at",
          "         frame 0 and part of the table at frame 242, in every clip of ours and in Chili's alike). Rule: ROW4-RULE.txt (here), written before the first clip existed.", ""]
    L += ["== per forward count (mean of the two seeds, then each seed) =="]
    for fw in FW:
        t = g["timing"][fw]
        L.append(f"{fw} forwards ({g['n'][fw]} of 2 seeds measured)" + (f", {f2(t['forward_s'])} s per forward, {f2(t['clip_s'], 1)} s a clip" if t else "") + ":")
        L.append(fig_line("mean", g["mean"][fw]))
        for s in SEEDS:
            L.append(fig_line(f"seed {s}", g["clips"][(fw, s)]) if g["clips"][(fw, s)] else f"  seed {s}: not measured yet")
    L += ["", "== references (their own files) =="]
    L.append(fig_line("full H3, seed 42", g["h3"]))
    for s in SEEDS:
        L.append(fig_line(f"Chili, seed {s}", g["chili"][s]))
    L.append(fig_line("Turbo 8 forwards, dense, the tree's default math, seed 42 (the low-resolution row's control, same export)", g["served8"][42]))
    L.append(fig_line("Turbo 8 forwards, dense, the tree's default math, seed 43", g["served8"][43]))
    L += ["", "== reading by ROW4-RULE.txt (mean of the two seeds at 8, 12, 16, 24 forwards) =="]
    for k, label, nd in MEASURES:
        r = reading(g, k)
        if not r:
            m = ", ".join(f"{fw}f {f2(g['mean'][fw][k], nd)}" + ("" if g["n"][fw] == 2 else f" ({g['n'][fw]} seed)") for fw in FW)
            L.append(f"  {label}: {m}; no reading yet (a forward count lacks a clip)")
            continue
        refname = "full H3's" if k == "tex_ratio" else "Chili's" if k == "fur_f" else "1.05 x Chili's"
        L.append(f"  {label}: " + ", ".join(f"{fw}f {f2(x, nd)}" for fw, x in zip(FW, r["means"])) + f"; the two seeds differ by {f2(r['seed_diff_8f'], nd)} at 8 forwards; "
                 f"reference ({refname}) {f2(r['ref'], nd)}: {r['word']}")
    L += ["", "== device seconds (the driver's records; reconcile: forwards x steady forward + parts = clip) =="]
    for fw in FW:
        t = g["timing"][fw]
        if t:
            L.append(f"  {fw} forwards: clip {f2(t['clip_s'])} s = {fw} x {f2(t['forward_s'], 3)} + first-forward extra {f2(t['first_extra'])} + other denoise {f2(t['denoise_other'])} "
                     f"+ encoder {f2(t['encoder'])} + audio {f2(t['audio'])} + VAE decode {f2(t['vae'])} + residue {f2(t['residue'])} (medians of {t['n']} clips); "
                     f"against the {S.TARGET_S} s target: {f2(t['clip_s'] - S.TARGET_S, 1)} s over")
    if extra("notrun.txt"):
        L += ["", extra("notrun.txt")]
    (DEST / "ROW4.txt").write_text("\n".join(L) + "\n")
    H = ["<!doctype html><meta charset='utf-8'><title>Row 4: forward counts</title>",
         "<style>body{font:15px/1.45 sans-serif;margin:24px;max-width:1900px}video{max-width:100%}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}"
         ".ref{background:#eef}pre{white-space:pre-wrap;background:#f6f6f6;padding:10px}figure{margin:0;padding:4px}figcaption{font-size:13px}img{max-width:100%}</style>",
         "<h1>Row 4: Turbo at 8, 12, 16 and 24 forwards, dense, exact math</h1>", "<pre>" + "\n".join(L).replace("&", "&amp;").replace("<", "&lt;") + "</pre>"]
    vid = lambda src, cap, cls="": f"<figure class='{cls}'><video controls loop muted preload='none' width='100%' src='{src}'></video><figcaption>{cap}</figcaption></figure>"
    for s in SEEDS:
        items = [vid(f"refs/{S.REFS[('4', s)]}", "Chili (its own file)", "ref")] + ([vid("refs/h3-slo-ex4-t2v-10s_42.mp4", "full H3 (its own file)", "ref")] if s == 42 else [])
        items += [vid(f"clips/{name(fw, s)}.mp4", f"Turbo {fw} forwards, dense, exact math") for fw in FW if S.clip_path(name(fw, s)).exists()]
        H.append(f"<h2>hedgehog, seed {s}</h2><div class='grid'>" + "".join(items) + "</div>")
        if (DEST / "sheets" / f"fur-s{s}.png").exists():
            H.append(f"<p>fur sheet (rows top to bottom as in the sheet's labels):<br><img src='sheets/fur-s{s}.png'></p>")
    (DEST / "index.html").write_text("\n".join(H) + "\n")
    print("table:", DEST / "ROW4.txt", DEST / "index.html", flush=True)
    print("\n".join(L))


def sheet():
    (DEST / "sheets").mkdir(parents=True, exist_ok=True)
    win = S.windows()
    for s in SEEDS:
        specs = []
        entries = [("Chili", f"ref:{S.REFS[('4', s)]}", S.ref_path(S.REFS[("4", s)]))] + ([("full H3", H3, S.ref_path("h3-slo-ex4-t2v-10s_42.mp4"))] if s == 42 else [])
        entries += [(f"{fw}f", name(fw, s), S.clip_path(name(fw, s))) for fw in FW]
        for label, key, path in entries:
            if win.get(key, {}).get("fur") and Path(path).exists():
                x, y = win[key]["fur"]
                specs.append(f"{label}={path}:{x + 16}:{y + 16}")  # the middle 96 of the 128 window
        if len(specs) > 1:
            out = DEST / "sheets" / f"fur-s{s}.png"
            S.run_tool("look.py", out, *specs)
            print(out, len(specs), "rows", flush=True)


def notes():
    g, p = gather(), DEST / "noted.json"
    done = json.loads(p.read_text()) if p.exists() else {}
    for fw in FW:
        key = f"turbo-{fw}f"
        if g["n"][fw] < 2 or key in done:
            continue
        text = f"result: {key} " + cell_text(g, fw) + f" [{EXPORT}] Sheet {DEST / 'sheets' / 'fur-s42.png'}, clip {S.clip_path(name(fw, 42))}"
        r = subprocess.run(["ttp", "note", text], capture_output=True, text=True)
        print("note", key, r.returncode, (r.stdout + r.stderr).strip()[-200:], flush=True)
        if r.returncode == 0:
            done[key] = {"at": S.now(), "text": text}
            p.write_text(json.dumps(done, indent=1))


if __name__ == "__main__":
    {"table": table, "sheet": sheet, "notes": notes}[sys.argv[1]]()
