#!/usr/bin/env python3
"""t772 hand-off builder, model-free. Reads what is on disk and writes the hand-off JSON:

  finish772.py wait  <out.json>   # the verdict from the rows in hand (run 3097's waiting hand-off, before its wait fields)
  finish772.py final <out.json>   # after wait772.sh passed: adds the 6 s VBench verdict and the 10 s d2 rows, and
                                  # appends them to RESULTS.md once

Base: the final hand-off run 3074 prepared (its on_pass and followups). No scoring and no device work happens here.
"""
import json
import os
import sys
import time
from pathlib import Path

P = Path("/home/smarton/fasth3/tt-metal")
T = P / "tt-project/t772"
D = Path("/home/smarton/fasth3/data/t772")
VB = D / "vb"
CELL = "lightx2v_f158"
MARK_DB, MARK_COS = 23.0, 0.88


def now():
    # the project's home zone is PST (UTC-8, no DST in late November)
    return time.strftime("%H:%M PST %m-%d", time.gmtime(time.time() - 8 * 3600))


def scored(arm):
    n = 0
    for f in VB.glob(f"{CELL}.{arm}_*_ex1_s*.log"):
        if any(x.startswith("VB ") for x in f.read_text(errors="replace").splitlines()):
            n += 1
    return n


def verdicts(node, path=()):
    """every {..., "verdict": ...} entry of a vbench_<arm>.json summary, as (name, entry)"""
    if isinstance(node, dict):
        if "verdict" in node:
            yield " ".join(path), node
        else:
            for k, v in node.items():
                yield from verdicts(v, path + (str(k),))


def vbench(arm):
    f = VB / f"vbench_{CELL}.{arm}.json"
    out = {"arm": arm, "clips": scored(arm), "dense_clips": scored("dense"), "dims": 0}
    if not f.exists():
        return out
    by = {}
    for name, e in verdicts(json.loads(f.read_text()).get("summary", {})):
        by.setdefault(e["verdict"], []).append(f"{name} ({e.get('gap', 0):+.4f}, n {e.get('n')})")
    out["dims"] = sum(len(v) for v in by.values())
    out["by"] = by
    return out


def vb_text(v):
    head = f"{v['clips']} of 10 sparse clips and {v['dense_clips']} of 10 dense clips scored"
    if not v["dims"]:
        return f"VBench at 6 s is not scored ({head})."
    by = v["by"]
    parts = [f"{len(by.get('within spread', []))} of {v['dims']} scores within the seed spread"]
    for k, label in (("lower", "lower"), ("higher", "higher"), ("outside spread, not significant", "outside the spread but not significant")):
        if by.get(k):
            parts.append(f"{len(by[k])} {label}: " + "; ".join(by[k]))
    full = "" if v["clips"] == 10 and v["dense_clips"] == 10 else " (incomplete)"
    return f"VBench at 6 s{full}, {head}: " + ", ".join(parts) + "."


def rows10():
    """LightX2V d2 rows at 243 frames from eval.json, written by eval772.py --only lightx2v_f243"""
    f = D / "out/eval.json"
    if not f.exists():
        return []
    try:
        rows = json.loads(f.read_text())
    except ValueError:
        return []
    rows = rows if isinstance(rows, list) else rows.get("rows", [])
    return [r for r in rows if r.get("cell") == "lightx2v_f243" and r.get("arm") == "d2" and "psnr_mean" in r]


def ten_text(rows):
    if not rows:
        log = (T / "c6.log").read_text(errors="replace").splitlines() if (T / "c6.log").exists() else []
        last = log[-1][:220] if log else "no chain log"
        return f"No 10 s rows for LightX2V: the blx04 chain c6 made none (its last line: {last}).", False
    out, ok = [], len(rows) == 2
    for r in sorted(rows, key=lambda r: r["task"], reverse=True):
        n = len(r.get("psnr", {}))
        good = r["psnr_mean"] >= MARK_DB and r["cos_mean"] >= MARK_COS and n == 5
        ok = ok and good
        dense = r["wall_s"] * r["x_e2e"]
        out.append(
            f"{r['task']} clip {dense:.2f} -> {r['wall_s']:.2f} s ({r['x_e2e']:.2f}x), sparse step {r['dense_ms_step']:.0f} -> "
            f"{r['ms_step']:.0f} ms ({r['x_step']:.2f}x), {r['psnr_mean']:.1f} dB, audio {r['cos_mean']:.3f}, {n} seeds"
            + ("" if good else " (misses a mark)")
        )
    return "10 s (243 frames): " + "; ".join(out) + (". Both first marks pass." if ok else ". The first marks do not all pass."), ok


MODELS = (
    "- HyperFlow (8 steps): no setting passes. Best 21.5 dB / audio 0.88 (fl2v) and 18.9 dB / 0.82 (t2v); sparse steps are 1.24-1.43x faster.\n"
    "- 10Eros-Max (4 and 8 steps): no setting passes: 16-20 dB, audio 0.48-0.90; sparse steps are 1.21-1.37x faster. "
    "Measured on the beta7 file; the v1.0 file's row comes from the card-settings task (#807).\n"
    "- Base H3: fails on 1 seed (21.7 dB, audio 0.51), 61.3 -> 45.9 s.\n"
    "Marks, fixed before the data: against the dense clip of the same seed, video PSNR at least 23 dB and audio cosine at least 0.88, "
    "VBench not worse, no visible loss in stills.\n"
)
LX = (
    "- LightX2V (4 steps): one setting passes the two first marks at 6 s on 5 seeds (first 2 steps dense, first 2 blocks dense). "
    "t2v: clip 6.19 -> 5.36 s (1.15x), sparse step 1191 -> 840 ms (1.42x), 30.0 dB, audio 0.96. "
    "fl2v: 6.93 -> 6.37 s (1.09x), 1302 -> 1057 ms (1.23x), 32.6 dB, audio 0.97. "
    "Denoise alone is 1.17x / 1.10x against the 1.3x target, because only 2 of the 4 steps can be sparse. "
)


def main():
    mode, dest = sys.argv[1], Path(sys.argv[2])
    prev = json.loads((P / "tt-project/state/runs/3074/result.json").read_text())
    out = dict(prev["on_pass"])
    out["followups"] = [dict(f) for f in prev["followups"]]
    out["no_push"] = prev["no_push"]
    cells = list(prev["cells"])
    rest = out["summary"].split("not finished. ", 1)[-1]
    cap = (
        "Scoring on blx04 (user msg #1108): no new scoring was started after the order; this task's two VBench drivers ran "
        "inside the cap of 4 under harness/bin/fasth3-vbcap, and 5 not-yet-started clips of the no-sinks arm, which had "
        "already failed the audio mark, were skipped (lock dirs, nothing killed)."
    )
    if mode == "wait":
        out["summary"] = (
            "partial, verdict from the rows in hand: Sol stays off by default on every H3 model; cells chosen_10s and "
            "quality_5seeds are not finished (LightX2V VBench is still scoring under the blx04 cap; the 10 s d2 chain c6 "
            "waits behind sulphur's hold on blx04). " + rest + " " + cap
        )
        out["message"] = (
            f"Sol on H3, per model (state at {now()}): Sol stays off by default on every model for now.\n"
            + LX
            + "Not on by default yet: its VBench scoring is still running (slower under the 4-process cap on blx04) and its "
            "10 s run waits behind sulphur's hold on blx04.\n" + MODELS
            + "Scoring on blx04: I started no new scoring after your order; mine runs inside the cap of 4, and I dropped 5 "
            "clips of a setting that had already failed.\n"
            "Code: branch ttp/t772-sol-land (2de4abecc017), Sol off by default, in review, not landed.\n"
            "Next: the VBench scores and the 10 s rows are read by a script when they finish (likely about 09:00 PST), then "
            "LightX2V is decided."
        )
    else:
        v, vhf = vbench("d2"), vbench("hf")
        vt = vb_text(v)
        tt, ten_ok = ten_text(rows10())
        if rows10():
            cells.append("chosen_10s")
        if v["dims"] and v["clips"] == 10 and v["dense_clips"] == 10:
            cells.append("quality_5seeds")
        left = [c for c in ("chosen_10s", "quality_5seeds") if c not in cells]
        worse = bool(v.get("by", {}).get("lower"))
        out["summary"] = (
            "Sol stays off by default on every H3 model"
            + (f"; not finished: {', '.join(left)}. " if left else "; all cells have rows. ")
            + f"LightX2V d2: {vt} {tt} The default-on decision for LightX2V (frames at full size, then the switch keyed by "
            "LoRA file) is the continue: follow-up; this step was model-free. " + rest + " " + cap
        )
        out["message"] = (
            f"Sol on H3, LightX2V results ({now()}): Sol is still off by default on every model.\n"
            f"- {vt}\n- {tt}\n"
            + ("- VBench shows a lower score, so LightX2V does not go on by default as it is.\n" if worse else "")
            + "- HyperFlow, 10Eros-Max (4 and 8 steps) and base H3 have no passing setting and stay dense (numbers as sent before).\n"
            "Left for LightX2V: a look at the frames at full size and, if that is clean and the marks above pass, turning Sol on "
            "for LightX2V only. That is a follow-up task; the code branch ttp/t772-sol-land (Sol off by default) is in review."
        )
        out["metrics"] = dict(out.get("metrics", {}))
        out["metrics"].update({"vbench_6s_d2": v, "vbench_6s_hf_partial": vhf, "rows_10s_d2": rows10(), "marks_10s_pass": ten_ok})
        out["artifacts"] = list(out.get("artifacts", [])) + [
            str(VB / f"vbench_{CELL}.d2.txt"), str(VB / f"vbench_{CELL}.d2.json"), str(T / "c6.log"), str(T / "c6.results"),
            str(T / "RESULTS.md"), str(T / "finish772.sh"),
        ]
        out["followups"][0]["spec"] += (
            f" State from the model-free finish step at {now()}: {vt} {tt} The no-sinks arm (hf) has VBench on at most 5 "
            "clips: it had already failed the audio mark. Scoring on blx04 is capped at 4 FastH3 processes (user msg #1108): "
            "start at most one scoring process at a time there, or use the shared harness/bin/fasth3-score once it exists."
        )
        res = T / "RESULTS.md"
        if os.environ.get("FINISH772_DRY") != "1" and "## VBench and 10 s rows for LightX2V d2 (finish step)" not in res.read_text():
            txt = (VB / f"vbench_{CELL}.d2.txt").read_text() if (VB / f"vbench_{CELL}.d2.txt").exists() else "(no verdict file)\n"
            with res.open("a") as fh:
                fh.write(
                    f"\n## VBench and 10 s rows for LightX2V d2 (finish step)\n\nWritten {now()} by finish772.sh, model-free.\n\n"
                    f"{vt}\n\n```\n{txt}```\n\n{tt}\n\nSol stays off by default on every model; the LightX2V decision is the continue: follow-up.\n"
                )
    out["cells"] = cells
    out["self_check"] = (out.get("self_check") or "") + (
        " Run 3097: the verdict and numbers are those of RESULTS.md (blx04 jobs 808, 813, 810 and earlier); nothing was "
        "re-measured. The VBench and 10 s lines of the final hand-off are filled by finish772.py from the score files and "
        "eval.json, not judged by a model: the stills look and the default-on decision are left to the follow-up."
    )
    dest.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
