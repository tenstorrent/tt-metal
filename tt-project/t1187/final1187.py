#!/usr/bin/env python3
"""final1187.py: task #1187's last step, model-free, once the scoring chain stage2b-1187 has ended (rc 0 or not).

Rebuilds TABLE.txt (table1187.py), puts the VBench and background rows of the arms into CONCLUSION.txt and into the
chat message (MESSAGE-1187.md, its SCORE_LINES line), and writes the final hand-off (HANDOFF-1187.json) to
$TTP_RESULT (to stdout when it is not set). The rows are reported beside the rule, never judged: no verdict depends
on them, so a row that was not scored is named as such. Renders nothing, starts no scoring, touches no device;
safe to run twice. Run with python -I.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path("/home/smarton/fasth3/private/sulphur3/full-default")
RC = Path("/home/smarton/fasth3/tt-metal/tt-project/state/runs/4476/stage2b-1187.rc")
LOG = RC.with_suffix(".log")
ARMS = {44: ["d", "bh", "bq", "bf", "bx", "b", "a"], 42: ["d", "bh", "b", "a"]}
LATER = [("bh", 44), ("bq", 44), ("bf", 44), ("bx", 44), ("bh", 42)]
ERR = ("error", "Error", "FAILED", "Traceback", "refus", "bgstab failed")


def rows():
    spec = importlib.util.spec_from_file_location("table1187", HERE / "table1187.py")
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    problem = None
    try:
        table.main()
    except Exception as e:  # a half-written score row: the hand-off still goes out and says so
        problem = f"table1187.py failed: {type(e).__name__}: {e}"
    vb = {tag: v for tag, *v in table.vbench() if None not in v}
    bg = {label: ratio for label, _, _, ratio, _ in table.background()}
    return vb, bg, problem


def chain():
    rc = RC.read_text().strip() if RC.exists() else "missing"
    log = LOG.read_text(errors="replace").splitlines() if LOG.exists() else []
    ok = rc == "0" and any(line.startswith("AFTER1187 score done fail=0") for line in log)
    first = next((line for line in log if any(w in line for w in ERR)), "none")
    return ok, rc, log[-20:], first


def score_lines(vb, bg):
    out = ["**VBench and background drift** (reported beside the rule, not judged)", "",
           "| clip | subject | background | imaging | background drift against d |", "|---|---|---|---|---|"]
    missing = []
    for seed, arms in ARMS.items():
        for arm in arms:
            v = vb.get(f"{arm}-s{seed}")
            if arm == "d":
                main = bg.get("s44-d-against-main") if seed == 44 else None
                drift = "reference" + (f" ({main:.2f}x of main's)" if main else "")
            else:
                ratio = bg.get(f"s{seed}-{arm}-against-d")
                drift = f"{ratio:.2f}x" if ratio else "not scored"
                if not ratio:
                    missing.append(f"background row of {arm} on seed {seed}")
            if v:
                out.append(f"| seed {seed} {arm} | {v[0]:.4f} | {v[1]:.4f} | {v[2]:.4f} | {drift} |")
            else:
                out.append(f"| seed {seed} {arm} | not scored | not scored | not scored | {drift} |")
                missing.append(f"VBench of {arm} on seed {seed}")
    out += ["", "subject, background: VBench consistency; imaging: VBench imaging quality. Drift: the mean drift of the "
            "still background in pixels a frame, as a ratio to arm d of the same seed. Seed 44's drift mixes the two "
            "scenes of a clip with a cut; on seed 42 the camera moves."]
    return out, missing


def later(vb, bg):
    """The later arms beside arm d: their VBench values, the largest gap to d, their background ratios."""
    vals, gap, ratios = [], 0.0, []
    for arm, seed in LATER:
        v, d = vb.get(f"{arm}-s{seed}"), vb.get(f"d-s{seed}")
        if v:
            vals.append(f"{arm}-s{seed} {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}")
            if d:
                gap = max([gap] + [abs(x - y) for x, y in zip(v, d)])
        ratio = bg.get(f"s{seed}-{arm}-against-d")
        if ratio:
            ratios.append(f"seed {seed} {arm} {ratio:.2f}x")
    return vals, gap, ratios


def wrap(text, width=104):
    lines, cur = [], ""
    for word in text.split():
        if cur and len(cur) + 1 + len(word) > width:
            lines.append(cur)
            cur = "  " + word
        else:
            cur = f"{cur} {word}" if cur else word
    return lines + [cur]


def conclusion(vals, gap, ratios, missing):
    path = OUT / "CONCLUSION.txt"
    text = path.read_text()
    text = text.replace("are in TABLE.txt; their lines below are marked where they were still being scored.",
                        "are in TABLE.txt and under 'Beside the rule' below.")
    text = text.replace("bh, bq, bf, bx: TABLE.txt.", "The later arms: below.")
    lines = text.split("\n")
    end = next(i for i, line in enumerate(lines) if line.startswith("- Seconds a forward are copied"))
    start = next((i for i, line in enumerate(lines[:end]) if line.startswith("- The later arms")), end)
    new = wrap("- The later arms, VBench (subject, background, imaging): " + ("; ".join(vals) or "none scored")
               + (f": within {gap:.3f} of d of the same seed on every dimension." if vals else "."))
    new += wrap("- The later arms, background stability against d: " + (", ".join(ratios) or "none scored") + ".")
    if missing:
        new += wrap("- The later arms, not scored: " + "; ".join(missing) + ".")
    lines[start:end] = new
    tmp = path.with_name(".CONCLUSION.txt.tmp")
    tmp.write_text("\n".join(lines))
    tmp.replace(path)


def main():
    vb, bg, problem = rows()
    ok, rc, tail, first = chain()
    table, missing = score_lines(vb, bg)
    vals, gap, ratios = later(vb, bg)
    conclusion(vals, gap, ratios, missing)
    if missing:
        table += ["", "Not scored: " + "; ".join(missing) + f" (the scoring chain ended rc {rc}; first error line of its log: {first})."]
    elif vals:
        table += ["", f"bh, bq, bf and bx are within {gap:.3f} of the seven-off (d) on every VBench dimension."]
    message = (HERE / "MESSAGE-1187.md").read_text().rstrip("\n").replace("SCORE_LINES", "\n".join(table))
    result = json.loads((HERE / "HANDOFF-1187.json").read_text())
    result["message"] = message
    if missing or not ok or problem:
        result["summary"] += (" Scoring: the chain stage2b-1187 ended rc " + rc + "; not scored: " + ("; ".join(missing) or "nothing")
                              + ("; " + problem if problem else "") + f". First error line of its log: {first}. Its last 20 lines: "
                              + " | ".join(line[:160] for line in tail) + ". These rows are reported beside the rule, so no verdict changes.")
    else:
        result["summary"] += (f" VBench and background rows of all 11 clips are in TABLE.txt: the four later arms are within {gap:.3f} "
                              "of the seven-off on every VBench dimension (reported, not judged).")
    result.setdefault("metrics", {})["vbench_later_arms_max_gap_to_d"] = round(gap, 4)
    result["metrics"]["score_rows_missing"] = len(missing)
    text = json.dumps(result, indent=1)
    out = os.environ.get("TTP_RESULT")
    if out:
        tmp = Path(out + ".tmp")
        tmp.write_text(text)
        tmp.replace(out)
        print("FINAL1187 wrote", out, "| chain rc", rc, "| missing:", missing or "none", "| gap to d:", round(gap, 4))
    else:
        sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
