#!/usr/bin/env python3
"""t1433: the model-free step once the scoring list vb1427 of task 1427 has ended (the hand-off's on_pass_cmd).

Reads the 18 VBench rows through tt-project/t1427/vbrows1427.py (which also rewrites RES/table-vb.txt), works out
per scene the mean L minus D and T minus D of imaging_quality, subject_consistency and background_consistency over
seeds 44/42/43, states rule (ii) of tt-project/t1427/RULE.txt per arm and scene (the rule is read, never rewritten;
the look it needs is the one task 1427 put on record, LOOK below), posts the notes `ROWS cell-rerender vbench <scene>`
(parts under 1,100 characters) and writes the done hand-off to $TTP_RESULT.

It scores nothing, starts and stops nothing and changes no recipe. Safe to run twice: a note already posted (marker
in STATE) is not posted again. Stdlib only.

usage: post1433.py [--dry]   (--dry: no note, no table file, no hand-off; prints what it would post)
exit: 0 done; 3 fewer than 18 clips scored (the list must run again: spec step 3); 4 a row is not usable;
      5 a note could not be posted. Any non-zero exit wakes a run with this output.
test overrides: T1433_RES (the look folder), T1433_STATE (markers and texts), T1433_TTP (the ttp to call)."""
import contextlib
import glob
import importlib.util
import io
import json
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True   # the import of vbrows1427.py leaves no __pycache__ in task 1427's folder

G = "/home/smarton/fasth3/tt-metal"
P = f"{G}/tt-project"
TTP = os.environ.get("T1433_TTP", f"{P}/harness/bin/ttp")
STATE = os.environ.get("T1433_STATE", "/home/smarton/fasth3/data/t1433/tmp")
RULE = f"{P}/t1427/RULE.txt"
COMMIT = "https://github.com/tenstorrent/tt-metal/commit/74d30a3909cd"
JOBS = {"motion": 487, "hedgehog": 488}
NAMES = {"motion": "moving scene", "hedgehog": "hedgehog scene"}
KINDS = {"holds": "holds", "miss": "miss", "low": "no miss: the number is low, the look not softer"}
# The look on record (task 1427, ROWS cell-rerender notes of 03:41 PST 12-07): is the arm visibly softer than D?
LOOK = {("motion", "L"): False, ("motion", "T"): True, ("hedgehog", "L"): False, ("hedgehog", "T"): False}
LOOK_TXT = {("motion", "T"): "visibly softer than D in all 3 seeds (whole-frame detail 0.57-0.79 of D)"}
NO_PUSH = "look-only rows and notes; nothing goes to ltx-rt and no serving recipe changes"
PICK = ("The pick of task #1427 stays a proposal: D for what users see now; of the fast arms L, not T; the cell "
        "stays off users until the user's own word after Steve's look.")
LIMIT = 1050   # a note part, under the 1,100 the spec sets

spec = importlib.util.spec_from_file_location("vbrows1427", f"{P}/t1427/vbrows1427.py")
vb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vb)
if os.environ.get("T1433_RES"):
    vb.RES = os.environ["T1433_RES"]
RES = vb.RES


def verdict(mean, softer):
    """rule (ii) as written: (kind, text). kind: holds | miss | low (at or under -0.010 without the look)"""
    if mean >= -0.005:
        return "holds", "holds (-0.005 or above)"
    if mean <= -0.010:
        if softer:
            return "miss", "MISS (-0.010 or lower and the look shows the arm visibly softer)"
        return "low", ("no miss by the rule as written: the number is -0.010 or lower, but the look does not show "
                          "the arm softer, and the rule needs both")
    if softer:
        return "miss", "MISS (between -0.010 and -0.005, so the look decides, and it shows the arm visibly softer)"
    return "holds", "holds (between -0.010 and -0.005, so the look decides, and it does not show the arm softer)"


def pack(head, sentences):
    """the sentences as note parts `<head> i/n: ...`, each at most LIMIT characters"""
    parts, cur = [], ""
    room = LIMIT - len(head) - len(" 9/9: ")
    for s in sentences:
        if len(s) > room:
            raise ValueError(f"a sentence of {len(s)} characters does not fit a note part")
        if cur and len(cur) + 1 + len(s) > room:
            parts.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}" if cur else s
    if cur:
        parts.append(cur)
    return [f"{head} {i}/{len(parts)}: {p}" for i, p in enumerate(parts, 1)]


def main():
    dry = "--dry" in sys.argv[1:]
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()
    sys.argv = [sys.argv[0]] + (["--no-write"] if dry else [])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = vb.main()
    table = buf.getvalue()
    last = table.strip().splitlines()[-1]
    if rc != 0:
        print(f"post1433: {last}: if the list has ended it ended short and must run again (spec step 3: ttp detach "
              f"vb1427b ... fasth3-score --list /home/smarton/fasth3/data/t1427/tmp/vb.list), nothing posted")
        return 3

    rows, mean = {}, {}
    for scene, prefix in vb.SCENES.items():
        for arm, tok in vb.ARMS.items():
            for seed in vb.SEEDS:
                r = vb.row(prefix, tok, seed)
                bad = [d for d in vb.DIMS if not r or r.get(d) is None or not 0.0 <= r[d] <= 1.0]
                if bad:
                    print(f"post1433: row {scene} {arm} s{seed} is not usable ({', '.join(bad)}): nothing posted")
                    return 4
                rows[scene, arm, seed] = r
        for arm in ("L", "T"):
            for d in vb.DIMS:
                mean[scene, arm, d] = sum(rows[scene, arm, s][d] - rows[scene, "D", s][d] for s in vb.SEEDS) / 3

    def per_seed(scene, d):
        return "; ".join(f"s{s} " + " / ".join(f"{rows[scene, a, s][d]:.4f}" for a in vb.ARMS) for s in vb.SEEDS)

    def pairs(scene, arm):
        return ", ".join(f"{RES}/pairs/{scene}-{arm}-s{s}.mp4" for s in vb.SEEDS)

    stands = {(sc, a): verdict(mean[sc, a, "imaging_quality"], LOOK[sc, a]) for sc in vb.SCENES for a in ("L", "T")}
    misses = [k for k, v in stands.items() if v[0] == "miss"]
    numbers = [k for k, v in stands.items() if v[0] == "low"]

    notes = {}
    for scene in vb.SCENES:
        iq = "imaging_quality"
        look = "; ".join(f"{a} " + (LOOK_TXT.get((scene, a), "visibly softer than D") if LOOK[scene, a]
                                    else "not softer than D") for a in ("L", "T"))
        sent = [
            f"VBench rows (0-1 scale) of this scene's 9 look clips of task #1427: h3-10eros-max (file v1t), 10 s text, "
            f"1344x768, 4 forwards, ltx-rt {COMMIT}, blx04 job {JOBS[scene]}, seeds 44/42/43. D dense; L first 2 "
            f"forwards at 2/3 size; T 3 small + learned upscale + 1 refine.",
            f"imaging_quality D / L / T: {per_seed(scene, iq)}.",
            f"Mean of arm minus D over the 3 seeds: L {mean[scene, 'L', iq]:+.4f}, T {mean[scene, 'T', iq]:+.4f}.",
            f"Rule (ii) ({RULE}, written before the clips were opened, not rewritten): a miss when that mean is "
            f"-0.010 or lower and the look shows the arm visibly softer; -0.005 or above holds; between, the look "
            f"decides.",
            f"Look on record (task #1427) in this scene: {look}.",
            f"Rule (ii) for L: {stands[scene, 'L'][1]}. Rule (ii) for T: {stands[scene, 'T'][1]}.",
        ]
        for a in ("L", "T"):
            if stands[scene, a][0] == "miss":
                each = ", ".join(f"s{s} {rows[scene, a, s][iq] - rows[scene, 'D', s][iq]:+.4f}" for s in vb.SEEDS)
                sent.append(f"MISS rows of {a}, for the coordinator to decide (the worker changes nothing): "
                            f"imaging_quality {a} minus D {each}; pairs to play, D left and {a} right: "
                            f"{pairs(scene, a)}.")
        for d in ("subject_consistency", "background_consistency"):
            sent.append(f"{d} D / L / T: {per_seed(scene, d)}; mean L-D {mean[scene, 'L', d]:+.4f}, "
                        f"T-D {mean[scene, 'T', d]:+.4f}.")
        sent.append("Rule (ii) reads imaging_quality only; no rule is set on the two consistency rows.")
        sent.append(f"Table: {RES}/table-vb.txt.")
        sent.append(PICK)
        notes[scene] = pack(f"ROWS cell-rerender vbench {scene}", sent)

    # the hand-off message (for the chat)
    logs = glob.glob(f"{RES}/vb/*-raw.log")   # the last row written, whichever list wrote it (vb1427 or a rerun)
    ended = time.strftime("%H:%M %Z %m-%d", time.localtime(max(map(os.path.getmtime, logs)))) if logs else None
    if misses == [("motion", "T")]:
        answer = (f"No. T misses rule (ii) in the moving scene (imaging quality {mean['motion', 'T', 'imaging_quality']:+.4f} "
                  f"against dense, and it looks softer there); L holds in both scenes. That agrees with the pick.")
    elif not misses:
        answer = "No. Rule (ii) counts no miss: neither fast arm falls under it in either scene."
    else:
        answer = "Rule (ii) counts a miss: " + ", ".join(f"{a} in the {NAMES[sc]}" for sc, a in misses) + "."
    for sc, a in numbers:
        answer += (f" One number to read yourself: {a} in the {NAMES[sc]} is {mean[sc, a, 'imaging_quality']:+.4f}, at or "
                   f"under -0.010, but the look does not show {a} softer there, so by the rule as written it is no miss.")
    m = [f"**Do the VBench rows change the pick for the v1 low-step 10 s text cell? {answer}** "
         f"(task #1433: the VBench rows of the 18 look clips of task #1427.)", "",
         f"Rule (ii), written before the clips were opened (`{RULE}`, not rewritten): VBench imaging quality is a miss "
         f"when the mean of arm minus dense is -0.010 or lower and the look shows the arm visibly softer; -0.005 or "
         f"above holds; between, the look decides. The look on record (task #1427): T visibly softer than D in the "
         f"moving scene in all 3 seeds, not softer in the hedgehog scene; L not softer in either scene.", "",
         "Arm minus D, mean over seeds 44 / 42 / 43 (VBench, 0-1 scale):", "",
         "| scene | arm | imaging quality | rule (ii) | subject consistency | background consistency |",
         "|---|---|---|---|---|---|"]
    for scene in vb.SCENES:
        for a in ("L", "T"):
            m.append(f"| {NAMES[scene]} | {a} | {mean[scene, a, 'imaging_quality']:+.4f} | {stands[scene, a][1]} | "
                     f"{mean[scene, a, 'subject_consistency']:+.4f} | {mean[scene, a, 'background_consistency']:+.4f} |")
    m += ["", "Imaging quality per seed, D / L / T:", "", "| scene | seed 44 | seed 42 | seed 43 |", "|---|---|---|---|"]
    for scene in vb.SCENES:
        cells = " | ".join(" / ".join(f"{rows[scene, a, s]['imaging_quality']:.4f}" for a in vb.ARMS) for s in vb.SEEDS)
        m.append(f"| {NAMES[scene]} | {cells} |")
    m.append("")
    for sc, a in misses:
        m.append(f"- **Miss of {a} in the {NAMES[sc]}**, a row to decide on; nothing was changed. Pairs to play (D left, "
                 f"{a} right): " + ", ".join(f"`{RES}/pairs/{sc}-{a}-s{s}.mp4`" for s in vb.SEEDS))
    if not misses:
        m.append("- No miss rows.")
    m.append("- **Pick (still a proposal):** D for what users see now; of the two fast arms L, not T. The cell stays "
             "off users until the user's own word after Steve's look.")
    m.append(f"- Cell: h3-10eros-max (file v1t), 10 s text, 1344x768, 4 forwards, ltx-rt {COMMIT}, blx04 jobs 487 "
             f"(moving scene) and 488 (hedgehog). D dense; L the first 2 of 4 forwards at 2/3 size; T 3 small forwards, "
             f"learned upscale, 1 refine.")
    m.append(f"- Full table with the per-seed consistency rows: `{RES}/table-vb.txt`. No device job, no render, nothing "
             f"on ltx-rt or in serving changed." + (f" The last clip's row was written {ended}." if ended else ""))
    message = "\n".join(m) + "\n"

    if dry:
        for scene in vb.SCENES:
            for n in notes[scene]:
                print(f"[{len(n)}] {n}")
        print("---- message")
        print(message)
        return 0

    os.makedirs(f"{STATE}/notes", exist_ok=True)
    posted = 0
    for scene in vb.SCENES:
        for i, n in enumerate(notes[scene], 1):
            mark = f"{STATE}/notes/{scene}{i}.posted"
            with open(f"{STATE}/notes/{scene}{i}.txt", "w") as f:
                f.write(n + "\n")
            if os.path.exists(mark):
                continue
            got = subprocess.run([TTP, "note", n], capture_output=True, text=True, timeout=120)
            if got.returncode != 0:
                print(f"post1433: ttp note failed rc {got.returncode} on {scene} part {i}: "
                      f"{(got.stderr or got.stdout).strip()[-300:]}")
                return 5
            open(mark, "w").close()
            posted += 1
    with open(f"{STATE}/message.md", "w") as f:
        f.write(message)

    parts = sum(len(v) for v in notes.values())
    line = "; ".join(f"{NAMES[sc]} {a} {mean[sc, a, 'imaging_quality']:+.4f} ({KINDS[stands[sc, a][0]]})"
                     for sc in vb.SCENES for a in ("L", "T"))
    summary = (
        f"All 18 look clips of task #1427 are scored (VBench, list vb1427" + (f", last row {ended}" if ended else "")
        + f"). Rule (ii) of {RULE}, imaging_quality arm minus D, mean of seeds 44/42/43: {line}. "
        + ("Misses: " + ", ".join(f"{a} in the {NAMES[sc]}" for sc, a in misses) + ", posted as rows with their pair "
           "paths for the coordinator to decide. " if misses else "No miss. ")
        + ("At or under -0.010 without the look showing the arm softer (no miss by the rule as written): "
           + ", ".join(f"{a} in the {NAMES[sc]}" for sc, a in numbers) + ". " if numbers else "")
        + f"Posted {parts} notes `ROWS cell-rerender vbench <scene>` ({posted} in this pass); the table is "
        f"{RES}/table-vb.txt and the chat reply is this hand-off's message. Nothing was rendered, no device job ran, "
        f"nothing changed on ltx-rt or in serving. No default-on follow-up: the pick of task #1427 stays a proposal "
        f"(D for what users see now; of the fast arms L, not T) and the cell stays off users until the user's own word "
        f"after Steve's look.")
    result = {
        "status": "done", "outcome": "kept", "summary": summary, "message": message, "no_push": NO_PUSH,
        "artifacts": [f"{RES}/table-vb.txt", f"{P}/t1433/post1433.py", f"{P}/t1433/NOTES.md", f"{STATE}/message.md"]
        + [f"{STATE}/notes/{sc}{i}.txt" for sc in vb.SCENES for i in range(1, len(notes[sc]) + 1)],
        "metrics": {"clips_scored": 18, "notes_posted": parts,
                    "mean_arm_minus_D": {f"{sc}-{a}": {d: round(mean[sc, a, d], 4) for d in vb.DIMS}
                                         for sc in vb.SCENES for a in ("L", "T")},
                    "rule_ii": {f"{sc}-{a}": stands[sc, a][0] for sc in vb.SCENES for a in ("L", "T")}},
        "tried": [], "context_gaps": [], "followups": [],
    }
    out = os.environ.get("TTP_RESULT") or f"{STATE}/result-draft.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "w") as f:
        json.dump(result, f, indent=1)
    os.replace(out + ".tmp", out)
    print(f"post1433: 18 of 18 scored; {posted} of {parts} notes posted in this pass; rule (ii): {line}; "
          f"hand-off written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
