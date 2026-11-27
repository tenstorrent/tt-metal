#!/usr/bin/env python3
"""t807: model-free final hand-off (the wait's on_pass_cmd). Fills report.md's marks from the VBench results at
hand and writes the result.json named by $TTP_RESULT. Safe to run twice. T807_DRY=1 makes no ttp call."""
import json
import os
import re
import subprocess
from pathlib import Path

P = Path("/home/smarton/fasth3/tt-metal")
D = P / "tt-project/t807"
O = Path("/home/smarton/fasth3/data/t807/vb")
ARMS = {"d1": "d1", "card13": "card13", "card10": "card10", "c168": "c@1.68", "c197": "c@1.97", "wf10": "wf10"}
AB = {"subject_consistency": "subject", "background_consistency": "background", "imaging_quality": "imaging", "motion_smoothness": "motion"}
with open(O / "vbench-final.md", "w") as f:
    subprocess.run([str(P / "python_env/bin/python"), "-I", str(D / "vbsum807.py"), str(O)], stdout=f, check=True)
vb = json.loads((O / "vbench.json").read_text())
fill, safe, bad, part = {}, {8: [], 4: []}, {8: [], 4: []}, {8: [], 4: []}
for n, cell, want in ((8, "eros8_f158", 4), (4, "eros4_f158", 3)):
    for key, arm in ARMS.items():
        rows = [r for r in vb if r["cell"] == cell and r["arm"] == arm and "dim" in r]
        low = [AB[r["dim"]] for r in rows if r["gap"] < 0 and r["verdict"] != "within spread"]
        fill[f"vb{n}.{key}"] = "; ".join(f"{AB[r['dim']]} {r['gap']:+.3f} {r['verdict']}" for r in rows) or "not scored yet"
        if low:
            v = "not quality-safe: " + ", ".join(low) + " below dense's spread"
            bad[n].append(arm)
        elif len(rows) == want and all(r["n"] == 5 for r in rows):
            v = "video quality-safe (VBench within spread, stills clean); misses the PSNR/audio gate, audio not judged by ear"
            safe[n].append(arm)
        else:
            v = f"open: {len(rows)} of {want} VBench dimensions scored, none below spread; stills clean; misses the PSNR/audio gate"
            part[n].append(arm)
        fill[f"v{n}.{key}"] = v
names = lambda x: ", ".join(x) or "none"
done_vb = not part[8] and not part[4]
fill["ANSWER"] = (
    "**Answer.** On the v1.0 file sulphur serves, no card setting passes our PSNR/audio gate: every Sol arm gives a different take of "
    "the clip (PSNR 15.5-21.0 dB against 23, audio cosine 0.68-0.81 against 0.88). By partial VBench against dense plus the stills, "
    f"video quality-safe at 8 forwards: {names(safe[8])}; not safe: {names(bad[8])}; scoring not finished: {names(part[8])}. "
    f"At 4 forwards: safe {names(safe[4])}; not safe {names(bad[4])}; not finished {names(part[4])}. "
    "The card's \"13%\" and \"10%\" are the share kept; our threshold needs tau 1.68 and 1.97 to keep that (tau 1.13 and 1.28 keep 21% and 18.5%). "
    "Savings: a sparse step is 1.36x (d1) to 1.50x (10% kept) of dense, under the 1.55x bar. The 6 s clip goes from 9.85 s to 7.66-7.92 s at 8 forwards "
    "and from 5.83 s to 4.26-4.62 s at 4; the 10 s clip from 16.87 s to 13.8 s (1.22x), still 10.1 s over NVIDIA's 3.7 s. Audio was compared by cosine only, not by ear.")
fill["V10S"] = """**v1.0, 8 forwards, 10 s (243 frames), seed 0, dense and the arms alternating 3 times in one job (blx04 job 809, with #794's fix).**

| arm | share kept | later-step ms | x dense | whole clip s (3 reps) | median s | x dense | PSNR dB | PCC | audio cos |
|---|---|---|---|---|---|---|---|---|---|
| dense | - | 1889 | 1.00 | 16.81, 16.87, 17.10 | 16.87 | 1.00 | - | - | - |
| card13 | 19.3% | 1382 | 1.37 | 13.82, 13.79, 13.92 | 13.82 | 1.22 | 22.3 | 0.966 | 0.82 |
| card10 | 16.8% | 1357 | 1.39 | 13.87, 14.10, 13.72 | 13.87 | 1.22 | 21.7 | 0.961 | 0.81 |

Each arm's 3 repetitions give the same clip, so Sol repeats at 10 s with the fix. Reconcile, card13: 2.19 + 10.17 + 1.46 = 13.82 s. Gap to NVIDIA's 3.7 s: 10.1 s."""
fill["BETA7"] = """**beta7 first read, 6 s, seeds 0-1 (blx04 job 814).** Weights: `10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors`; identity with the served file unverified. d1 rows: pre-fix, speed only.

| forwards | arm | share kept | later-step ms | x dense | whole clip s | PSNR dB mean / min | audio cos mean / min |
|---|---|---|---|---|---|---|---|
| 8 | dense | - | 1048 | 1.00 | 10.32 | - | - |
| 8 | d1 | - | 771 | 1.36 | 8.77 | pre-fix | pre-fix |
| 8 | card13 | 20.9% | 752 | 1.39 | 8.36 | 19.4 / 18.4 | 0.71 / 0.50 |
| 8 | card10 | 18.3% | 740 | 1.42 | 7.92 | 18.5 / 17.5 | 0.69 / 0.45 |
| 8 | wf10 | 18.5% | 751 | 1.40 | 8.59 | 13.5 / 13.4 | 0.68 / 0.56 |
| 4 | dense | - | 1045 | 1.00 | 5.91 | - | - |
| 4 | d1 | - | 770 | 1.36 | 5.13 | pre-fix | pre-fix |
| 4 | card13 | 21.1% | 752 | 1.39 | 4.56 | 18.9 / 18.1 | 0.89 / 0.88 |
| 4 | card10 | 18.5% | 742 | 1.41 | 4.54 | 18.6 / 18.0 | 0.89 / 0.89 |
| 4 | wf10 | 18.6% | 751 | 1.39 | 4.63 | 14.5 / 14.4 | 0.85 / 0.84 |

Same picture as v1.0: the tau-to-share mapping agrees within 0.3 points and no arm passes the PSNR gate. No VBench on beta7."""
fill["STILLS_B7"] = "Beta7 stills were not viewed (first read on 2 seeds)."
fill["JOBS"] = "blx04 broker jobs 803 and 805 (v1.0 6 s), 807 (c@1.68, c@1.97), 809 (10 s row), 814 (beta7): 5 jobs, each at most 600 s."
fill["FOLLOWUPS"] = ("**Proposals (not started).** (1) A fixed-share (top-k) mode for Sol, so \"13% kept\" is set directly instead of through a tau "
                     "that depends on the checkpoint. (2) A per-step tau list, so early forwards keep more than late ones.")
text = re.sub(r"\{\{([^}]+)\}\}", lambda m: fill.get(m[1], "n/a"), (D / "report.md").read_text())
res = {
    "status": "done", "outcome": "kept", "no_push": "measurement and notes only",
    "summary": f"10Eros-Max card sparsity arms on the public v1.0 file (blx04 jobs 803, 805, 807, 809, 814): every Sol arm misses the PSNR/audio gate (15.5-21.0 dB, audio cosine 0.68-0.81). Partial VBench plus stills: video quality-safe at 8 forwards: {names(safe[8])}; not safe: {names(bad[8])}; not finished: {names(part[8])}; at 4 forwards safe: {names(safe[4])}; not safe: {names(bad[4])}; not finished: {names(part[4])}. A sparse step is 1.36-1.50x of dense (bar 1.55x); 6 s clip 9.85 -> 7.66-7.92 s, 10 s clip 16.87 -> 13.8 s. Written model-free by final807.py from the VBench results at hand.",
    "message": text,
    "artifacts": ["tt-project/t807/eval-final.md", "tt-project/t807/report.md", str(O / "vbench-final.md"), "/home/smarton/fasth3/data/t807/out/v1/stills/"],
    "cells": ["beta7-8f", "beta7-4f", "v1-8f", "v1-4f", "v1-10s"],
    "metrics": {"sparse_step_x_dense": "1.36-1.50", "clip_6s_8f_s": "9.85 -> 7.66-7.92", "clip_10s_s": "16.87 -> 13.82", "vbench_safe_8f": names(safe[8]), "vbench_open_8f": names(part[8])},
    "followups": [] if done_vb else [{"title": "continue: finish the partial VBench of #807's v1.0 clips and amend the verdicts",
        "spec": "CPU only on blx04, no device job. Relaunch `bash tt-project/t807/vb807.sh` with `ttp detach` (it skips scored clips and scores through harness/bin/fasth3-score under the 4-place cap); when tt-project/t807/vb807.done is newer than the launch, run `python_env/bin/python -I tt-project/t807/final807.py` with TTP_RESULT set and report the verdict table. Not finished at hand-off: 8 forwards: " + names(part[8]) + "; 4 forwards: " + names(part[4]) + "."}],
}
Path(os.environ["TTP_RESULT"]).write_text(json.dumps(res, indent=1) + "\n")
if not os.environ.get("T807_DRY"):
    ev = "t807 report (result.json message), eval-final.md, vbench-final.md; VBench " + ("complete" if done_vb else "partial")
    subprocess.run([str(P / "tt-project/harness/bin/ttp"), "obligation", "receipt" if done_vb else "progress", "o130", ev], check=False)
print(f"final807: wrote the hand-off ({len(text)} characters; VBench {'complete' if done_vb else 'partial'})")
