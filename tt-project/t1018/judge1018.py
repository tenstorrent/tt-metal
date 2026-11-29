#!/usr/bin/env python3
"""t1018: the verdict of the device run on the landed head, from the files chain1018.sh leaves (results.jsonl, cmp.txt,
chain1018land.results). Prints one JSON object with the per-seed clip seconds beside job 276's.
The spec's rule: `holds` when on every steady clip the default arm (sol) ran its 4th forward sparse and the switch arm
(def, H3_SOL_COUNT_LOWRES=0) ran it dense, the arms' clip means are within 0.2 s of job 276's (5.01 s and 5.52 s), the
job and the post step ended 0, and every default clip matches job 276's of the same seed (luma PSNR >= 35 dB and PCC
>= 0.99; job 276's own default against its switch arm is 24-27 dB). `misses` when a default clip ran dense, the job
failed or a mean is off by more than 0.3 s. Anything else is `look`: a worker reads the strips.
usage: judge1018.py [--settle] [<out folder> <cmp.txt> <chain results>]
  --settle (the wait's on_pass_cmd): on `holds` reply to sulphur's note once (sulphur-reply.txt) and write the done
  hand-off to $TTP_RESULT; on anything else exit 1, so a worker wakes with the JSON above.
  T1018_DRY=<folder>: a trial of --settle that sends nothing and keeps its reply file there.
"""
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

import fasth3_ab

T = Path(__file__).resolve().parent
D = Path("/home/smarton/fasth3/data/t1018")
HEAD, TARGET, NOTE = "1bdbeebd963", 3.7, "c0518e0cf18650a6"
JOB276 = {"sol": 5.008, "def": 5.523}
SPARSE4, DENSE4 = [3, False], [0, True]

args = [a for a in sys.argv[1:] if a != "--settle"]
out, cmp_file, chain = (Path(a) for a in (args + [D / "out/1bdbeebd963c-land", D / "cmp.txt", T / "chain1018land.results"][len(args):]))
recs = [json.loads(line) for line in open(out / "results.jsonl") if line.strip()] if (out / "results.jsonl").exists() else []
steady = fasth3_ab.steady(recs)
arm = {a: sorted((r for r in steady if r["arm"] == a), key=lambda r: r["seed"]) for a in ("sol", "def")}
mean = {a: round(statistics.mean(r["wall_s"] for r in rs), 3) if rs else None for a, rs in arm.items()}
fwd4 = {a: round(statistics.mean(r["step_s"][3] for r in rs), 3) if rs else None for a, rs in arm.items()}
res = chain.read_text() if chain.exists() else ""
job = re.findall(r"job=(\d+) status=(\w+) exit=(\S+)", res)
cmp_rows = [json.loads(line[4:]) for line in open(cmp_file) if line.startswith("CMP ")] if cmp_file.exists() else []
default_cmp = [c["default"] for c in cmp_rows if isinstance(c.get("default"), dict)]

why = []
ran_ok = bool(job) and job[-1][1:] == ("completed", "0") and "post rc=0" in res and "chain done fail=0" in res
complete = all([r["seed"] for r in arm[a]] == [0, 1, 2, 3, 4] for a in arm)
sparse = complete and all(r["sol_steps"][3] == SPARSE4 for r in arm["sol"])
dense = complete and all(r["sol_steps"][3] == DENSE4 for r in arm["def"])
off = {a: round(abs(mean[a] - JOB276[a]), 3) if mean[a] is not None else None for a in arm}
match = len(default_cmp) == 5 and all(c["psnr_mean"] >= 35 and c["pcc_mean"] >= 0.99 for c in default_cmp)
if not ran_ok:
    why.append("the job or the post step did not end 0: " + " | ".join(res.split("\n")[-4:]))
if not complete:
    why.append("an arm lacks a steady clip of seeds 0-4")
if complete and not sparse:
    why.append("a default clip ran its 4th forward dense: " + str(sorted({json.dumps(r["sol_steps"]) for r in arm["sol"]})))
if complete and not dense:
    why.append("a switch-arm clip ran its 4th forward sparse")
why += ["%s mean %.3f s is %.3f s from job 276's %.3f s" % (a, mean[a], off[a], JOB276[a]) for a in arm if off[a] is not None and off[a] > 0.2]
if not match:
    why.append("default clips against job 276's: " + (json.dumps([[c["psnr_mean"], c["pcc_mean"]] for c in default_cmp]) if default_cmp else "no compare rows"))
missed = (bool(job) and not ran_ok and job[-1][1] != "killed") or (complete and not sparse) or any(o is not None and o > 0.3 for o in off.values())
verdict = "holds" if not why else "misses" if missed else "look"

log = (out / "batch/run.log").read_text(errors="replace") if (out / "batch/run.log").exists() else ""
ended = re.findall(r"job=\d+ status=\w+ exit=\S+ rc=\S+ box=\S+ (\d\d:\d\d PST)", res)
view = {
    "verdict": verdict, "why_not": why, "job": job[-1][0] if job else None, "job_ended": ended[-1] if ended else None, "head": HEAD,
    "clip_s": mean, "job276_clip_s": JOB276, "off_s": off, "fourth_forward_s": fwd4,
    "per_seed_clip_s": {a: {r["seed"]: r["wall_s"] for r in rs} for a, rs in arm.items()},
    "sol_steps (forward: [Sol step, dense])": {a: sorted({json.dumps(r["sol_steps"]) for r in rs}) for a, rs in arm.items()},
    "schedule_lines": sorted(set(re.findall(r"attention: Sol-Attn \(tau [^)]*dense layers \d+", log)) | {str(r["lowres_line"]) for r in steady}),
    "gap_to_%.1f_s" % TARGET: round(mean["sol"] - TARGET, 3) if mean["sol"] is not None else None,
    "default_vs_job276": {c["seed"]: c.get("default") for c in cmp_rows},
    "yardstick_psnr": [c["yardstick job 276 default vs its count-lowres-0"]["psnr_mean"] for c in cmp_rows],
}
print(json.dumps(view, indent=1))
if "--settle" not in sys.argv:
    sys.exit(0)
if verdict != "holds":
    sys.exit(1)

seeds = lambda a: ", ".join("%.2f" % r["wall_s"] for r in arm[a])  # noqa: E731
psnr = [c["psnr_mean"] for c in default_cmp]
same = sum(bool(c.get("same_file")) for c in default_cmp)
matched = "are the same files as job 276's on all 5 seeds" if same == 5 else "match job 276's on the same seeds (luma PSNR %.1f to %.1f dB)" % (min(psnr), max(psnr))
numbers = "default path %.2f s a clip (task 1006: 5.01 s), full-resolution forward sparse with Sol at %.2f s; with H3_SOL_COUNT_LOWRES=0 %.2f s a clip (5.52 s), that forward dense at %.2f s" % (
    mean["sol"], fwd4["sol"], mean["def"], fwd4["def"])
dry = os.environ.get("T1018_DRY")
sent = Path(dry or T) / "sulphur-reply.txt"
if not sent.exists():
    note = (
        "Please keep MINIMAX_H3_LOWRES_STEPS=0 on the workers that load v1t.safetensors (our note 923e52067fdb8240): the device result below is not a go to serve this cell. "
        "By the user's order of 03:52 PST the low-res first steps of 10Eros-Max Turbo 10 s text, and Sol on the last step with them, do not reach users before task 1020's 20-seed verdict against dense full resolution; the switch stays set until then. "
        "The result you asked for: ltx-rt %s is device-tested. blx04 job %s ran exactly that commit, 10Eros-Max v1.0 Turbo 10 s text at 4 steps (1344x768, 243 frames, t2va, one model load, seeds 0-4): %s. "
        "No error, and the default clips %s. [Authored by AI]" % (HEAD, job[-1][0], numbers, matched)
    )
    cmd = ["echo", "dry run, note 0123456789abcdef:"] if dry else ["/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp", "note", "--reply", NOTE]
    p = subprocess.run(cmd + [note], capture_output=True, text=True)
    if p.returncode != 0 or "not sent" in p.stdout:
        print("the reply to sulphur was not sent (rc %d): %s" % (p.returncode, (p.stdout + p.stderr)[-600:]))
        sys.exit(1)
    sent.write_text(p.stdout + p.stderr)
    if not dry:  # the milestone line people read live; the reply above is the one that must not repeat
        subprocess.run(["/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp", "note", "t1018: blx04 job %s on %s holds: %s; sulphur told, not a go to serve before task 1020" % (job[-1][0], HEAD, numbers)], capture_output=True)
said = sent.read_text().replace(NOTE, "")
reply_id = re.search(r"\bas ([0-9a-f]{16})\b", said) or re.search(r"\b([0-9a-f]{16})\b", said)
reply_id = reply_id.group(1) if reply_id else "sent, id in tt-project/t1018/sulphur-reply.txt"
summ = json.loads(cmp_file.with_name("sum.txt").read_text())["sol"]["reconcile"]
reconcile = " + ".join("%s %.3f" % kv for kv in summ.items()) + " = %.3f s" % mean["sol"]
gap = mean["sol"] - TARGET
message = (
    "Task #1018: the landed head 1bdbeebd963 now has its device run (blx04 job %s, ended %s 11-29), and the new default of the 10Eros-Max v1.0 Turbo 10 s text cell at 4 steps works as task #1006 measured it. "
    "Default: %.2f s a clip (job 276: 5.01 s), the full-resolution step sparse with Sol at %.2f s. With H3_SOL_COUNT_LOWRES=0: %.2f s a clip (5.52 s), that step dense at %.2f s. "
    "Per seed 0-4: default %s s; switch off %s s. No error, and the default clips %s. "
    "Gap: %.2f s against the 3.7 s target, %.2f s left. "
    "This is not a go to serve: per your 03:52 PST order the cell stays out of serving until task #1020's 20-seed check against dense full resolution is in. "
    "Sulphur got the result with that condition (note %s) and keeps MINIMAX_H3_LOWRES_STEPS=0 on the workers that load v1t.safetensors until then. Nothing was removed from ltx-rt."
    % (job[-1][0], ended[-1] if ended else "this morning", mean["sol"], fwd4["sol"], mean["def"], fwd4["def"], seeds("sol"), seeds("def"), matched, mean["sol"], gap, reply_id)
)
result = {
    "status": "done",
    "summary": "blx04 job %s ran the default path on exactly ltx-rt %s (plan of job 276, one model load, seeds 0-4) and it holds: %s. "
    "Per seed 0-4: default %s s, switch off %s s. The default clips %s. "
    "Reconcile (default arm): %s. Gap: clip %.2f s against the 3.7 s target, %.2f s left; no gap-table row changes. "
    "Sulphur was told (reply %s to %s) with the user's condition: not served before task 1020's verdict, MINIMAX_H3_LOWRES_STEPS=0 stays set. "
    "Schedule: each clip's sol_steps (forward: [Sol step, dense]) is %s by default and %s with the switch; log lines: %s. "
    "Settled model-free by tt-project/t1018/judge1018.py --settle on the spec's rule; nothing was removed from ltx-rt."
    % (job[-1][0], HEAD, numbers, seeds("sol"), seeds("def"), matched, reconcile, mean["sol"], gap, reply_id, NOTE,
       view["sol_steps (forward: [Sol step, dense])"]["sol"][0], view["sol_steps (forward: [Sol step, dense])"]["def"][0], "; ".join(view["schedule_lines"])),
    "message": message,
    "outcome": "kept",
    "conclusion": "the default path of the cell works on the landed head as task 1006 measured it; the cell stays out of serving until task 1020's verdict (user's 03:52 PST order)",
    "reconcile": reconcile,
    "gap": "clip %.2f s against the 3.7 s target, %.2f s left" % (mean["sol"], gap),
    "schedule_lines": view["schedule_lines"],
    "per_seed_clip_s": view["per_seed_clip_s"],
    "no_push": "no code change: this task ran the landed head on a device; the branch holds only NOTES.md",
    "cells": {"default": "%.3f s a clip, 4th forward sparse, job %s" % (mean["sol"], job[-1][0]),
              "count-lowres-0": "%.3f s a clip, 4th forward dense, job %s" % (mean["def"], job[-1][0])},
    "metrics": {"job": job[-1][0], "default_clip_s": mean["sol"], "count_lowres_0_clip_s": mean["def"], "default_4th_forward_s": fwd4["sol"],
                "count_lowres_0_4th_forward_s": fwd4["def"], "gap_to_3.7_s": round(gap, 3), "default_psnr_min_db": min(psnr), "note_to_sulphur": reply_id},
    "artifacts": [str(out / "results.jsonl"), str(out / "batch/run.log"), str(cmp_file.with_name("sum.txt")), str(cmp_file), str(chain)],
    "tried": [{"title": "default path of the landed head 1bdbeebd963 on blx04", "outcome": "kept", "result": "%.2f s a clip against %.2f s with the switch off" % (mean["sol"], mean["def"])}],
    "self_check": "judge1018.py applies the spec's step 4 (sparse by default from each clip's sol_steps, both means within 0.2 s of job 276's, job and post step ended 0, "
    "5 default clips at 35 dB and PCC 0.99 or more against job 276's) and was tried before the job on job 276's own files (holds), on a dense 4th forward and a mean off by 0.4 s (misses), "
    "on a mean off by 0.25 s and on missing compare rows (look), and run twice (one reply). No code diff, so no ponytail lane and no new test.",
}
if not os.environ.get("TTP_RESULT"):
    print("no $TTP_RESULT: the reply is sent (%s), the hand-off is not written" % reply_id)
    sys.exit(1)
Path(os.environ["TTP_RESULT"]).write_text(json.dumps(result, indent=1) + "\n")
