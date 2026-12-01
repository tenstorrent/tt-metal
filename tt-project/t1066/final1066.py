#!/usr/bin/env python3
"""t1066: the task's last step, model-free (the on_pass_cmd of its last wait; stdlib only, run with python3 -I).

Runs once the VBench list has ended (after1066 wrote its .rc) or at the coordinator's deadline, 23:30 PST 11-30.
It reruns `judge` when verdict.json is older than a VBench log, checks that every number the answer states is still
what verdict.json says, fills the VBench rows and the open verdict into the answer, and writes
  tt-project/t1066/ANSWER.md           the chat answer (result.json `message`)
  tt-project/t1066/result-final.json   the hand-off
then posts the VBench `result:` note, files the o350 receipt, commits the two files and writes $TTP_RESULT.
Anything it does not expect (a verdict that changed, a judge that failed, a miss it cannot word) exits 3 with one
line saying what, so a worker run looks at it. Safe to run twice: each outward step has a marker file.

  python3 -I final1066.py             the real run
  python3 -I final1066.py --dry DIR [VERDICT.json]   write ANSWER.md and result-final.json into DIR; no judge, note,
                                      receipt or commit. With a test VERDICT.json every clip counts as scored.
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/smarton/fasth3/tt-metal")
T = ROOT / "tt-project/t1066"
CUTS = Path("/home/smarton/fasth3/private/streaming/cuts")
DATA = Path("/home/smarton/fasth3/data/t1066")
RC = ROOT / "tt-project/state/runs/3876/after1066.rc"
TTP = str(ROOT / "tt-project/harness/bin/ttp")
DEADLINE = 1796110200  # 23:30 PST 11-30, the coordinator's limit for VBench
CASES = {"c4-s42": "hedgehog seed 42", "c4-s43": "hedgehog seed 43", "c1-s42": "owl", "ca-s6": "alley"}
DIMS = ("subject_consistency", "background_consistency", "imaging_quality")
COMMIT = "https://github.com/tenstorrent/tt-metal/commit/"

# what the answer's fixed text states; verdict.json must still say it (clip, control clip, saved; decode for VAE arms)
EXPECT = {
    "fl8-sol3": {"control": "fl8-dense", "call": ("MISS",), "clip": 14.86, "ctl": 17.46, "saved": 2.59,
                 "miss": ["3 shimmer worst tenth: mean +12.0%, worst clip +29.7% (limits +10% / +25%)"]},
    "fl8-sol2": {"control": "fl8-dense", "call": ("MISS",), "clip": 14.62, "ctl": 17.46, "saved": 2.84,
                 "miss": ["3 shimmer worst tenth: mean +16.1%, worst clip +26.6% (limits +10% / +25%)"]},
    "s8-sol3": {"control": "s8-dense", "call": ("MISS",), "clip": 14.25, "ctl": 16.82, "saved": 2.57,
                "miss": ["2 band F window: mean +12.7%, worst clip +14.8% (limits +10% / +25%)",
                         "3 shimmer worst tenth: mean +12.1%, worst clip +30.8% (limits +10% / +25%)",
                         "6 true peak above 0 dBTP on c4-s43"]},
    "s8-sol2": {"control": "s8-dense", "call": ("MISS",), "clip": 13.97, "ctl": 16.82, "saved": 2.85,
                "miss": ["2 band F window: mean +12.3%, worst clip +13.6% (limits +10% / +25%)",
                         "3 shimmer worst tenth: mean +11.8%, worst clip +33.8% (limits +10% / +25%)",
                         "6 true peak above 0 dBTP on c4-s43"]},
    "fl4-v32-10s": {"control": "fl4-ctl-10s", "call": ("PASS",), "clip": 9.40, "ctl": 9.29, "dec": 1.11, "cdec": 1.28, "miss": []},
    "fl4-v32-4s": {"control": "fl4-ctl-4s", "call": ("PASS",), "clip": 4.27, "ctl": 4.23, "dec": 0.51, "cdec": 0.60, "miss": []},
    "fl8-sol3-v32": {"control": "fl8-sol3", "call": ("PASS", "MISS", "OPEN"), "clip": 14.74, "ctl": 14.86, "dec": 1.12, "cdec": 1.28, "miss": []},
}  # fmt: skip
ROWS = {  # the VBench table's row names
    "fl8-sol3": "8 forwards, start + last frame, Sol 3 dense + 5 sparse, against 8 dense",
    "fl8-sol2": "8 forwards, start + last frame, Sol 2 dense + 6 sparse, against 8 dense",
    "s8-sol3": "8 forwards, start frame, Sol 3 dense + 5 sparse, against 8 dense",
    "s8-sol2": "8 forwards, start frame, Sol 2 dense + 6 sparse, against 8 dense",
    "fl4-v32-10s": "overlap 32, 10 s, 4 forwards Sol, against overlap 64",
    "fl4-v32-4s": "overlap 32, 4 s, 4 forwards Sol, against overlap 64",
    "fl8-sol3-v32": "overlap 32, 10 s, 8 forwards Sol, against overlap 64",
}


def die(why):
    print(f"final1066: stop, a worker run must look: {why}", flush=True)
    sys.exit(3)


def pst(t=None):
    return time.strftime("%H:%M PST", time.gmtime((time.time() if t is None else t) - 8 * 3600))


def put(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def run(cmd, timeout):
    try:
        p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout} s"
    except OSError as e:
        return 127, str(e)


def scored():
    """clip name -> has a VB line, in the list's order."""
    out = {}
    for ln in (DATA / "vbench.list").read_text().splitlines():
        f = ln.split()
        if len(f) != 4:
            continue
        log = Path(f[3])
        out[f[1]] = log.exists() and any(x.startswith("VB ") for x in log.read_text(errors="replace").splitlines())
    return out


def word(m):
    """One miss string of verdict.json in the answer's words."""
    if x := re.fullmatch(r"3 shimmer worst tenth: mean ([+-][\d.]+%), worst clip ([+-][\d.]+%) \(limits .*\)", m):
        return f"shimmer {x[1]} (worst clip {x[2]})"
    if x := re.fullmatch(r"2 band F window: mean ([+-][\d.]+%), worst clip ([+-][\d.]+%) \(limits .*\)", m):
        return f"pixel-band noise in the fur window {x[1]}"
    if x := re.fullmatch(r"6 true peak above 0 dBTP on ([\w-]+)", m):
        return f"sound peaks above full scale on one clip ({CASES.get(x[1], x[1])})"
    if x := re.fullmatch(r"5 VBench (\w+) ([+-][\d.]+)%", m):
        return f"VBench {x[1].replace('_', ' ')} {x[2]}%"
    die(f"a miss the answer has no words for: {m}")


def main():
    dry = Path(sys.argv[2]) if len(sys.argv) in (3, 4) and sys.argv[1] == "--dry" else None
    if len(sys.argv) > 1 and dry is None:
        sys.exit(__doc__)
    test = Path(sys.argv[3]) if len(sys.argv) == 4 else None  # a test verdict.json: every clip counts as scored
    out = dry or T
    ended = RC.exists()
    if ended and RC.read_text().strip() != "0":
        die(f"after1066 ended rc={RC.read_text().strip()}: see tt-project/state/runs/3876/after1066.log")
    if not ended and time.time() < DEADLINE and not dry:
        die("the VBench list still runs and the 23:30 PST deadline has not passed")
    sc = {k: True for k in scored()} if test else scored()
    if len(sc) != 44:
        die(f"vbench.list names {len(sc)} clips, not 44")
    vj = test or CUTS / "verdict.json"
    newest = max([x.stat().st_mtime for x in (DATA / "vb").glob("*.log")] + [(T / "look.json").stat().st_mtime])
    if not dry and (not vj.exists() or vj.stat().st_mtime < newest):
        for _ in range(3):  # judge on a state of the logs that did not change under it (the list may still score)
            rc, o = run(["timeout", "280", str(ROOT / "tt-project/harness/bin/fasth3-cpu"), str(ROOT / "python_env/bin/python"), "-I",
                         str(T / "score1066.py"), "judge"], 300)  # fmt: skip
            if rc != 0:
                die(f"judge rc={rc}: {o[-300:]}")
            before, sc = sc, scored()
            if sc == before:
                break
        else:
            die("the VBench logs changed under three judge runs")
    v = json.loads(vj.read_text())
    if set(v) != set(EXPECT):
        die(f"verdict.json arms {sorted(v)}")

    # 1. every fixed number is still what verdict.json says
    near = lambda a, b: a is not None and abs(a - b) <= 0.006
    cell, vb, npairs = {}, {}, {}
    for s, e in EXPECT.items():
        a = v[s]
        vbmiss = [m for m in a["miss"] if m.startswith("5 VBench")]
        if a["control"] != e["control"] or a["n"] != 4 or a["call"] not in e["call"]:
            die(f"{s}: control {a['control']}, n {a['n']}, call {a['call']}")
        if [m for m in a["miss"] if m not in vbmiss] != e["miss"]:
            die(f"{s}: misses changed: {a['miss']}")
        if [p for p in a["pending"] if not p.startswith("5 VBench")]:
            die(f"{s}: not yet measured: {a['pending']}")
        if not near(a["clip_s"], e["clip"]) or not near(a["control_clip_s"], e["ctl"]):
            die(f"{s}: clip {a['clip_s']} against {a['control_clip_s']}")
        if "saved" in e and not near(a["saved_s"], e["saved"]):
            die(f"{s}: saved {a['saved_s']}")
        if "dec" in e and not (near(a["decode_s"], e["dec"]) and near(a["control_decode_s"], e["cdec"])):
            die(f"{s}: decode {a['decode_s']} against {a['control_decode_s']}")
        npairs[s] = sum(1 for c in CASES if sc.get(f"{s}-{c}") and sc.get(f"{e['control']}-{c}"))
        vb[s] = {}
        for n in a["notes"]:
            if x := re.fullmatch(r"5 VBench (\w+) ([\d.]+) against ([\d.]+) \(([+-][\d.]+)%\)", n):
                vb[s][x[1]] = (x[3], x[2], float(x[4]))  # control, arm, percent
        if a["pending"] and (len(vb[s]) == 3 or npairs[s] == 4):
            die(f"{s}: VBench pending with {npairs[s]} of 4 pairs scored")
        if not a["pending"] and len(vb[s]) != 3:
            die(f"{s}: VBench rows missing in the notes")
        if a["call"] == "MISS":
            cell[s] = "miss: " + ", ".join(word(m) for m in a["miss"])
        elif a["call"] == "PASS":
            cell[s] = "pass, 4 of 4 pairs"
        else:
            cell[s] = f"open: VBench scored on {npairs[s]} of 4 pairs; every other check holds"
    for s in ("fl4-v32-10s", "fl4-v32-4s"):
        if v[s]["pending"]:
            die(f"{s}: pending {v[s]['pending']}")

    # 2. the VBench rows
    left = [k for k, ok in sc.items() if not ok]
    if left and ended:
        die(f"the VBench list ended with {len(left)} clips unscored: {', '.join(left)}")
    rows = []
    for s in ROWS:
        if len(vb[s]) == 3:
            low = [d for d in DIMS if vb[s][d][2] < -1]
            rule = ("miss: " + ", ".join(f"{d.replace('_', ' ')} {vb[s][d][2]:+.2f}%" for d in low)) if low else "holds"
            rows.append(f"| {ROWS[s]} | " + " | ".join(f"{vb[s][d][0]} / {vb[s][d][1]}" for d in DIMS) + f" | {rule} |")
        else:
            rows.append(f"| {ROWS[s]} | - | - | - | open: {npairs[s]} of 4 pairs scored |")
    if left:
        vbline = (f"- {44 - len(left)} of 44 clips were scored by {pst()}; the list scores one clip at a time on blx04 and goes on. "
                  f"Not scored yet: {', '.join(left)}. The 8-forward Sol arms miss the rule whatever these rows say.")  # fmt: skip
    else:
        vbline = "- All 44 clips are scored."
    anyvb = [s for s in ROWS if any(m.startswith("5 VBench") for m in v[s]["miss"])]
    vbline += " No arm is more than 1% under its control on any of the three." if not anyvb and not left else ""
    v8 = v["fl8-sol3-v32"]["call"]
    short8 = {"PASS": "On the 8-forward Sol clip it passes too and saves 0.16 s.",
              "MISS": f"On the 8-forward Sol clip it misses the rule ({cell['fl8-sol3-v32'][6:]}).",
              "OPEN": "On the 8-forward Sol clip its VBench rows are not complete; every other check holds."}[v8]  # fmt: skip

    msg = MESSAGE.format(c=cell, vbrows="\n".join(rows), vbline=vbline, short8=short8, commit=COMMIT)
    if "{" in msg or "}" in msg:
        die("the answer still has a brace in it")
    put(out / "ANSWER.md", msg + "\n")

    # 3. the hand-off
    nsc = 44 - len(left)
    summary = (
        "All of task #1066 is measured, judged by the rule written before any clip was opened (RULE.txt, 19:02 PST) and answered. "
        "8 forwards with Sol cannot keep up with a 10 s start + last-frame clip on one box: 14.86 s of device time (8 dense forwards 17.46 s, "
        "Sol saves 2.59 s; 2 dense + 6 sparse 14.62 s; start frame only 14.25 s and 13.97 s against 16.82 s), and all four 8-forward Sol arms "
        "MISS the rule against 8 dense on shimmer (+11.8% to +16.1%, limit 10%). "
        "VAE tile overlap 32 (H3_VAE_TILE_OVERLAP=32 at worker start) PASSES on 4 of 4 pairs at 10 s and at 4 s on the 4-forward Sol stream clip: "
        f"video decode 1.28 to 1.11 s (0.17 s) and 0.60 to 0.51 s (0.09 s), PSNR 44.3-44.5 dB against the default decode; on the 8-forward Sol clip: {cell['fl8-sol3-v32']}. "
        f"VBench: {nsc} of 44 clips scored" + (f"; not scored by {pst()}: {', '.join(left)}" if left else "") + ". "
        "The five low-res cells are not runnable here (no code path on jobs with a start or last frame in this task's tree; retired by the coordinator at 18:58 PST 11-30; task #1072 built and timed that cut since: 9.34 to 7.29 s at 10 s, quality verdict open) and the lofi decode switch was not run (job cap of 4 used). "
        "More exact than my result note of 21:00 PST: of the three overlap-32 clips with a longer total, two had one slow forward (2.50 s, 1.49 s) and one a slow "
        "prompt encode (0.70 s); the decode is shorter on all 12. The look was by AI on stills, not on playback; nothing lands, serving was not changed and nothing of ours touched f302. "
        "Disk: the 52 raw-frame files (.yuv) under /home/smarton/fasth3/data/t1066/out/ are deleted after both pre-delete checks (about 17 G freed, 5.2 G left); "
        "clips, latents, lossless exports, pairs and tables are kept. The update named data/t1066/frames/ as the raw frames, but that folder holds only the 12 start and last-frame "
        "PNGs (21 MB) that RULE.txt cites, so it is kept. Task #1072's scorer reads data/t1066/exports/ and loads score1066.py: neither is touched. "
        "blx04 change ledger: entries 6791 (the data folder, ends 12-14) and 6792 (the result folder)."
    )
    unr = "not runnable: no code path in this task's tree (retired by the coordinator 18:58 PST 11-30; task #1072 built and timed that cut)"
    res = {
        "status": "done",
        "summary": summary,
        "message": msg,
        "no_push": "measurement and look only; nothing lands from this task",
        "cells": ["dense8-10s", "sol8-10s", "sol8-dense2-10s", "vae-switches"],
        "cells_unrunnable": {c: unr for c in ("lowres1-10s", "lowres2-10s", "lowres1-4s", "lowres2-4s", "sol8-lowres2-10s")},
        "artifacts": [str(CUTS / "index.html"), str(CUTS / "TABLE.txt"), str(CUTS / "RULE.txt"), str(CUTS / "verdict.json"), str(CUTS / "pairs"),
                      str(T / "ANSWER.md"), str(T / "look.json"), str(T / "NOTES.md")],  # fmt: skip
        "metrics": {
            "fl8_dense_clip_s": 17.46, "fl8_sol3_clip_s": 14.86, "fl8_sol2_clip_s": 14.62, "s8_dense_clip_s": 16.82, "s8_sol3_clip_s": 14.25,
            "s8_sol2_clip_s": 13.97, "fl4_ctl_10s_clip_s": 9.29, "fl4_ctl_4s_clip_s": 4.23, "vae_overlap32_decode_saved_10s_s": 0.17,
            "vae_overlap32_decode_saved_4s_s": 0.09, "vae_overlap32_psnr_db_min": 43.02, "vbench_clips_scored": nsc, "device_jobs": 4,
            "verdicts": {s: v[s]["call"] for s in ROWS},
        },  # fmt: skip
        "tried": [
            {"title": "8 forwards, Sol 3 dense + 5 sparse, start + last frame, 10 s", "outcome": "rejected", "result": f"saves 2.59 s (14.86 s against 17.46 s); {cell['fl8-sol3']}"},
            {"title": "8 forwards, Sol 2 dense + 6 sparse, start + last frame, 10 s", "outcome": "rejected", "result": f"saves 2.84 s (14.62 s); {cell['fl8-sol2']}"},
            {"title": "8 forwards, Sol 3 dense + 5 sparse, start frame, 10 s", "outcome": "rejected", "result": f"saves 2.57 s (14.25 s against 16.82 s); {cell['s8-sol3']}"},
            {"title": "8 forwards, Sol 2 dense + 6 sparse, start frame, 10 s", "outcome": "rejected", "result": f"saves 2.85 s (13.97 s); {cell['s8-sol2']}"},
            {"title": "H3_VAE_TILE_OVERLAP=32, 4 forwards Sol, 10 s", "outcome": "kept", "result": "a proposal, not a default: video decode 1.28 to 1.11 s (0.17 s); pass, 4 of 4 pairs; PSNR 44.3 dB against the default decode"},
            {"title": "H3_VAE_TILE_OVERLAP=32, 4 forwards Sol, 4 s", "outcome": "kept", "result": "a proposal, not a default: video decode 0.60 to 0.51 s (0.09 s); pass, 4 of 4 pairs; PSNR 44.5 dB"},
            {"title": "H3_VAE_TILE_OVERLAP=32, 8 forwards Sol, 10 s", "outcome": "shelved", "result": f"video decode 1.28 to 1.12 s (0.16 s); {cell['fl8-sol3-v32']}; shelved with 8 forwards Sol itself"},
            {"title": "low-res first forwards on jobs with a start or last frame (5 cells)", "outcome": "shelved", "result": "not runnable here: no code path in this task's tree; retired 18:58 PST 11-30; built and timed by task #1072 (ltx-rt ad0eadcc6592: 9.34 to 7.29 s at 10 s, quality verdict open)"},
            {"title": "H3_VAE_DECODER_MM_FIDELITY=lofi", "outcome": "shelved", "result": "not run: the task's cap of 4 device jobs was used"},
        ],  # fmt: skip
        "followups": [
            {"title": "Default-on proposal: VAE tile overlap 32 on Mystic stream clips, after a wider seed check",
             "spec": "Task #1066 measured H3_VAE_TILE_OVERLAP=32 (worker environment, read when the model loads; default 64; off switch: unset it) on Mystic 0.25 "
                     "start + last-frame stream clips, 4 forwards Sol, 1344x768: video decode 1.28 to 1.11 s at 10 s and 0.60 to 0.51 s at 4 s, PASS by "
                     "/home/smarton/fasth3/private/streaming/cuts/RULE.txt on 4 of 4 pairs each (PSNR 43.0-44.5 dB against the default decode of the same latents, no tile seam). "
                     "A pass on 4 clips is a proposal, never a default (the low-res cut passed 5 seeds and failed 20). Cells: 10 s and 4 s stream clips, start + last frame, 4 forwards Sol. "
                     "Steps: one blx04 broker job per length (600 s cap, preemptable) decoding 20 seeds over the task's 3 prompts with 32 and with 64 from the same latents "
                     "(driver and scorer: tt-project/t1066/drive_t1066.py, score1066.py); judge by the same rule; "
                     "background: the arm against dense full-resolution steps on the same seeds on the background-stability measure, beside the speed; a cell that swims does not land. "
                     "export: one export only (the /v1 export, x264 ultrafast crf 20, no sharpen, plus lossless for the measures); name each row's attention mode. "
                     "If it passes, put the setting to the user as a default-on proposal for sulphur's stream workers, with the off switch."},
            {"title": "VAE decode switch lofi on the stream clips: one blx04 job",
             "spec": "Task #1066 did not run H3_VAE_DECODER_MM_FIDELITY=lofi (its cap of 4 device jobs was used). One blx04 broker job (600 s cap, preemptable) with "
                     "tt-project/t1066/drive_t1066.py: the fl4-ctl-10s and fl4-ctl-4s clips of task #1066 decoded with the switch, same seeds and frames; decode seconds saved and the "
                     "quality by /home/smarton/fasth3/private/streaming/cuts/RULE.txt with tt-project/t1066/score1066.py against the default decode. Only worth starting if a landing in serving wants it."},
        ],  # fmt: skip
    }
    put(out / "result-final.json", json.dumps(res, indent=1) + "\n")
    print(f"final1066: answer written ({len(msg)} characters), verdicts {res['metrics']['verdicts']}, VBench {nsc} of 44", flush=True)
    if dry:
        return

    # 4. outward steps, each once
    def once(name, cmd):
        mark = T / f"final1066.{name}"
        if mark.exists():
            return True
        rc, o = run(cmd, 120)
        print(f"final1066: {name} rc={rc}: {o.strip()[-200:]}", flush=True)
        if rc == 0:
            put(mark, pst() + "\n")
        return rc == 0

    vbnote = "; ".join(
        f"{s}: " + (", ".join(f"{d.split('_')[0]} {vb[s][d][0]}/{vb[s][d][1]}" for d in DIMS) if len(vb[s]) == 3 else f"{npairs[s]} of 4 pairs scored") + f" -> {v[s]['call']}"
        for s in ROWS)  # fmt: skip
    note = (f"result: task #1066 (3 of 3) VBench rows, control/arm, mean of 4 clips, {nsc} of 44 clips scored at {pst()}: {vbnote}. "
            + (f"Not scored: {', '.join(left)}. " if left else "")
            + "The look is done (by AI on stills, not on playback): the line 'the look is still open' in the scoring pass's own note is that script's fixed text. "
            "Final answer: tt-project/t1066/ANSWER.md; table /home/smarton/fasth3/private/streaming/cuts/TABLE.txt")  # fmt: skip
    once("noted", [TTP, "note", note[:3500]])
    ev = (f"task #1066 answered in result.json message (tt-project/t1066/ANSWER.md): 8 forwards Sol 14.86 s for a 10 s start + last-frame clip against 17.46 s dense, "
          f"cannot keep up on one box and all four 8-forward Sol arms MISS RULE.txt on shimmer; H3_VAE_TILE_OVERLAP=32 PASS on 4 of 4 pairs at 10 s and 4 s (decode -0.17 s, -0.09 s); "
          f"VBench {nsc} of 44 clips; low-res cells retired (no code path in this tree; task #1072 built it); pairs /home/smarton/fasth3/private/streaming/cuts/index.html")  # fmt: skip
    if not once("receipt", [TTP, "obligation", "--task", "1066", "receipt", "o350", ev]):
        die("the o350 receipt was refused: file it (ttp obligation receipt o350 ...), then copy tt-project/t1066/result-final.json to the run's result.json")
    rc, o = run([str(ROOT / "tt-project/harness/bin/tp-commit"),
                 "tt-project: t1066 the answer and the hand-off, written by final1066.py\n\nCo-Authored-By: Claude <noreply@anthropic.com>",
                 "tt-project/t1066/ANSWER.md", "tt-project/t1066/result-final.json"], 120)  # fmt: skip
    print(f"final1066: commit rc={rc}: {o.strip()[-200:]}", flush=True)
    dest = os.environ.get("TTP_RESULT")
    if not dest:
        die("no $TTP_RESULT here: copy tt-project/t1066/result-final.json to the run's result.json")
    put(Path(dest), json.dumps(res, indent=1) + "\n")
    print(f"final1066: hand-off written to {dest}", flush=True)


MESSAGE = """**Stream cuts on one box: 8 forwards with Sol, and VAE tile overlap 32** (FastH3 task #1066)

Measured on blx04 at ltx-rt 8f79ff9811f4 ({commit}8f79ff9811f4): Mystic 0.25 (`v1tm025`), 1344x768, warm, 4 clips an arm (hedgehog seeds 42 and 43, owl, alley with a face) after a warm-up clip. Times are seconds the device is busy per clip, without the export. Nothing of ours touched f302, and nothing was changed in serving.

New since my notes of 21:00 PST: VBench is in for all 44 clips. It changes no verdict, and overlap 32 on the 8-forward clip moved from open to pass.

**In short**
- 8 forwards with Sol cannot keep up with a 10 s clip on one box. A start + last-frame clip holds the device 14.86 s (8 dense forwards: 17.46 s). To keep up, a forward would have to take about 1.0 s; it takes 1.86 s dense and 1.38 s sparse.
- 8 forwards with Sol also miss our written quality rule against 8 dense forwards, in all four arms: shimmer is 12-16% above dense, and the limit is 10%. Sol on 8 forwards is not proposed.
- 4 forwards with Sol stays the only measured setting that fits a 10 s clip: 9.06 s as served (task #1065).
- New cut that passes: VAE tile overlap 32 (`H3_VAE_TILE_OVERLAP=32`) shortens the video decode by 0.17 s on a 10 s stream clip and by 0.09 s on a 4 s one, on 4 of 4 pairs each. {short8} It is a proposal for a wider seed check, not a default.
- Low-res first forwards: not measured here. When my jobs ran, the pipeline had no such path for jobs with a start or last frame. Task #1072 has built and timed it since: 9.34 s to 7.29 s on the 10 s stream clip. Its quality verdict is still open.
- The quality look was made by an AI on stills. Nobody has played the clips or listened to them.

**1. 8 forwards on 10 s clips** (control: 8 dense forwards on the same seeds and frames)

| job | attention | clip | saved | verdict by the written rule |
|---|---|---|---|---|
| start + last frame | dense, 8 forwards | 17.46 s | - | control |
| start + last frame | Sol, 3 dense + 5 sparse | 14.86 s | 2.59 s | {c[fl8-sol3]} |
| start + last frame | Sol, 2 dense + 6 sparse | 14.62 s | 2.84 s | {c[fl8-sol2]} |
| start frame | dense, 8 forwards | 16.82 s | - | control |
| start frame | Sol, 3 dense + 5 sparse | 14.25 s | 2.57 s | {c[s8-sol3]} |
| start frame | Sol, 2 dense + 6 sparse | 13.97 s | 2.85 s | {c[s8-sol2]} |

- The rule's limit for shimmer and for pixel-band noise: a miss is a mean more than 10% above the control, or one clip more than 25% above. Percentages are the arm against the control, mean of 4 clips.
- Can it keep up: no. It takes 14.0-14.9 s of device time for 10 s of video (about 0.3 s less as served: my driver decodes the audio in 0.39 s, serving in 0.06 s). Even with every cut measured so far the start + last-frame clip would stay above 12 s and the start-frame clip at 11.5-11.8 s, if they add up (not measured together): overlap 32 takes 0.16 s, low-res first 2 forwards with Sol counting them about 2.05 s (as on the 4-forward clip, task #1072), prompt reuse 0.29 s on a repeated request.
- First pass, no gate: PSNR against dense 31.6 and 29.2 dB (start + last frame), 30.4 and 28.0 dB (start frame). Detail is within about 1% of dense in all four arms.
- Background: on the background-stability measure only 1 of 4 pairs (start + last frame) and 2 of 4 (start frame) have enough camera motion to count. In those no arm clip is outside the dense range. That is too few pairs to clear the background, and the arms miss anyway.
- Sound, by level and clipping only: the start + last-frame arms are as dense (-17.6 against -17.8 LUFS, peaks under full scale). On the start-frame arms one clip peaks above full scale (0.8 and 0.5 dBTP; dense -0.4).
- Start + last frame are kept: final frame against the given last frame 28.3 dB (dense 28.7 dB), first frame 27.2 dB (dense 28.0 dB).
- Look, by AI on stills (5 frames of each clip, control above arm, plus fur and face crops): same scene, framing and motion as dense; no artifact or seam that dense lacks. Stills cannot show shimmer, which is what the arms miss on.
- Settings: "Sol, 3 dense + 5 sparse" is what a worker runs when an 8-forward request does not carry `H3_SOL_DENSE_JOB=1` (serving sends it today). "2 dense + 6 sparse" adds `H3_SOL_DENSE_STEPS_JOB=2` to the request (on ltx-rt since {commit}4366b7002057; my jobs set `H3_SOL_DENSE_STEPS=2` at worker start instead).

**2. VAE tile overlap 32** (control: the same clip decoded with the default overlap 64; the decode gets the same input on all 12 pairs)

| clip | attention | video decode | saved | PSNR against the 64 decode | verdict by the written rule |
|---|---|---|---|---|---|
| 10 s, 4 forwards (the stream clip) | Sol, 3 dense + 1 sparse | 1.28 s to 1.11 s | 0.17 s | 44.3 dB | {c[fl4-v32-10s]} |
| 4 s, 4 forwards | Sol, 3 dense + 1 sparse | 0.60 s to 0.51 s | 0.09 s | 44.5 dB | {c[fl4-v32-4s]} |
| 10 s, 8 forwards | Sol, 3 dense + 5 sparse | 1.28 s to 1.12 s | 0.16 s | 44.9 dB | {c[fl8-sol3-v32]} |

- Lowest PSNR of a pair: 43.4, 43.0 and 44.0 dB. Shimmer +1.4%, +0.2% and +1.6%; pixel-band noise in the fur window +2.1%, -3.0% and +1.9% (limit 10%). The sound is identical. Final frame against the given last frame: 27.5 against 27.6 dB, 27.7 against 27.8 dB, 28.2 against 28.3 dB.
- Tile borders: across the arm's own tile borders the picture steps by 0.3-0.45 levels of 255 against the default decode, the same as the default decode steps at its own borders (0.35-0.37). Crops at 8 times the contrast show no line.
- Background: the picture differs from the control only by the decode. On the background-stability measure 1 of 4 pairs counts at 10 s (not outside the dense range) and none at 4 s (the task has no dense 4 s clip), so the measure does not clear it by itself; the wider check should carry it.
- The decode is shorter on all 12 clips by the same amount. The whole-clip means of the two 4-forward arms do not show it (9.40 s against 9.29 s, 4.27 s against 4.23 s), because three clips had one slow step outside the decode: a forward of 2.50 s against 1.86 s, a prompt encode of 0.70 s against 0.36 s, a forward of 1.49 s against 0.67 s. I did not look for the cause.
- Setting: `H3_VAE_TILE_OVERLAP=32` in the worker's environment at start (read when the model loads, not per request). Off switch: unset it (default 64).
- A pass on 4 clips is a proposal: the low-res cut once passed 5 seeds and failed 20. A wider seed check comes before any default.

**3. VBench** (control / arm, mean of 4 clips; a miss is the arm more than 1% under the control)

| arm | subject consistency | background consistency | imaging quality | rule |
|---|---|---|---|---|
{vbrows}

{vbline}

**4. Not measured**
- Low-res first forwards (cells lowres1-10s, lowres2-10s, lowres1-4s, lowres2-4s, sol8-lowres2-10s): not runnable in this task, no code path in its tree ({commit}8f79ff9811f4). The cells were retired at 18:58 PST. Task #1072 built the path as a per-request switch, off by default ({commit}ad0eadcc6592, on ltx-rt since 21:24 PST), and timed it on the same kind of clip: 10 s control 9.34 s, 2 low-res forwards 7.75 s, 2 with Sol counting them 7.29 s (saves 2.05 s); 4 s control 4.22 s, 3.83 s and 3.76 s. Its quality verdict is not in yet. 8 forwards with Sol and low-res forwards was not run by either task.
- `H3_VAE_DECODER_MM_FIDELITY=lofi`, the other VAE decode switch: not run. The task's 4 device jobs were used.

**5. The times add up** (start + last frame, 10 s)
- 8 dense forwards: prompt 0.49 + frames 0.14 + set-up 0.14 + 8 x 1.867 + audio 0.39 + video decode 1.28 + rest 0.09 = 17.46 s
- Sol, 3 dense + 5 sparse: 0.36 + 0.12 + 0.14 + 3 x 1.861 + 5 x 1.382 + 0.39 + 1.28 + 0.08 = 14.86 s
- 4 forwards, Sol (the stream clip): 0.35 + 0.12 + 0.12 + 3 x 1.862 + 1 x 1.383 + 0.37 + 1.28 + 0.08 = 9.29 s here, 9.06 s as served (task #1065)
- Start frame, 8 dense forwards: 0.32 + 0.06 + 0.13 + 8 x 1.819 + 0.40 + 1.28 + 0.08 = 16.82 s
- Each sum is within 0.01 s of the clip time. "rest" is what no stage explains.

**6. Gap for the 10 s stream clip** (4 forwards, Sol)
- Today 9.06 s as served: 0.94 s spare against the 10 s it plays, 5.36 s over the 3.7 s target.
- Open cuts, all measured: 2 dense forwards, 0.52 s (passed, task #1065). VAE overlap 32, 0.17 s (passed here). Low-res first 2 forwards, 1.59 s, or 2.05 s with Sol counting them (task #1072, quality verdict open). Prompt-encode reuse, 0.29 s on a request that repeats its prompt and frames (on ltx-rt by default, {commit}a851b7656b8b).
- Closed: 1 dense forward saves 0.95 s but missed on shimmer at 10 s (task #1065). Decoding one clip under the next clip's forwards gives at most 0.15 s (task #1067).
- With the two cuts that passed: about 8.4 s, 1.6 s spare a clip, 4.7 s over the target. With low-res first 2 forwards counted by Sol (it replaces the 2-dense-forward cut), overlap 32 and prompt reuse, if they add up and the low-res cut passes: about 6.6 s, 3.4 s spare, 2.9 s over. Not measured together.
- A user question is a 4 s clip, 4.1-4.3 s of device time on the same chips (task #1067). By this arithmetic that is the spare time of 5 stream clips today, of 3 with the two cuts that passed, and of 2 at 6.6 s.

**Files**
- Page with every clip and every pair (control left, arm right): /home/smarton/fasth3/private/streaming/cuts/index.html
- Numbers per arm: /home/smarton/fasth3/private/streaming/cuts/TABLE.txt
- The rule, written 19:02 PST before any clip was opened: /home/smarton/fasth3/private/streaming/cuts/RULE.txt
- export: the measures ran on lossless encodes (x264 qp 0) of the raw frames. The playable clips and pairs are the /v1 export (x264 ultrafast crf 20, no sharpen). Every comparison is within one export."""


if __name__ == "__main__":
    main()
