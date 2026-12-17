#!/usr/bin/env python3
"""Task 1998: the hand-off (result.json) of the beyond-list arms, with the CPU rescore lines read from the logs.

  handoff1998.py --out RESULT_JSON [--data DIR]

Status done when the 15 CPU rows are in (DIR/score/cpu-<side>-s<seed>.log), else waiting on the detached rescore
of run 8207. The device rows in the text are those of DIR/read/ROWS-beyond-list.md (rows1998.py).
"""
import argparse
import datetime
import json
import statistics as st
import zoneinfo
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--data", default="/home/smarton/fasth3/data/t1998")
a = ap.parse_args()
D = Path(a.data)
SEEDS = ("42", "43", "44")
ROOT = "/home/smarton/fasth3/tt-metal"
PAIRS = "/home/smarton/fasth3/private/web-default-beyond-list"
RC = ROOT + "/tt-project/state/runs/8207/t1998-cpu2.rc"
NOW = datetime.datetime.now(zoneinfo.ZoneInfo("America/Los_Angeles")).strftime("%H:%M PST %m-%d")
TIP = "[4f60c90b109a](https://github.com/tenstorrent/tt-metal/commit/4f60c90b109a0825bbdf2ab5224979ab7bc3fd1d)"


def task(n):
    return "[task #%d](http://127.0.0.1:18701/#task=%d)" % (n, n)


def f(path, label=None):
    return "[%s](file://%s)" % (label or path, path)


def cpu(side):
    out = {}
    for s in SEEDS:
        p = D / "score" / ("cpu-%s-s%s.log" % (side, s))
        if p.exists():
            for l in open(p, errors="replace"):
                if "VB {" in l:
                    out[s] = json.loads(l[l.index("VB {") + 3:])
    return out


SRV = cpu("srv")
CPU = {arm: cpu(arm) for arm in ("sol3", "qkv", "sol3qkv", "small05")}
HAVE = len(SRV) + sum(len(v) for v in CPU.values())
ALL = HAVE == 15


def cv(arm):
    """dim -> (arm mean, bar, verdict), the rule's VBench line on the CPU rows."""
    out = {}
    for dim in ("background_consistency", "motion_smoothness"):
        x, y = [SRV[s][dim] for s in SEEDS], [CPU[arm][s][dim] for s in SEEDS]
        bar = st.mean(x) - st.stdev(x)
        out[dim] = (st.mean(y), bar, "pass" if st.mean(y) >= bar - 1e-12 else "MISS")
    return out


def cpus(arm):
    if not ALL:
        return "CPU rescore of the two VBench lines near their bars: still running (%d of 15 rows in)" % HAVE
    v = cv(arm)
    return "CPU rescore: motion_smoothness %.4f against its bar %.4f (%s), background_consistency %.4f against %.4f (%s)" % (
        v["motion_smoothness"] + v["background_consistency"])


def nmiss(arm, other, devmotion):
    """lines missed: the other lines + the two VBench lines by their CPU rows (device rows while CPU is not in)."""
    if not ALL:
        return other + (1 if devmotion else 0)
    return other + sum(1 for d in cv(arm).values() if d[2] == "MISS")


N = {"sol3": nmiss("sol3", 2, True), "qkv": nmiss("qkv", 8, False), "sol3qkv": nmiss("sol3qkv", 5, True),
     "small05": nmiss("small05", 12, False)}

msg = """Beyond-list switches on the ErosMax web default (first + last pictures, 10 s 1344x768, 8 small + 3 full LCM, device LCM step on): four arms measured, none holds its lines. Nothing lands and nothing is set on serving; the pairs wait for the owner's agent's look. State at %(now)s.

Brightness rows: luma lines are read on raw clips; the serving host corrects them for users.

How: same start noise as the clip as served, seeds 42-44, both sides in one job on the ErosMax lane yyz2-c21u08 (through its broker), tree %(tip)s. The seconds are that lane's (chip clock 1350 MHz, 1-minute load 4-9): not to be set beside a blx04 row. As served there: 13.46 s a clip. The pass and miss rule was written at 11:52 PST 12-16, before any clip was opened.

- **sol3**, Sol on the 3 full forwards (small 1-8 dense, full 1-3 sparse, no dense end): 13.456 -> 12.162 s, **saves 1.29 s** | still background, grey levels a frame, seeds 42 / 43 / 44: as served 0.159 0.121 0.111, arm 0.167 0.139 0.121, ratio 1.05 1.15 1.09 (under 1.25: no swim by the line) | **lines missed (%(n_sol3)d)**: still-quarter flicker +0.099 +0.100 +0.114 against a bar of 0.009 (11-13x, every seed) and first-frame brightness against the picture +0.29 +0.22 +0.24 against 0.04 (every seed); device VBench motion_smoothness 0.9932 against 0.9933; %(c_sol3)s. Holds: detail, brightness at frames 8 / 24 / 120, last frame, head shift, sound.
- **qkv**, to_qkv at lofi (all forwards dense): 13.438 -> 13.258 s, **saves 0.18 s** | background ratio 1.07 1.15 1.09 | **lines missed (%(n_qkv)d)**: first-frame brightness +0.27 +0.25 +0.15 against 0.04 (every seed), frame-8 brightness on seed 42 (1.7x), detail at frames 0 and 8 on seed 44 (1.1-2.8x), detail at frame 120 on seed 43, last-frame PSNR -0.51 dB on seed 42; %(c_qkv)s.
- **sol3qkv**, both: 13.438 -> 12.012 s, **saves 1.43 s** | still background 0.159 0.121 0.111 -> 0.184 0.157 0.130, ratio 1.16 **1.30** 1.17: over 1.25 on seed 43, so the background swims and this arm is not a candidate | **lines missed (%(n_sol3qkv)d, the background line among them)**: still-quarter flicker +0.103 +0.106 +0.107 (11-12x, every seed), first-frame brightness +0.56 +0.41 +0.49 (10-14x), brightness at frames 8 and 120 on seed 42 (1.5x, 1.1x); device VBench motion_smoothness 0.9932 against 0.9933; %(c_sol3qkv)s.
- **small05**, half-size first pass 672x384 (the stand-in for the card's 0.3 MP first pass): 13.461 -> 11.095 s, **saves 2.37 s** | background ratio 0.96 0.87 0.91 | **lines missed (%(n_small05)d)**: detail down at frames 0 and 8 on every seed and at 24 and 120 on two (1.7-8x), less motion (dynamic degree 0.67 against 1.0), loudness +1.85 LU on seed 44; the knit texture is visibly softer in the crops; %(c_small05)s.

Could not run:
- **bf8 linears**: the tree has no switch (only the constructor argument ff1_output_dtype). It needs an env switch, a dtype per Linear with its fidelity entry and a bf8 weight cache of the served file, then a same-noise job.
- **small03**, the card's first pass (0.3 MP, 736x416 at 1.83x): MINIMAX_H3_LOWRES_SCALE is one fraction for both axes (46/84 is not 26/48). It needs a low-res size per axis with the pictures' low-res rows and a denoise shape of its own; the learned upscaler takes any low size.

Sol at the tip: the second pass runs as a first stage, which is always dense, so no switch puts Sol on the full forwards today. These rows come from a patch of the driver's own process; a landing would need a tree change with its own switch.

Look pairs: %(pairs)s, one folder per arm (sol3, qkv, sol3qkv, small05): colour video with the difference video directly below, stills, 2x crops, the still-background mask, the per-seed table. Start at %(index)s; all rows are in %(rows)s. In stills the three attention arms look like the clip as served; their misses are flicker over time and a first-frame brightness offset of 0.2-0.6 grey levels, so the difference videos are the thing to look at.

verdict: first pass against as served (PSNR / audio cosine, a first pass and not a drop): sol3 36.6-37.1 dB / 0.93-0.97, qkv 31.6-33.4 dB / 0.45-0.53, sol3qkv 31.1-32.6 dB, small05 21.9-23.0 dB. VBench and the look: no arm holds its lines (above). Sound of its own: loudness inside its bar and no clipped sample on sol3, qkv and sol3qkv; small05 is 1.85 LU louder on seed 44.
background: ratio of still-background flicker, arm over as served, seeds 42 / 43 / 44, limit 1.25: sol3 1.05 1.15 1.09, qkv 1.07 1.15 1.09, sol3qkv 1.16 1.30 1.17 (swims), small05 0.96 0.87 0.91.
reconcile: as served 13.456 s = encoder 0.341 + picture encode 0.295 + denoising 11.546 + audio 0.057 + decode 1.196 + residue 0.022; denoising = 8 small 5.350 (steady 0.657) + 3 full 6.180 (2.355 with the upscale 0.301, then 1.921 and 1.904) + residue 0.016. sol3 12.162 s = 0.339 + 0.295 + 10.250 + 0.062 + 1.196 + residue 0.021; its 1.29 s = full forwards 1.277 + small forwards 0.017 + other 0.000. qkv 0.18 s = small 0.114 + full 0.088 - other 0.022. sol3qkv 1.43 s = small 0.121 + full 1.301 + other 0.004. small05 2.37 s = small 2.370 + full 0.003 - other 0.007.
gap: on the lane the clip as served takes 13.46 s against the target of 8.0 s: 5.46 s over. On blx04 it is 13.63 s, and the listed cuts of %(t1997)s bring it to about 10.1 s, which leaves about 2.1 s. Open cuts measured here: Sol on the full forwards 1.29 s (misses flicker), to_qkv lofi 0.18 s (misses), both 1.43 s (swims), smaller first pass 2.37 s at half size (softer, less motion); bf8 linears 0.4-0.7 s, estimated and unmeasured. None holds its lines, so none closes the gap today: about 2.1 s stays open.
ab-check: no profiler ran. Against the estimates of %(t1997)s: Sol 0.9-1.4 s -> 1.29 s measured; to_qkv lofi about 0.2 s -> 0.18 s; smaller first pass 1.7-2.1 s for the card's shape -> 2.37 s for the half-size stand-in (0.258 MP against the card's 0.306 MP). Against %(t1006)s (blx04, text clip at 4 steps): Sol took 0.54 s off a full forward there, 0.43 s here (1.913 -> 1.482 s), 20%% apart with another tau, weights, pictures and box. %(t1180)s saw Sol on the last forward add still-background flicker (ratio 1.216 on seed 42): the same direction as the still-quarter miss here.
model card: the card says LCM/simple, 8-12 steps, 10%% VSA or 13%% SLA sparsity on all blocks from 0.2, two passes with a 0.3 MP first pass at 1.83x. We run LCM, 8 + 3 = 11 forwards, all dense, first pass 896x512 (0.46 MP) at 1.5x with the learned upscaler. Sparsity: arm sol3 (13%% SLA, full forwards only: the spec keeps the small pass dense). First pass size: small05 as stand-in, small03 cannot run yet.

Order 6938 (the background ratio is the swim line, limit 1.25): it changed nothing here; this task already judged by that line.""" % {
    "now": NOW, "tip": TIP, "pairs": f(PAIRS), "index": f(PAIRS + "/INDEX.txt", "INDEX.txt"),
    "rows": f(PAIRS + "/ROWS.txt", "ROWS.txt"), "t1997": task(1997), "t1006": task(1006), "t1180": task(1180),
    "n_sol3": N["sol3"], "n_qkv": N["qkv"], "n_sol3qkv": N["sol3qkv"], "n_small05": N["small05"],
    "c_sol3": cpus("sol3"), "c_qkv": cpus("qkv"), "c_sol3qkv": cpus("sol3qkv"), "c_small05": cpus("small05")}

# the chat answer keeps the arms; the hand-off lines (verdict, background, reconcile, gap, ab-check, model card) go to the summary
head, rest = msg.split("\n\nverdict:", 1)
LINES, tail = rest.split("\n\nOrder 6938", 1)
LINES = "verdict:" + LINES
msg = (head + "\n\nGap: on the lane the clip takes 13.46 s against the target of 8.0 s. No arm here is a candidate, so the "
       "about 2.1 s that the listed cuts of %s leave open (blx04 figures) stays open." % task(1997) + "\n\nOrder 6938" + tail)
ENDED = Path(RC).exists()   # ttp detach writes the .rc file when the job has ended
cpu_sum = ("CPU rescore (yyz2-c31u02) of the two VBench lines near their bars: " + "; ".join(
    "%s motion %.4f against %.4f %s, background %.4f against %.4f %s" % ((arm,) + cv(arm)["motion_smoothness"] + cv(arm)["background_consistency"])
    for arm in CPU) + ".") if ALL else "The CPU rescore of the two VBench lines near their bars is still running (%d of 15 rows)." % HAVE
res = {
    "status": "done" if ALL else "waiting",
    "summary": "All four runnable beyond-list arms of the ErosMax web default first + last 10 s clip are measured on the lane "
               "yyz2-c21u08 (broker jobs 336, 338, 342, tree ltx-rt 4f60c90b109a, same noise, seeds 42-44) and none holds its "
               "lines: sol3 saves 1.29 s (13.456 -> 12.162) with background ratio 1.05 1.15 1.09 but misses still-quarter "
               "flicker at 11-13x its bar on every seed; qkv saves 0.18 s and misses 8 lines; sol3qkv saves 1.43 s and swims "
               "(ratio 1.30 on seed 43); small05 saves 2.37 s and loses detail and motion. bf8 and the card's 0.3 MP first "
               "pass cannot run without tree changes. " + cpu_sum + " Look pairs with difference videos are in " + PAIRS +
               "; the ROWS note was sent at 17:40 PST 12-16. Nothing landed or was set on serving; for order 6938 nothing "
               "changed (this task already judged by the background ratio with limit 1.25).\n" + LINES,
    "message": msg,
    "no_push": "measurement and pairs only",
    "cells": {
        "sol3": "saves 1.29 s (13.456 -> 12.162 s, lane); background ratio 1.05 1.15 1.09 (in); lines MISSED (%d): still-quarter flicker 11-13x bar on every seed, first-frame brightness; %s" % (N["sol3"], cpus("sol3")),
        "qkv": "saves 0.18 s (13.438 -> 13.258 s, lane); background ratio 1.07 1.15 1.09 (in); lines MISSED (%d): first-frame and frame-8 brightness, detail on seed 44, last-frame PSNR on seed 42; %s" % (N["qkv"], cpus("qkv")),
        "sol3qkv": "saves 1.43 s (13.438 -> 12.012 s, lane); background ratio 1.16 1.30 1.17: swims on seed 43, not a candidate; lines MISSED (%d); %s" % (N["sol3qkv"], cpus("sol3qkv")),
    },
    "cells_unrunnable": {
        "bf8": "no switch in the tree (only the constructor argument ff1_output_dtype): needs an env switch, a dtype per Linear with its fidelity entry and a bf8 weight cache of the served file, then a same-noise job",
        "small03": "the card's 0.3 MP first pass at 1.83x (736x416) needs a low-res size per axis: MINIMAX_H3_LOWRES_SCALE is one fraction for both axes (46/84 is not 26/48); its stand-in small05 (672x384) ran: saves 2.37 s, misses %d lines (detail, motion)" % N["small05"],
    },
    "metrics": {
        "lane": "yyz2-c21u08, broker jobs 336 338 342, chip clock 1350 MHz, 1-minute load 4.3-9.4, 0 trace misses",
        "as_served_s": 13.456, "sol3_s": 12.162, "sol3_saved_s": 1.29, "qkv_s": 13.258, "qkv_saved_s": 0.18,
        "sol3qkv_s": 12.012, "sol3qkv_saved_s": 1.43, "small05_s": 11.095, "small05_saved_s": 2.37,
        "bg_ratio_sol3": [1.054, 1.147, 1.091], "bg_ratio_qkv": [1.068, 1.154, 1.088],
        "bg_ratio_sol3qkv": [1.160, 1.300, 1.168], "bg_ratio_small05": [0.963, 0.869, 0.913],
        "full_forward_steady_s": {"as_served": 1.913, "sol3": 1.482, "qkv": 1.881, "sol3qkv": 1.470},
        "small_forward_steady_s": {"as_served": 0.657, "qkv": 0.641, "small05": 0.360},
        "cpu_rescore": ({arm: {d: {"mean": round(v[0], 4), "bar": round(v[1], 4), "verdict": v[2]} for d, v in cv(arm).items()}
                         for arm in CPU} if ALL else "running, %d of 15 rows" % HAVE),
    },
    "tried": [
        {"title": "Sol on the 3 full forwards (tau 1.13, process patch; arm sol3)", "outcome": "shelved",
         "result": "saves 1.29 s on the lane; background ratio in (max 1.15), still-quarter flicker 11-13x its bar on every seed"},
        {"title": "to_qkv matmul at lofi (arm qkv)", "outcome": "shelved", "result": "saves 0.18 s; 8 lines miss"},
        {"title": "Sol on the 3 full forwards + to_qkv lofi (arm sol3qkv)", "outcome": "shelved",
         "result": "saves 1.43 s; background ratio 1.30 on seed 43: swims"},
        {"title": "half-size first pass 672x384 (arm small05, stand-in for the card's 0.3 MP)", "outcome": "shelved",
         "result": "saves 2.37 s; detail and motion lines miss"},
    ],
    "artifacts": [PAIRS, PAIRS + "/INDEX.txt", PAIRS + "/ROWS.txt", str(D / "read" / "ROWS-beyond-list.md"),
                  ROOT + "/tt-project/t1998/ROWS-beyond-list.md", ROOT + "/tt-project/t1998/NOTES.md", str(D / "score")],
    "context_gaps": [],
    "followups": [{
        "title": "after the look: Sol on full forwards 1-2 with a dense last forward (web default), same-noise rows",
        "kind": "work",
        "spec": "Start only if the owner's agent's look at the sol3 pairs of task 1998 (" + PAIRS + "/sol3) asks for it; "
                "it lands nothing. Task 1998 put Sol on all 3 full forwards of the ErosMax web default first + last 10 s "
                "clip (8 small + 3 full LCM): 1.29 s saved on the lane yyz2-c21u08, background ratio inside 1.25, but "
                "still-quarter flicker 11-13x its bar on every seed; task 1180 saw the same when Sol ran on the last "
                "forward. Arm: full forwards 1-2 sparse, full forward 3 dense (expected about 0.86 s), against as served "
                "from the same noise, seeds 42-44, both sides in one broker job on a lane, with the driver and readers of "
                "tt-project/t1998 (drive1998.py with its process patch _sol_on_refine, secs1998.py, judge1998.py, pairs1998.py; the rule as written there). Every row "
                "carries the still-background flicker row and its difference video (order 6745). no_push: measurement only. "
                "gap: clip time against the target (8.0 s for the 10 s clip); each open cut with seconds per clip, measured "
                "or estimated; the gap left."}],
}
if not ALL:
    res.update({
        "waiting_for": "the CPU rescore of the two VBench lines near their bars (detached job t1998-cpu2 of run 8207, on yyz2-c31u02)",
        "retry_when": ROOT + "/tt-project/harness/bin/ttp detach --check " + RC,
        "retry_after_s": 0 if ENDED else 900, "wake_tier": "standard" if ENDED else "light",
        "next_step": "cd " + ROOT + " && tt-project/t1998/finish1998.sh $TTP_RUN_DIR/result.json (reruns the writers with the "
                     "CPU lines, commits the task folder's ROWS file with tp-commit and writes the hand-off; status done when "
                     "15 CPU rows are in), then one ttp note with the CPU lines of "
                     "/home/smarton/fasth3/data/t1998/read/cpu-lines.txt, and tp-commit --check",
    })
    res.pop("followups", None)   # the follow-up goes with the done hand-off only, so it is filed once
    if ENDED:   # the rescore ended short of its rows: a standard run reads its log and reruns the missing rows
        res["waiting_for"] = ("the CPU rescore ended with %d of 15 rows (detached job t1998-cpu2 of run 8207): its missing rows "
                              "are to be rerun" % HAVE)
        res["next_step"] = ("read the last 20 lines and the first error line of " + RC[:-3] + ".log, rerun the missing rows "
                            "with tt-project/harness/bin/fasth3-score --list " + str(D) + "/score/list-cpu.txt (detached; "
                            "rows already scored are skipped), then " + res["next_step"])
Path(a.out).write_text(json.dumps(res, indent=1))
print("wrote %s: status %s, message %d chars, CPU rows %d of 15" % (a.out, res["status"], len(msg), HAVE))
