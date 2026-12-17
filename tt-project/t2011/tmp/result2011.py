"""result2011.py <reply id> <commit>: writes result.json of task 2011's run from the delivered files."""
import hashlib
import json
import os
import sys
from pathlib import Path

P = "/home/smarton/fasth3/private/flash-sparse-schedule/"
T = Path(__file__).resolve().parent
vb = (T / "vbheld.txt").read_text().strip()
idx = hashlib.sha256(Path(P + "INDEX.txt").read_bytes()).hexdigest()
reply, commit = sys.argv[1], sys.argv[2]
message = f"""Flash sparse schedule test (task #2011, the device half of ltx-rt-mac's attention audit). Flash voice clip, 6 forwards, 10 s, 1344x768, every arm from the same noise as its dense twin, on blx04.

You are not imagining it, but the step schedule alone is not enough. Sparse only in the middle forwards (2-4) fails: a different picture from dense (22.7 dB, PCC 0.81) and 11% more motion in the static background. With forwards 1-2 dense and the first two and last two blocks dense (the set-up of NVIDIA's engine for Flash, tau 1.25) the picture stays near dense (28-29 dB, PCC 0.94-0.96) and a blind side-by-side found no background swimming on 3 seeds.

| arm | sparse | seed 42 | seed 51 | seed 52 | clip |
|---|---|---|---|---|---|
| D | none | - | - | - | 15.42 s |
| M234 | forwards 2-4, all blocks | FAIL x1.11 | not run | not run | about -2.4 s (estimate) |
| N | forwards 3-6, 4 edge blocks dense | pass x1.08 | pass x0.99 | FAIL x1.13 | 12.44 s (-2.98 s, -19%) |
| NE | forwards 3-4, same blocks, dense end | pass x1.06 | pass x0.98 | FAIL x1.11 | 13.94 s (-1.48 s, -10%) |

x = motion of the static background against dense; the line is 1.10, set before any arm was read.

- The seed 52 miss is in the first second only: +0.03 grey levels a frame pair on a bump the dense clip has too, not visible in stills. It is over the line, so I propose neither arm as a default.
- Full attention at the end (NE against N) buys little, for half the saving.
- In N and NE the fine-detail region moves 5-10% more than dense over the clip and 14-28% more in its last 2 s, on every seed. Reported, not part of the line.
- A sparse forward takes 1.52 s against 2.26 s dense (-33%).
- VBench, arm minus dense: imaging_quality -0.006 to -0.009 on seed 42. {vb} No noise band is measured for these.
- Sound is a different take in every arm: voice likeness a little above dense on every seed, wrong words lower on two seeds and higher on one. Lips not measured.
- All sparse could not run: the tree needs at least 1 dense forward.

What our integration lacks against the authors' set-up: a tree key that keeps chosen blocks or the last layers dense (the test used an override in its driver), a preset with the engine's values (first 2 forwards dense, tau 1.25; our opt-in uses tau 1), and the full conformance check of N and NE (sinks, our pre-pass). Flash's authors run it dense by default, and so do we.

Limits: M234 on one seed, N and NE on three; the test does not separate "forward 2 dense" from "edge blocks dense"; seconds are blx04 development figures, relative only.
Clips, stills and tables: {P} (INDEX.txt)."""
rows = {
    "D": {"s42": "accepted, equals task #2003's twin byte for byte", "s51": "accepted", "s52": "accepted, call 15.423 s"},
    "M234": {"s42": {"accepted": True, "verdict": "fail", "static_max_ratio": 1.107, "psnr_y_db": 22.69, "pcc": 0.814, "cos_wave": 0.447}},
    "N": {"s42": {"accepted": True, "verdict": "pass", "static_max_ratio": 1.084, "psnr_y_db": 27.84, "pcc": 0.943, "cos_wave": 0.712},
          "s51": {"accepted": True, "verdict": "pass", "static_max_ratio": 0.988, "psnr_y_db": 28.71, "pcc": 0.9536, "cos_wave": 0.7197},
          "s52": {"accepted": True, "verdict": "fail (frames 1-23)", "static_max_ratio": 1.132, "psnr_y_db": 29.25, "pcc": 0.9550, "cos_wave": 0.8065, "call_s": 12.441}},
    "NE": {"s42": {"accepted": True, "verdict": "pass", "static_max_ratio": 1.057, "psnr_y_db": 27.9, "pcc": 0.944, "cos_wave": 0.716},
           "s51": {"accepted": True, "verdict": "pass", "static_max_ratio": 0.977, "psnr_y_db": 28.79, "pcc": 0.9544, "cos_wave": 0.7212},
           "s52": {"accepted": True, "verdict": "fail (frames 1-23)", "static_max_ratio": 1.111, "psnr_y_db": 29.34, "pcc": 0.9558, "cos_wave": 0.8094, "call_s": 13.940}},
}
res = {
    "status": "done",
    "summary": "The schedule test ran on blx04 through its broker (job 228 pilot on seed 42, job 236 on held seeds 51 and 52; 10 renders, all accepted on their 6 x 49 dispatch table and hooked noise). M234 (sparse forwards 2-4, all blocks) fails on seed 42 (static background x1.107, 22.7 dB, PCC 0.814). N (sparse 3-6, blocks 0, 1, 47, 48 dense) and NE (sparse 3-4, same blocks) pass on seeds 42 and 51 and miss the frozen 1.10 line on seed 52 in frames 1-23 (x1.13, x1.11; +0.03 grey a frame pair, not visible; blind look by a separate judge found no one-sided swimming). Seconds on seed 52, warm: D 15.42 s, N 12.44 (-2.98 s), NE 13.94 (-1.48 s); dense forward 2.257 s, sparse 1.517 s. "
               f"VBench: seed 42 imaging_quality 0.006-0.009 under dense in every arm; {vb} The terminal reply is on thread 301cc257529f9b3f (id {reply}), the receipt for o1081 is filed, and the files with INDEX.txt (sha256 {idx[:16]}) are in {P}. "
               "Nothing changed for order 6883 (host and device overlap) or order 6901 (Flash voice sound, task #2003's). N and NE were picked for the held stage before the VBench rows were in. Box: blx04, because the voice form's weights and cache are only there; figures are development figures, relative only, no qualification.",
    "message": message,
    "cells": rows,
    "cells_unrunnable": {"S6": "dense_steps 0 is not valid for a job: the tree needs at least 1 dense forward"},
    "no_push": "test driver, clips and notes only; nothing lands on ltx-rt",
    "outcome": "shelved",
    "reply_note": reply,
    "metrics": {"dense_forward_s": 2.257, "sparse_forward_4_blocks_dense_s": 1.517, "sparse_forward_all_49_s": 1.457,
                "call_s_D": 15.423, "call_s_N": 12.441, "call_s_NE": 13.940, "saving_s_N": 2.982, "saving_s_NE": 1.483,
                "reconcile_residue_s_max": 0.027, "renders": 10, "device_s_jobs": 399, "vbench_held": vb,
                "gap": "no user target for Flash; D 15.42 s, N -2.98 s, NE -1.48 s a clip, M234 about -2.4 s (estimate, 3 x 0.80 s)",
                "ab_check": "no earlier A/B of a sparse forward on the Flash voice form on record (nearest: task #1882, Flash text and first + last forms, whole clips, not clean); no profiler bucket reported"},
    "artifacts": [P, P + "INDEX.txt", "tt-project/t2011/ on fasth3-opt (commit " + commit + ")", "note reply " + reply],
    "tried": [
        {"title": "M234: sparse forwards 2-4, all 49 blocks", "outcome": "rejected", "result": "seed 42: static background x1.107 of dense, 22.7 dB, PCC 0.814"},
        {"title": "N: sparse forwards 3-6, blocks 0, 1, 47, 48 dense", "outcome": "shelved", "result": "pass seeds 42, 51 (x1.084, x0.988); x1.132 in frames 1-23 on seed 52; -2.98 s a clip"},
        {"title": "NE: sparse forwards 3-4, same blocks dense", "outcome": "shelved", "result": "pass seeds 42, 51 (x1.057, x0.977); x1.111 in frames 1-23 on seed 52; -1.48 s a clip"},
        {"title": "S6: all forwards sparse", "outcome": "rejected", "result": "not runnable: dense_steps 0 is not valid for a job"},
    ],
    "context_gaps": ["The 1.10 static-background line has no measured noise band on this form; whether a x1.11-1.13 miss in one window on 1 of 3 seeds bars an arm from serving is the owner's call.",
                     "No lips measure exists for the voice form."],
    "followups": [{"title": "Sol sparse attention on ltx-rt: a key that keeps named blocks dense, and the engine's Flash preset",
                   "kind": "code",
                   "spec": "Needs the coordinator's check of charter cover first (optimization pause; msg 6773's exception ends with this task's rows). Add on ltx-rt a key that keeps a list of compact blocks dense in sparse forwards (task #2011 used a driver override for blocks 0, 1, 47, 48: tt-project/t2011), CPU tests of the dispatch table, and a preset with the engine's values for Flash (first 2 forwards dense, tau 1.25, edge blocks dense), off by default. No default-on change: N and NE miss the 1.10 static-background line on seed 52 (rows in " + P + "). Open beside it: full conformance of N and NE (sinks, pre-pass), a noise band for the 1.10 line and VBench, M234 on more than one seed, a lips measure."}],
}
out = Path(os.environ["TTP_RUN_DIR"]) / "result.json"
out.write_text(json.dumps(res, indent=1))
print(out, len(message), "chars in message")
