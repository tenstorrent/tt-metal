#!/usr/bin/env python3
"""t1355: the texts that follow the landing, from evidence/land-proof.json and the landed commit.

  finish1355.py note <proof.json> <landed sha>                          the note to sulphur
  finish1355.py final <proof.json> <landed sha> <when> <posted> <kept>  the last hand-off (JSON)

The seconds of jobs 011 and 018 are the ones read in run 4901 (table1355.py on out/srv/renders.jsonl).
"""
import json
import sys

TESTED = "23ef9097eb554ea7e2930d8ae8275c3fe81a0f41"
GH = "https://github.com/tenstorrent/tt-metal/commit/"
ROWS = [  # recipe, clip eager, clip traced, upscale eager, upscale traced
    ("3 small + 1 full Euler, first+last frame", 6.8085, 6.8705, 0.3222, 0.3368),
    ("4 small + 1 full, first+last frame", 7.7342, 7.7195, 0.3125, 0.3247),
    ("8 small + 3 full, start picture (as served)", 14.3505, 14.4405, 0.3026, 0.3095),
]
NAMES = {"ex4fl-10-f3r1-2e": "3 + 1 Euler", "ex4fl-10-f4r1-2p": "4 + 1", "ex4s-10-f8r3-2p": "8 + 3"}


def link(sha):
    return f"[{sha[:12]}]({GH}{sha})"


def hashes(proof):
    out = []
    for stem, name in NAMES.items():
        parts = []
        for seed in (44, 42):
            h = proof["cells"][f"{stem}-s{seed}"]["hashes"]
            parts.append(f"seed {seed} {h['latent_sha256']} / {h['crc32']} / {h['audio_sha256']}")
        out.append(f"- {name}: " + "; ".join(parts))
    return "\n".join(out)


def land_seconds(proof):
    out = []
    for stem, name in NAMES.items():
        t = [s for seed in (44, 42) for s in proof["cells"][f"{stem}-s{seed}"]["timed_s"]]
        if t:
            out.append(f"{name} " + " and ".join(f"{s:.2f}" for s in t) + " s")
    return "; ".join(out)


def same_head(sha):
    return "" if sha == TESTED else f" (tested as {TESTED[:12]} before the push)"


def note(proof, sha):
    job = "/".join(proof["job"])
    return f"""No action needed: task 1355's landing changes nothing serving has to set or warm.
Landed on ltx-rt: {link(sha)}{same_head(sha)} (minimax_h3: no refine noise is drawn for a request whose first pass does not run).
- Seconds saved per two-pass clip: 0. The upscaler trace this task was for measured no gain on blx04 (jobs 011 and 018, ErosMax v1t, 10 s 1344x768): upscaler 0.322 -> 0.337 s and clip 6.81 -> 6.87 s on 3 small + 1 full Euler, 7.73 -> 7.72 s on 4 + 1, 14.35 -> 14.44 s on 8 + 3. It does not land.
- Off switch: none. MINIMAX_H3_LOWRES_UPSCALER_TRACE does not exist on ltx-rt.
- To warm: nothing new. The landed commit adds no trace and no program.
- What the commit does: a request that asks for two passes at a shape that falls back to one pass no longer draws refine noise on a host thread (about 0.04 s of host work on such clips). Two-pass clips: same output and same seconds.
- Output check on the landing head, blx04 job {job}: {proof['clips']} of {proof['clips']} clips (3 + 1 Euler, 4 + 1, 8 + 3; seeds 44 and 42) give the latent sha256, frame crc32 and sound sha256 of the earlier tree, e.g. 3 + 1 Euler seed 44: {proof['cells']['ex4fl-10-f3r1-2e-s44']['hashes']['latent_sha256']} / {proof['cells']['ex4fl-10-f3r1-2e-s44']['hashes']['crc32']} / {proof['cells']['ex4fl-10-f3r1-2e-s44']['hashes']['audio_sha256']}.
- The 3 small + 1 full Euler numbers of note c7be17e6a3625f4c stand: 6.81 s a clip on the ltx-rt tip, decode overlap 64.
[Authored by AI]"""


def final(proof, sha, when, posted, kept):
    job = "/".join(proof["job"])
    n = proof["clips"]
    done = open(posted).read() if posted else ""
    sul = ("sulphur has the note with the commit, the 0 s, no switch and nothing to warm."
           if "note to sulphur sent" in done else "The note to sulphur did not go out from the landing script: see the summary.")
    table = "\n".join(f"| {r} | {a:.2f} -> {b:.2f} s | {c:.3f} -> {d:.3f} s |" for r, a, b, c, d in ROWS)
    message = f"""Task 1355, the trace of the learned upscaler in the two-pass recipe: the trace saves nothing, so it does not land. The small refine-noise fix of the same task landed: {link(sha)} is on ltx-rt since {when}.

**Seconds per two-pass clip, before (eager, as served) -> after (traced).** blx04 jobs 011 and 018, ErosMax v1t as serving loads it, 10 s 1344x768, each arm as a block with its first clip dropped, decode overlap 64 in every arm:

| recipe | clip | upscaler |
|---|---|---|
{table}

The traced upscaler is 0.007 to 0.015 s slower, not 0.2 s faster; the 0.2 s in the task was an estimate, never measured. Task 1329's job 755 read the upscaler at 0.300 s a clip and this job reads the same bucket at 0.303 to 0.322 s, so the bucket is right. A trace only removes the host's work of sending the ops, and that is not where the time goes: about 0.16 s is the device running the net, the other 0.16 s is the upload, the wait at read-back and host maths (not split further). The trace would also take 12 to 13 MB of device memory and one warm-up clip per shape. Its commit is kept on blx04 as the local tag archive/t1355-upscaler-trace.

**Output unchanged.** Eager and traced give the same bytes on all 3 recipes at seeds 44 and 42 (latent sha256 / frame crc32 / sound sha256):
{hashes(proof)}

The landing head{same_head(sha)} gave these hashes again on {n} of {n} clips (blx04 job {job}; its timed clips: {land_seconds(proof)}). Bit-identical output needs no quality row.

**What landed.** {link(sha)}: a request whose first pass does not run (a shape that falls back to one pass) no longer draws refine noise on a host thread, about 0.04 s of host work on such clips. Two-pass clips keep their output and their seconds. No switch, nothing new to warm. CPU tests: 682 passed, 3 skipped. No fallback clip was rendered on the device (the job's driver has no such shape); the CPU tests cover that path.

**Against 8.0 s** (10 s first+last-frame clip on the device): 3 small + 1 full Euler is 6.81 s on the ltx-rt tip, 1.19 s under the target (7.10 s on the older tree of job 738; served one pass 9.97 s). 4 small + 1 full is 7.73 s, 0.27 s under. The 6.81 s is: 0.72 s before the first forward (text 0.39, keyframes 0.25, rest 0.08), 0.80 s first small forward with its set-up, 2 x 0.63 s small forwards, 2.35 s refine stage (upscaler 0.32, full forward 2.01, rest 0.02) and 1.68 s after the last forward (sound decode 0.38, video decode 1.28, rest 0.02), 6.81 s in sum. Open cut: the upscaler's own device and read-back time, at most about 0.15 s a clip, an estimate, not measured. The target needs no further cut on this recipe.

{sul}"""
    summary = (
        f"The upscaler trace measured no gain on blx04 jobs 011 and 018 (upscaler 0.322 -> 0.337 s, clip 6.81 -> 6.87 s on "
        f"3 small + 1 full Euler; 7.73 -> 7.72 s on 4 + 1; 14.35 -> 14.44 s on 8 + 3) with bit-identical output on 3 recipes x 2 "
        f"seeds, so it is rejected and kept only as local tag archive/t1355-upscaler-trace (dca74c60578d). Step 2 landed alone as "
        f"{sha[:12]} on ltx-rt at {when} (64 added lines; H3 host tests 682 passed, 3 skipped; ttp checks and the review of "
        f"{TESTED[:12]} pass); the e2e on the landing head, blx04 job {job}, gave the earlier hashes on {n} of {n} clips. "
        f"ab-check: job 755's 0.300 s upscaler bucket is confirmed (0.303-0.322 s here); the A/B saving is 0 because the trace "
        f"removes only host op dispatch, and fasth3-reconcile's warning on that pair is this difference, not a wrong number. "
        f"reconcile: 0.7167 + 0.8027 + 2 x 0.6299 + 2.3500 + 1.6795 = 6.8087 s against the clip's 6.8085 s; residues 0.084, 0.021 "
        f"and 0.017 s named in the message. gap: 6.81 s against 8.0 s, 1.19 s under; open cut the upscaler's device time, at most "
        f"0.15 s, unmeasured. fasth3-gap-row was not run: nothing was saved. User msg #3283 (pass everything without the user's "
        f"word) changed no step here: no ask went to the user. Landing script: {done.strip() or 'no posts recorded'}. Data folder: {kept}."
    )
    doc = {
        "status": "done",
        "summary": summary,
        "message": message,
        "outcome": "landed",
        "cells": ["trace-code", "cpu-tests", "job-ab", "same-output-proof"],
        "artifacts": [
            f"{GH}{sha}",
            "tt-project/t1355/evidence/land-proof.json",
            "tt-project/t1355/evidence/table-srv.txt",
            "tt-project/t1355/evidence/table-land.txt",
            "tt-project/t1355/NOTES.md",
            "local tag archive/t1355-upscaler-trace (dca74c60578d: the rejected trace commit a7c3172462d0 on its tree)",
        ],
        "metrics": {
            "clip_s_3p1_euler_eager": 6.8085, "clip_s_3p1_euler_traced": 6.8705,
            "clip_s_4p1_eager": 7.7342, "clip_s_4p1_traced": 7.7195,
            "clip_s_8p3_eager": 14.3505, "clip_s_8p3_traced": 14.4405,
            "upscale_s_3p1_eager": 0.3222, "upscale_s_3p1_traced": 0.3368,
            "seconds_saved_per_two_pass_clip": 0.0,
            "gap_to_8.0_s_3p1_euler": -1.19,
            "land_job_clips_same_output": f"{n} of {n}",
            "h3_host_tests": "682 passed, 3 skipped",
            "added_lines_on_ltx_rt": 64,
        },
        "tried": [
            {"title": "one device trace of the learned upscaler per input shape (a7c3172462d0)", "outcome": "rejected",
             "result": "0.007-0.015 s slower a clip (upscaler 0.322 -> 0.337 s on 3 + 1 Euler), output bit-identical; 12-13 MB "
                       "DRAM and a warm-up per shape"},
            {"title": "no refine noise drawn when the first pass does not run", "outcome": "kept",
             "result": f"landed as {sha[:12]}; about 0.04 s of a host thread on fallback clips, no change on two-pass clips"},
        ],
        "context_gaps": [
            "the task record lacked the device tag (TTP_NO_DEVICE=1) though the spec orders a blx04 job: the chain submits "
            "under ttp lock blx04-device, a missing-entry note is filed",
            "the spec's 'est. 0.2 s saved' was an estimate with no split of the 0.30 s into host dispatch and device time behind it",
        ],
        "followups": [
            {"title": "Split the learned upscaler's 0.32 s a clip on the device and cut its read-back wait (low priority: 8.0 s is met)",
             "kind": "code",
             "spec": "Low priority: the 3 small + 1 full Euler stream recipe is at 6.81 s against the 8.0 s target (order o497), so this is "
                     "optional. Done task 1355 showed that a trace of `_learned_upscale` (models/tt_dit/pipelines/minimax_h3/"
                     "pipeline_minimax_h3.py) saves nothing: of 0.32 s a clip about 0.16 s is the device running the net and 0.16 s is "
                     "the upload, the wait at read-back and host maths (tt-project/t1355/NOTES.md, evidence/table-srv.txt on fasth3-opt; "
                     "the trace commit is local tag archive/t1355-upscaler-trace). Do: with tt-metal's streaming profiler on one blx04 "
                     "broker job (ErosMax v1t, 10 s 1344x768, 3 small + 1 full Euler, one model load, -t 600, never 1200), split the "
                     "call into upload, net ops and read-back; if one part over 0.05 s can go (keep the upscaled latent on the device "
                     "for the refine pass instead of reading it back, or a cheaper layout), implement it with CPU tests and a same-noise "
                     "A/B as blocks with first clips dropped and hashes of latent, frames and sound. "
                     "ab-check: each bucket beside the earlier A/B of the same stage (task 1355: trace saving 0; task 1329 job 755: "
                     "0.300 s); profiler overhead a bucket; a gap is reconciled or named. "
                     "gap: clip time against the target (8.0 s for the 10 s first+last-frame clip: 6.81 s now); each open cut with "
                     "seconds per clip, measured or estimated; the gap left."},
        ],
    }
    return json.dumps(doc, indent=1)


if __name__ == "__main__":
    proof = json.load(open(sys.argv[2]))
    if sys.argv[1] == "note":
        print(note(proof, sys.argv[3]))
    else:
        print(final(proof, *sys.argv[3:7]))
