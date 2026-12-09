#!/usr/bin/env python3
"""FastH3 task 1594: writes the hand-off ($TTP_RUN_DIR/result.json) from the facts of run 6082.

  handoff1594.py waiting                 the diagnostic job has not ended: the answer so far, and the wait on it
  handoff1594.py done <reading file>     the final answer; the file holds the worker's reading of the diagnostic
                                         job (markdown lines, with diag1594.py's own lines quoted in it)
The facts are in NOTES.md ("Run 6082"); a wake that finds new ones edits the text here first.
"""
import json
import os
import sys

GH = "https://github.com/tenstorrent/tt-metal"
TASK = "[task #1594](%s/tree/fasth3-opt/tt-project/t1594)" % GH
T1467 = "[task #1467](%s/tree/fasth3-opt/tt-project/t1467)" % GH
BUILT = "[ba296b215de6](%s/commit/ba296b215de653fbed0076d0a75e3e1915e176db)" % GH
TIP = "[a29b7b89691c](%s/commit/a29b7b89691c78f625dd18c3b71074ef6ae9e077)" % GH
RUN6082 = "/home/smarton/fasth3/tt-metal/tt-project/state/runs/6082"
PROBE = "/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check %s/diag1594.rc" % RUN6082
JOBLINE = ("`ttp lock yyz2-d26u08 -- ssh -o BatchMode=yes yyz2-d26u08 /home/smarton/fasth3-d26u08/bin/job1594.sh "
           "flash <tag> <budget 150..570> <label> <plan> [tasks file]`")

HEAD = """yyz2-d26u08 is set up, but it is not READY: it does not render the proof clip like blx04, and it does not repeat its own renders (%(TASK)s).

**Conclusion**
- The Flash proof clip (hedgehog ex4 start picture, seed 44, 10 s, 1344x768, 6 forwards, as served) ran on yyz2-d26u08 in 15.08 s warm at host load 12.2. Its bytes differ from blx04's clip of the same commit, request and seed: PSNR 26.9 dB on luma. The first stage that differs is the denoise.
- The box is not repeatable: it rendered this one request four times (two jobs, warm-up clip and row clip each) and gave four different clips. blx04 gives the same bytes in all 8 jobs on record, one of them at this commit, and yyz2-d35u08 matched blx04's bytes in %(T1467)s. So the tree and the weights are not the cause.
- I wrote no READY marker: tasks pick a lane by that file alone, and same-noise picture pairs or byte checks made on this box would be wrong.

**State read**
- bh-glx-803-d26u08, 32 chips, shared with Quad under `ttp lock yyz2-d26u08`. It has no /mnt/raid, so the lane folder is `/home/smarton/fasth3-d26u08` on the root disk: 271 G used, 289 G free at 02:32 EST. The unmounted NVMe is untouched.
- Chips: 31 of 32 read at 00:42 EST (08:00.0 was absent while Quad's run reset the box), 32 at 00:47 EST. From 01:09 to 01:51 EST all 32 were on PCI but the firmware answered on only 1; our first job stopped at the open with `Query mappings failed on device 0 (0000:01:00.0): No such device` and wrote nothing. All 32 answer since 01:55 EST.
- We did no reset, repair or chip write.

**Set-up (done)**
- Tree: ltx-rt commit %(BUILT)s, built on the box at nice 19 (7.3 G). The box's build is at this commit, not at the tip %(TIP)s.
- Weights, each file's sha256 equal to blx04's list:

| Weights | Files | Size | Source |
|---|---|---|---|
| HyperFlow Flash | 9 | 26 G | Hugging Face |
| base H3, with the 62 G transformer | 45 | 135 G | fetched on the box |
| step adapters (LightX2V 4-step, HyperFlow 8-step) | 2 | 4 G | copied from blx04 |

- Caches: 93 G in the lane folder.

**Proof rows** (same commit, request, seed and start noise)

| | yyz2-d26u08, job p1-071202 | blx04, job 366 |
|---|---|---|
| start noise sha256 | equal | equal |
| latent sha256 | 90791a7cbb14a25e | 9e4ba95f7a2ecf18 |
| frames sha256 | e228d21ca36dd9e8 | 0b9816e082610250 |
| audio sha256 | 836411cbc88fa5cc | b0a8bb3af139fae6 |
| warm seconds a clip | 15.08 at host load 12.2 (14.95 at load 5.4 in the job before) | 15.42-15.43 at load 63-70, 17.0-17.2 at load 40-45 |
| seconds a forward | 2.16 | 2.22 |

- PSNR against blx04's clip: luma 26.94 dB, all planes 28.65 dB, first frame 47.51 dB, lowest 23.32 dB at frame 142; 0 of 243 frames are equal.
- Latents: correlation 0.988 with blx04's and 13%% of the values exactly equal. The difference is near zero at the anchored first and last frames and largest where the hedgehog moves. So these are small numeric differences that six forwards amplify, not gross corruption: the clip looks like a normal clip.
- Seconds across boxes are relative: blx04 was under a much higher host load.

**READY**: not written (`/home/smarton/fasth3-d26u08/READY` does not exist). The box could still take speed rows and does-it-run device tests if the coordinator chooses that, with %(JOBLINE)s. On this older build a Flash 15 s first + last job sets `MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES=0`. The rebuild at the tip waits until the proof clip matches.

**What Quad was told** (four notes)
1. Before the first device run: FastH3 uses the box under `ttp lock yyz2-d26u08`, please take the same lock. That note also named a chip read at "00:58 EST" that did not happen: the reads were at 00:42 and 00:47 EST. Note 4 corrects it.
2. After 01:45 EST, once: the firmware answers on fewer than 32 chips, could Quad run its reset and say when 32 read.
3. 02:12 EST: all 32 answer since 01:55 EST, the ask is dropped, our jobs run under the lock at 600 s or less each.
4. 02:33 EST: the box does not repeat its renders (the evidence above); hardware is our first guess, since chip 08:00.0 dropped off PCIe twice on 12-09; does Quad's run see the same. No reset or repair from us.
"""

WAIT_TAIL = """
**Still running**: one diagnostic job (400 s, under the lock) is queued behind ttproject's checks and Quad's task 15473 (state at 02:38 EST). It runs the same computation on all 32 chips to see whether one stands out, and records every chip's rows after each forward to find where two renders of one request first part. Its result is added here when it ends, and Quad gets one more note only if it names a chip.
"""

DONE_HEAD = """
**Diagnostic job**
"""


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("waiting", "done") or (mode == "done" and len(sys.argv) != 3):
        sys.exit(__doc__)
    run_dir = os.environ.get("TTP_RUN_DIR") or sys.exit("HANDOFF_NO: TTP_RUN_DIR is not set")
    fill = dict(TASK=TASK, T1467=T1467, BUILT=BUILT, TIP=TIP, JOBLINE=JOBLINE)
    message = HEAD % fill
    metrics = {
        "proof_clip_warm_s_yyz2_d26u08": 15.078, "proof_clip_host_load1": 12.2, "s_per_forward": 2.16,
        "blx04_warm_s": "15.42-15.43 at load 63-70, 17.0-17.2 at load 40-45",
        "bytes_match_blx04": False, "psnr_luma_db": 26.94, "psnr_all_planes_db": 28.65,
        "frames_equal": "0 of 243", "latent_correlation": 0.988033, "renders_of_one_request_distinct": "4 of 4",
        "chips_answering": 32, "lane_size_g": 271, "root_disk_free_g": 289, "ready": False,
        "build_commit": "ba296b215de6",
    }
    tried = [
        {"title": "Flash proof clip on yyz2-d26u08 against blx04's clip of the same commit, request and seed",
         "outcome": "rejected", "result": "bytes differ, luma PSNR 26.94 dB; four renders of the request, four clips"},
        {"title": "latent rows against blx04's", "outcome": "kept",
         "result": "correlation 0.988, near zero at the anchored ends: small differences the forwards amplify"},
        {"title": "diagnostic job: one computation on all 32 chips, every chip's rows after each forward",
         "outcome": "kept", "result": "queued under the lock at 02:38 EST" if mode == "waiting" else "see message"},
    ]
    res = {
        "summary": (
            "yyz2-d26u08 is set up (tree ba296b215de6 built, Flash, base H3 and the two step adapters sha256-equal "
            "to blx04's lists, caches built, 271 G) and the Flash proof clip ran at 15.08 s warm (host load 12.2; "
            "blx04 15.4-17.2 s under load 40-70). Its bytes differ from blx04's clip of the same commit: luma PSNR "
            "26.94 dB, first differing stage the denoise. The box gave four different clips for four renders of the "
            "one request, while blx04 repeats its bytes in 8 jobs, so the box is not repeatable and no READY marker "
            "was written. Quad was told in four notes; no reset, repair or chip write from our side."),
        "message": message,
        "no_push": "set-up scripts, drivers and notes only, all under tt-project/t1594/; no code change for ltx-rt",
        "metrics": metrics,
        "tried": tried,
        "artifacts": [
            "tt-project/t1594/NOTES.md", "tt-project/t1594/drive_flash1594.py", "tt-project/t1594/diag1594.py",
            "/home/smarton/fasth3/data/t1594/ROWS.txt", "/home/smarton/fasth3/data/t1594/out/flashon-d26/",
            "yyz2-d26u08:/home/smarton/fasth3-d26u08/",
        ],
        "context_gaps": [
            "the spec does not say whether READY may be written when the proof clip's bytes differ; I read the "
            "lanes file (a lane is usable while READY exists) as: no",
        ],
    }
    if mode == "waiting":
        res["message"] = message + WAIT_TAIL
        res.update({
            "status": "waiting",
            "cells": ["state", "setup", "proof-clip"],
            "waiting_for": ("the diagnostic job diag1594 (tag x1-073331), queued on lock yyz2-d26u08 behind "
                            "ttproject's spilled checks and Quad task 15473"),
            "retry_when": PROBE,
            "retry_after_s": 600,
            "wake_tier": "standard",
            "on_pass_cmd": "/home/smarton/fasth3/tt-metal/tt-project/t1594/diagpass1594.sh",
            "next_step": (
                "Read the last section of tt-project/t1594/NOTES.md and /home/smarton/fasth3/data/t1594/DIAG.txt "
                "(diagpass1594.sh wrote it: the job's rc and diag1594.py's lines). rc 0: write the reading to a "
                "file, one note to Quad only if a chip is named, then `python3 tt-project/t1594/handoff1594.py "
                "done <reading file>`. rc 75 or 7: send the job again once with a new tag and wait again. rc 6 or "
                "9: quote the first error line and the last 20 log lines, then hand off done without the reading."),
        })
    else:
        reading = open(sys.argv[2]).read().strip()
        res["message"] = message + DONE_HEAD + reading + "\n"
        res.update({
            "status": "done",
            "outcome": "kept",
            "cells": [
                "state", "setup", "proof-clip",
                {"cell": "ready", "state": "not finished",
                 "why": "the proof clip does not match blx04 and the box does not repeat its own renders"},
            ],
            "followups": [{
                "title": "yyz2-d26u08: proof clip again and READY once the box repeats its renders",
                "kind": "work",
                "spec": (
                    "When Quad or the box's owners say yyz2-d26u08 was repaired or reset (no probe feeds this: "
                    "start it on their word), render the Flash proof clip twice under the lock: `ttp occupancy "
                    "yyz2-d26u08 --step test && ttp lock yyz2-d26u08 -- tt-project/t1594/chain1594.sh _job <tag> "
                    "570 flashon-d26r` (plan and files are staged; tt-project/t1594/NOTES.md has the rows of "
                    "12-09). Compare frames_sha256 with blx04's 0b9816e082610250 (job 366, same commit "
                    "ba296b215de6). Equal: rebuild the box's tree at the ltx-rt tip at nice 19 with a low job "
                    "count (message id 3897), run `tt-project/t1594/ready1594.sh put`, post `READY: yyz2-d26u08` "
                    "with the commit, the weights list and the command line. Not equal: one note to Quad with the "
                    "hashes, no READY. No reset, repair or chip write from FastH3; device runs at most 600 s."),
            }],
        })
    out = os.path.join(run_dir, "result.json")
    with open(out + ".new", "w") as f:
        json.dump(res, f, indent=1)
    os.rename(out + ".new", out)
    print("HANDOFF_OK %s status=%s message=%d chars" % (out, res["status"], len(res["message"])))


if __name__ == "__main__":
    main()
