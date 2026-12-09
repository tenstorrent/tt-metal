#!/usr/bin/env python3
"""FastH3 task 1594: the hand-off texts of the yyz2-d26u08 lane.
  handoff1594.py wait               this run's result.json ($TTP_RUN_DIR): waiting, with the model-free re-proof stages
  handoff1594.py done               fallback: done with the ready cell open and the re-proof as a follow-up
  handoff1594.py prooftail <D>      the second job's lines for PROOF.txt (stdout); used by reproof1594.sh finish
  handoff1594.py ready <D> <dest>   the done hand-off once READY is written; used by reproof1594.sh finish
"""
import json, os, sys, time

os.environ["TZ"] = "America/Toronto"; time.tzset()
GH = "https://github.com/tenstorrent/tt-metal"
def task(n): return "[task #%d](%s/tree/fasth3-opt/tt-project/t%d)" % (n, GH, n)
def commit(sha): return "[%s](%s/commit/%s)" % (sha[:12], GH, sha)
TASK, T1467, T1593, T1588 = task(1594), task(1467), task(1593), task(1588)
BUILT = commit("ba296b215de653fbed0076d0a75e3e1915e176db")
TIP = commit("2b2e9aef9905499cecc1064828a3476871e5bde4")
LANE = "/home/smarton/fasth3-d26u08"
D = "/home/smarton/fasth3/data/t1594"
JOBLINE = ("`ttp lock yyz2-d26u08 -- ssh -o BatchMode=yes yyz2-d26u08 " + LANE +
           "/bin/job1594.sh flash <tag> <budget 150..570> <label> <plan> [tasks file]`")
CLIPDESC = "Flash, hedgehog ex4 start picture, seed 44, 10 s, 1344x768, 6 forwards, as served"
BLX_S = "15.42-15.43 at load 63-70, 17.0-17.2 at load 40-45"
NO_PUSH = "set-up scripts, drivers and notes only, all under tt-project/t1594/; no code change for ltx-rt"
GAPS = ["the spec does not say whether READY may be written when the proof clip's bytes differ; I read the lanes "
        "file (a lane is usable while READY exists) as: no"]
ARTIFACTS = ["tt-project/t1594/NOTES.md", "tt-project/t1594/gate1594.sh", "tt-project/t1594/reproof1594.sh",
             "tt-project/t1594/handoff1594.py", "tt-project/t1594/ready1594.sh", "tt-project/t1594/drive_flash1594.py",
             "tt-project/t1594/diag1594.py", D + "/ROWS.txt", D + "/DIAG.txt", D + "/out/flashon-d26/",
             "yyz2-d26u08:" + LANE + "/"]

STATE = (
    "\n**State read**\n"
    "- bh-glx-803-d26u08, 32 chips, shared with Quad under `ttp lock yyz2-d26u08`.\n"
    "- Lane folder: `" + LANE + "` on the root disk (271 G used, 289 G free at 02:32 EST). The box had no /mnt/raid at "
    "set-up. Quad has since formatted the spare NVMe and mounted it there for its own files (change ledger 8499 and "
    "8500); our lane does not use it.\n"
    "- Chips: 31 of 32 read at 00:42 EST (08:00.0 was absent while Quad's run reset the box), 32 at 00:47 EST. From "
    "01:09 to 01:51 EST all 32 were on PCI but the firmware answered on only 1; our first job stopped at the open with "
    "`Query mappings failed on device 0 (0000:01:00.0): No such device` and wrote nothing. All 32 answer since 01:55 "
    "EST, after Quad's own reset of 01:54 EST (Quad's task 15476).\n"
    "- We did no reset, repair or chip write.\n")
SETUP = (
    "\n**Set-up (done)**\n"
    "- Tree: ltx-rt commit " + BUILT + ", built on the box at nice 19 (7.3 G). The box's build is at this commit, not "
    "at the tip " + TIP + ".\n"
    "- Weights, each file's sha256 equal to blx04's list:\n\n"
    "| Set | Files | Size | From |\n|---|---|---|---|\n"
    "| HyperFlow Flash | 9 | 26 G | Hugging Face |\n"
    "| base H3, with the 62 G transformer | 45 | 135 G | fetched on the box |\n"
    "| step adapters (LightX2V 4-step, HyperFlow 8-step) | 2 | 4 G | copied from blx04 |\n\n"
    "- Caches: 93 G in the lane folder.\n")
ROWS_BAD = (
    "\n**Proof rows** (" + CLIPDESC + ")\n\n"
    "| | yyz2-d26u08, job p1-071202 (02:12 EST) | blx04, job 366 (same commit) |\n|---|---|---|\n"
    "| start noise | equal | equal |\n"
    "| latent | 90791a7cbb14a25e | 9e4ba95f7a2ecf18 |\n"
    "| frames | e228d21ca36dd9e8 | 0b9816e082610250 |\n"
    "| audio | 836411cbc88fa5cc | b0a8bb3af139fae6 |\n"
    "| warm seconds a clip | 15.08 at host load 12.2 (14.95 at load 5.4 in the job before) | " + BLX_S + " |\n"
    "| seconds a forward | 2.16 | 2.22 |\n\n"
    "- PSNR against blx04's clip: luma 26.94 dB, all planes 28.65 dB, first frame 47.51 dB, lowest 23.32 dB at frame "
    "142; 0 of 243 frames are equal.\n"
    "- Latents: correlation 0.988 with blx04's, 13% of the values exactly equal. The difference is near zero at the "
    "anchored frames and largest where the hedgehog moves. So these are small numeric differences that six forwards "
    "amplify, not gross corruption: the clip looks like a normal clip.\n"
    "- Seconds across boxes are relative: blx04 was under a much higher host load.\n"
    "- All six renders on this box were made after Quad's reset of 01:54 EST, so no re-render is owed for it.\n")
DIAG = (
    "\n**Diagnostic job** (x1-073331, 03:04-03:07 EST, 133 s, host load 8.1 at its end)\n"
    "- It rendered the request twice in one process and recorded every chip's rows after each forward.\n"
    "- The inputs are equal in both renders: start noise, prompt rows and start-picture rows.\n"
    "- A fixed self-test computation, 3 passes on all 32 chips, gave one sum everywhere: no odd chip.\n"
    "- First difference: the video rows after forward 1, on all 32 chips. Within one render all 32 chips hold the same "
    "rows after every forward, so the job cannot name a chip.\n"
    "- The tree, compiler, flags and OS are the same as on the boxes that match. The arm with a build copied from "
    "blx04 was not run.\n"
    "- Quad's task 15473 holds the box's lock since 03:07 EST: chip 05:00.0 (tray 1, ASIC 5) has a NOC data fault and "
    "its tray test runs with the automatic workaround. That fits what we see, but it is Quad's finding; our job does "
    "not prove it.\n")
QUAD = (
    "\n**What Quad was told** (four notes)\n"
    "1. Before the first device run: FastH3 uses the box under `ttp lock yyz2-d26u08`, please take the same lock. That "
    "note also named a chip read at 00:58 EST that did not happen (the reads were at 00:42 and 00:47 EST); note 4 "
    "corrects it.\n"
    "2. After 01:45 EST, once: the firmware answers on fewer than 32 chips; could Quad run its reset and say when 32 "
    "read.\n"
    "3. 02:12 EST: all 32 answer since 01:55 EST, the ask is dropped, our jobs run under the lock at 600 s or less "
    "each.\n"
    "4. 02:33 EST: the box does not repeat its renders; hardware is our first guess, since chip 08:00.0 dropped off "
    "PCIe twice on 12-09; does Quad's run see the same. No reset or repair from us.\n\n"
    "None since: the coordinator's update of 03:14 EST said the 01:54 EST reset was Quad's own and not to ask Quad "
    "again.\n")
NEXT = (
    "\n**What happens next** (no worker needed)\n"
    "- A probe watches Quad's task 15473, the box's change ledger and the lock.\n"
    "- When Quad's chip work has ended and the lock is free, or at 09:32 EST at the latest, the proof clip runs twice "
    "under the lock (two jobs, about 130 s each).\n"
    "- Both clips equal blx04's bytes: the READY marker is written, `READY: yyz2-d26u08` is posted and the final "
    "answer replaces this one.\n"
    "- Anything else (bytes differ, under 32 chips, box busy, a failed job): a worker is woken with the rows.\n"
    "- After READY the tree is rebuilt at the tip " + TIP + ".\n")
READY_NO = (
    "\n**READY**: not written. The marker would be `" + LANE + "/READY` in lane folder `" + LANE + "`; the box's build "
    "is at " + BUILT + ". Tasks pick a lane by that file alone, and same-noise picture pairs or byte checks made on "
    "this box now would be wrong. The box could still take speed rows and does-it-run device tests if the coordinator "
    "chooses that, with " + JOBLINE + ". On this older build a Flash 15 s first + last job sets "
    "`MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES=0`.\n")
CONCL_BAD = (
    "\n**Conclusion**\n"
    "- The Flash proof clip (hedgehog ex4 start picture, seed 44, 10 s, 1344x768, 6 forwards, as served) ran on "
    "yyz2-d26u08 in 15.08 s warm at host load 12.2. Its bytes differ from blx04's clip of the same commit, request and "
    "seed: PSNR 26.9 dB on luma. The first stage that differs is the denoise, in its first forward.\n"
    "- The box is not repeatable: it rendered this one request six times in three jobs and gave six different clips. "
    "blx04 gives the same bytes in all 8 jobs on record, one of them at this commit; yyz2-d35u08 (" + T1467 + ") and "
    "yyz2-c21u08 (" + task(1593) + ") matched blx04's bytes. So the tree and the weights are not the cause.\n"
    "- Likely cause: a faulty chip that Quad is working on now (chip 05:00.0, Quad's task 15473).\n")
HEAD_BAD = ("yyz2-d26u08 is set up, but it is not READY: it does not render the proof clip like blx04, and it does not "
            "repeat its own renders (" + TASK + "). The likely cause is a faulty chip Quad is working on; the proof "
            "clip runs again by itself when that work ends.\n")
CONCLUSION_BAD = ("yyz2-d26u08 does not render the proof clip like blx04: bytes differ, luma PSNR 26.94 dB, first "
                  "difference in the first denoise forward on all 32 chips, and six renders of the one request gave "
                  "six clips; 15.08 s warm at host load 12.2 (blx04 15.42 s at load 63-70); not READY, no marker; the "
                  "proof clip runs again by itself after Quad's work on chip 05:00.0")
METRICS = {"proof_clip_warm_s_yyz2_d26u08": 15.078, "proof_clip_host_load1": 12.2, "s_per_forward": 2.16,
           "blx04_warm_s": BLX_S, "bytes_match_blx04": False, "psnr_luma_db": 26.94, "psnr_all_planes_db": 28.65,
           "frames_equal": "0 of 243", "latent_correlation": 0.988033, "renders_of_one_request_distinct": "6 of 6",
           "first_difference": "video rows after forward 1, on 32 of 32 chips", "chips_answering": 32,
           "lane_size_g": 271, "root_disk_free_g": 289, "ready": False,
           "build_commit": "ba296b215de653fbed0076d0a75e3e1915e176db"}
TRIED = [
    {"title": "proof clip on yyz2-d26u08 against blx04 job 366 (jobs p1-071202, b2-070437, x1-073331)",
     "outcome": "rejected", "result": "bytes differ in all six renders, luma PSNR 26.94 dB; 15.08 s warm at load 12.2"},
    {"title": "diagnostic job x1-073331: two renders in one process, every chip's rows after each forward, self-test",
     "outcome": "kept", "result": "inputs equal, self-test equal on 32 chips, first difference after forward 1 on "
                                  "32 of 32 chips; no chip can be named"},
    {"title": "model-free re-proof after Quad's chip work (gate1594.sh, reproof1594.sh)", "outcome": "kept",
     "result": "queued as this hand-off's wait; two jobs, READY only when both equal blx04's bytes"}]
TIP_FOLLOWUP = {
    "title": "yyz2-d26u08 lane: rebuild the tree at the ltx-rt tip, proof clip and seconds row again",
    "spec": "The yyz2-d26u08 lane (" + LANE + ", lock yyz2-d26u08, FastH3 task 1594: tt-project/t1594/NOTES.md) is "
            "READY with its build at ltx-rt commit ba296b215de653fbed0076d0a75e3e1915e176db. Rebuild its tree at the "
            "ltx-rt tip 2b2e9aef9905499cecc1064828a3476871e5bde4 on the box at nice 19 with a low job count (message "
            "id 3897), as task 1588's tipstage1588.sh and tip1588.sh do on yyz2-d30u08 (read them, run copies in your "
            "own folder). Then run the Flash proof clip again under `ttp lock yyz2-d26u08` (tt-project/t1594/"
            "reproof1594.sh shows the job line; new labels), require blx04's bytes (frames 0b9816e082610250), take a "
            "fresh seconds row with the 1-minute host load beside it (retake when the load is over 16), and update the "
            "commit line of " + LANE + "/READY with tt-project/t1594/ready1594.sh. Until then a Flash 15 s first+last "
            "job on this box sets MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES=0. Box rules: every device command under the "
            "lock after `ttp occupancy yyz2-d26u08 --step test`, at most 600 s a run, no reset, no sudo, no chip "
            "write, only the lane folder, leave task 1495's cpu1495/ render alone; a chip that does not read goes to "
            "Quad as one note."}


def now(): return time.strftime("%H:%M EST %m-%d")


def rows_of(path):
    rows, loads, verdict = [], [], ""
    for l in open(path, errors="replace"):
        if l.startswith("{"): rows.append(json.loads(l))
        elif l.startswith("BYTES_"): verdict = l.strip()
        elif l.startswith("LOAD "): loads.append(l.strip())
    return rows, loads, verdict


def load_of(r):
    x = (r.get("host") or {}).get("load1")
    return round(x, 1) if isinstance(x, (int, float)) else x
def sec(x): return "%.2f" % x if isinstance(x, (int, float)) else "not read"


def write(dest, res):
    with open(dest + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.rename(dest + ".tmp", dest)
    print("HANDOFF_OK %s status=%s message=%d chars" % (dest, res["status"], len(res["message"])))


def prooftail(d):
    rows, _, verdict = rows_of(d + "/REPROOF.txt")
    assert verdict.startswith("BYTES_EQUAL") and len(rows) >= 3, verdict
    s = rows[2]
    print("second job %s: the same bytes again (latent %s, frames %s), %s s warm at host load %s"
          % (s["job"], s["latent_sha256"], s["frames_sha256"], sec(s.get("call_s")), load_of(s)))
    print("history: until 04:10 EST 12-09 this box gave ten different clips for this request in five jobs (luma PSNR "
          "26.94 dB against blx04's clip, first difference in the first denoise forward on all 32 chips); Quad worked on chip "
          "05:00.0 (NOC data fault, ticket DIIM-915) in between. Rows or pairs made on this box before %s must not be used." % now())


def ready(d, dest):
    import wait1594 as w   # the texts of run 6153 (ten renders, six notes to Quad)
    rows, loads, verdict = rows_of(d + "/REPROOF.txt")
    assert verdict.startswith("BYTES_EQUAL") and len(rows) >= 3, verdict
    r, s = rows[1], rows[2]
    pj = json.load(open(d + "/PROOF.json")) if os.path.exists(d + "/PROOF.json") else {}
    fwd = (pj.get("box") or {}).get("forward")
    text = open(d + "/READY.txt").read().strip()
    when = time.strftime("%H:%M EST %m-%d", time.localtime(os.path.getmtime(d + "/READY.txt")))
    gate = ""
    try:
        gate = open(d + "/gate.log").read().strip().splitlines()[-1]
    except Exception:
        pass
    st = dict(p.split("=", 1) for p in gate.split() if "=" in p)
    l1, l2 = load_of(r), load_of(s)
    high = all(isinstance(x, (int, float)) and x > 16 for x in (l1, l2))
    secs = "%s s at host load %s (job %s) and %s s at load %s (job %s)" % (
        sec(r.get("call_s")), l1, r["job"], sec(s.get("call_s")), l2, s["job"])
    msg = (
        "yyz2-d26u08 is READY since " + when + ": it now renders the Flash proof clip with blx04's bytes, in two jobs "
        "in a row (" + TASK + ").\n"
        "\n**Conclusion**\n"
        "- The proof clip (" + CLIPDESC + ") equals blx04's clip of the same commit, request and seed byte for byte: "
        "latent " + r["latent_sha256"] + ", frames " + r["frames_sha256"] + ", audio " + r["audio_sha256"] + ".\n"
        "- Warm seconds a clip: " + secs + "; blx04: " + BLX_S + ".\n"
        + ("- Both jobs ran at a host load over 16, so the seconds row is retaken with the rebuild at the tip; job "
           "p1-071202 gave 15.08 s at load 12.2 earlier.\n" if high else "")
        + "- History: until 04:10 EST the box gave ten different clips for this one request in five jobs (luma PSNR "
        "26.94 dB against blx04; first difference in the first denoise forward, on all 32 chips). Quad found a NOC "
        "data fault on chip 05:00.0 (tray 1, ASIC 5; ticket DIIM-915) and worked on it. The last line of our watch: `"
        + gate + "`. We did not test which change fixed it. Rows or pairs made on this "
        "box before " + when + " must not be used.\n"
        "- The build is at " + BUILT + ", not at the tip " + TIP + ": a follow-up rebuilds it there.\n"
        + STATE + SETUP
        + "\n**Proof rows** (" + CLIPDESC + ")\n\n"
        "| | yyz2-d26u08, job " + str(r["job"]) + " | yyz2-d26u08, job " + str(s["job"]) + " | blx04, job 366 (same "
        "commit) |\n|---|---|---|---|\n"
        "| start noise | equal | equal | equal |\n"
        "| latent | " + r["latent_sha256"] + " | " + s["latent_sha256"] + " | 9e4ba95f7a2ecf18 |\n"
        "| frames | " + r["frames_sha256"] + " | " + s["frames_sha256"] + " | 0b9816e082610250 |\n"
        "| audio | " + r["audio_sha256"] + " | " + s["audio_sha256"] + " | b0a8bb3af139fae6 |\n"
        "| warm seconds a clip | " + sec(r.get("call_s")) + " at host load " + str(l1) + " | " + sec(s.get("call_s"))
        + " at host load " + str(l2) + " | " + BLX_S + " |\n"
        + ("| seconds a forward | " + sec(fwd) + " | | 2.22 |\n" if fwd else "")
        + "\n- Seconds across boxes are relative: blx04 was under a much higher host load.\n"
        + w.DIAG2
        + "\n**READY**: lane folder `" + LANE + "`, marker `" + LANE + "/READY` (lock `yyz2-d26u08`), build at "
        + BUILT + ". Posted as `READY: yyz2-d26u08`. The marker's text:\n\n```\n" + text + "\n```\n"
        + w.QUAD2)
    concl = ("yyz2-d26u08 renders the proof clip like blx04: bytes equal (frames " + r["frames_sha256"] + ") in two "
             "jobs in a row, " + secs + "; READY since " + when + ", marker " + LANE + "/READY, build at ltx-rt commit "
             "ba296b215de6 (not the tip). Before Quad's chip work it gave ten different clips for the "
             "request: rows made on it before " + when + " must not be used")
    m = dict(METRICS, bytes_match_blx04=True, ready=True, ready_since=when,
             proof_clip_warm_s_yyz2_d26u08=r.get("call_s"), proof_clip_host_load1=l1,
             second_job_warm_s=s.get("call_s"), second_job_host_load1=l2,
             renders_of_one_request_distinct="10 of 10 before 04:11 EST 12-09; 2 of 2 equal to blx04 after")
    if fwd: m["s_per_forward"] = fwd
    write(dest, {
        "status": "done", "outcome": "kept",
        "summary": "yyz2-d26u08 is a READY FastH3 device lane since " + when + ". Tree at ltx-rt commit ba296b215de6, "
                   "56 weight files sha256-equal to blx04's list, 93 G of caches. The Flash proof clip equals blx04's "
                   "bytes in two jobs in a row: " + secs + "; blx04 " + BLX_S + ". Until 04:10 EST the box gave ten "
                   "different clips for the request (luma PSNR 26.94 dB); Quad worked on chip 05:00.0 in "
                   "between. The marker is " + LANE + "/READY; the READY note is posted and o634's receipt recorded.",
        "message": msg, "conclusion": concl,
        "cells": {"state": "passed: 32 chips answer, lane on the root disk, shared with Quad under the lock",
                  "setup": "passed: tree at ba296b215de6 built on the box, 56 weight files sha256-equal, caches 93 G",
                  "proof-clip": "passed: bytes equal to blx04's in two jobs, " + secs,
                  "ready": "passed: marker " + LANE + "/READY written " + when + ", READY note posted"},
        "no_push": NO_PUSH, "artifacts": ARTIFACTS + [d + "/REPROOF.txt", d + "/PROOF.txt", "tt-project/t1594/READY"],
        "metrics": m, "context_gaps": GAPS, "followups": [TIP_FOLLOWUP],
        "tried": TRIED[:2] + [{"title": "proof clip again after Quad's chip work, two jobs", "outcome": "kept",
                               "result": "both row clips equal blx04's bytes; " + secs}]})


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "prooftail" and len(sys.argv) == 3: return prooftail(sys.argv[2])
    if mode == "ready" and len(sys.argv) == 4: return ready(sys.argv[2], sys.argv[3])
    if mode not in ("wait", "done") or len(sys.argv) != 2:
        sys.exit(__doc__)
    # Since run 6153 the wait and its fallback are wait1594.py's: this wait started proof jobs by itself, which
    # the update of 04:15 EST 12-09 forbids until Quad says its NOC tests pass on chip 05:00.0.
    os.execv(sys.executable, [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "wait1594.py"), mode])
    run = os.environ["TTP_RUN_DIR"]
    body = STATE + SETUP + ROWS_BAD + DIAG + READY_NO + QUAD
    res = {
        "summary": "yyz2-d26u08 is set up (tree at ltx-rt commit ba296b215de6 built on the box, 56 weight files "
                   "sha256-equal to blx04's list, 93 G of caches, 32 chips answering) but not READY. The Flash proof "
                   "clip ran in 15.08 s warm at host load 12.2, but its bytes differ from blx04's (luma PSNR 26.94 "
                   "dB) and six renders of the one request gave six clips. Diagnostic job x1-073331: inputs equal, "
                   "self-test equal on 32 chips, first difference after forward 1 on all 32 chips. Quad's task 15473 "
                   "works on chip 05:00.0 (NOC data fault) under the box's lock since 03:07 EST. No READY marker; the "
                   "proof clip runs again by itself (gate1594.sh, reproof1594.sh) when that work ends.",
        "conclusion": CONCLUSION_BAD, "no_push": NO_PUSH, "artifacts": ARTIFACTS, "metrics": METRICS, "tried": TRIED,
        "context_gaps": GAPS,
        "cells": {"state": "passed: 32 chips answer, lane on the root disk, shared with Quad under the lock",
                  "setup": "passed: tree at ba296b215de6 built on the box, 56 weight files sha256-equal, caches 93 G",
                  "proof-clip": "failed so far: bytes differ from blx04's (luma PSNR 26.94 dB), six renders gave six "
                                "clips; 15.08 s warm at load 12.2; runs again after Quad's chip work",
                  "ready": "not finished: no marker until the row clips equal blx04's bytes in two jobs"}}
    if mode == "wait":
        res.update({
            "status": "waiting",
            "waiting_for": "Quad's task 15473 (chip 05:00.0 work) to end on yyz2-d26u08 and the lock yyz2-d26u08 to "
                           "be free; 09:32 EST 12-09 at the latest",
            "retry_when": "tt-project/t1594/gate1594.sh", "retry_after_s": 900, "wake_tier": "standard",
            "on_pass_cmd": "tt-project/t1594/reproof1594.sh jobs",
            "then": [{"retry_when": "tt-project/t1594/reproof1594.sh rows",
                      "on_pass_cmd": "tt-project/t1594/reproof1594.sh finish", "retry_after_s": 60}],
            "next_step": "nothing by hand while the stages run: gate1594.sh passes, reproof1594.sh jobs renders the "
                         "proof clip in two jobs, reproof1594.sh finish writes READY and the done hand-off at "
                         "$TTP_RESULT when both equal blx04's bytes. A wake means a stage exited non-zero: read its "
                         "REPROOF_NO line, " + D + "/REPROOF.txt, " + D + "/chain/ and tt-project/t1594/NOTES.md "
                         "(section 'Run 6119, the wait').",
            "message": HEAD_BAD + CONCL_BAD + NEXT + body})
    else:
        res.update({
            "status": "done", "outcome": "kept",
            "message": HEAD_BAD + CONCL_BAD + body,
            "followups": [{
                "title": "continue: yyz2-d26u08 proof clip again after Quad's chip work, then READY",
                "spec": "FastH3 task 1594 set the yyz2-d26u08 lane up (" + LANE + ", lock yyz2-d26u08; tt-project/"
                        "t1594/NOTES.md) but its renders did not repeat and differ from blx04's bytes. Quad's task "
                        "15473 works on chip 05:00.0 under the lock. Wait on tt-project/t1594/gate1594.sh (exit 0 once "
                        "that work has ended and the lock is free), then run tt-project/t1594/reproof1594.sh jobs and, "
                        "once " + D + "/REPROOF.txt reads BYTES_EQUAL, reproof1594.sh finish: it writes the READY "
                        "marker, the READY note and the receipt of o634. If the bytes still differ, say so with the "
                        "rows and write no marker. Box rules as in NOTES.md: every device command under the lock, at "
                        "most 600 s a run, no reset, no sudo, no chip write."}]})
    write(run + "/result.json", res)


if __name__ == "__main__":
    main()
