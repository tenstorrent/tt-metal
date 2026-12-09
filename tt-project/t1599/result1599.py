"""t1599: writes the hand-off of the f302 lane task, for open1599.sh (no model needed).

result1599.py waiting <out> <sulphur's task states> <late epoch> <last note id read>
result1599.py done    <out> <sulphur's task states> <id of sulphur's free note> <the gate's line> <READY sha>
"""
import json
import os
import sys
import time

mode, out, states = sys.argv[1:4]
T = "/home/smarton/fasth3/tt-metal/tt-project/t1599"
D = "/home/smarton/fasth3/data/t1599"
os.environ["TZ"] = "America/Toronto"
time.tzset()
now = time.strftime("%H:%M EST %m-%d")

proof = (
    "The proof clip ran on f302 (om-f3-gbh02) as its broker's job 704, preemptable, 570 s budget, on the chips "
    "03:45:59-03:50:18 EST 12-09, exit 0: Flash 10 s first + last, seed 44, is byte-equal with its blx04 twin job 366 "
    "(latent, frames, audio and noise sha256 all equal). Seconds: f302 call 15.23 s at 1-minute host load 5.2, blx04 twin "
    "17.186 s at load 44.8. "
    "reconcile: per-step x steps + stages = whole clip, residue named. f302: 6 forwards x 2.205 s = 13.23 s + denoise "
    "set-up 0.04 s = denoise 13.27 s; + encoder 0.40 s + VAE decode 1.28 s + the rest of the call (prepare, export; "
    "unsplit residue) 0.28 s = 15.23 s. blx04 job 366: 6 x 2.234 s = 13.40 s + set-up 0.59 s = 13.99 s; + encoder 1.45 s "
    "+ VAE 1.43 s + rest 0.32 s = 17.186 s (0.004 s rounding). "
    "gap: the proof clip's seconds beside its blx04 twin: 15.23 s against 17.186 s; the Flash 10 s first + last clip "
    "stands at 15.13 s against the 8.0 s target; no cut is measured here. "
)
gate = (
    "The gate on the box (bin/submit1599.sh, staged 05:38 EST 12-09) sends nothing unless all hold: no HOLD time, "
    "sulphur's ltx-idle-check exits 0, the serving edge's /health says device_ready and worker_up true (sulphur's note "
    "d5b42ce215252d3b: its idle check reads idle while its worker starts or loads, until its fix, task 9969, is live), "
    "and the broker shows nothing queued and nothing running but sulphur's own preemptable worker. Jobs are preemptable, "
    "at most 600 s, one at a time, never 1200. "
)
ret = "Note with the answer: sulphur's reply d701e0fcf83afa85 to our note d65a4004a705ef5f; machine change id 8516. "
r = {
    "no_push": "lane set-up, scripts and notes only",
    "artifacts": [
        T + "/NOTES.md", T + "/open1599.sh", T + "/send1599.sh", T + "/submit1599.sh", T + "/READY.tmpl",
        D + "/ROWS.txt", "om-f3-gbh02:/mnt/sulphur/fasth3/out/flashon-f302/",
    ],
    "metrics": {
        "bytes_equal": True,
        "f302_call_s": 15.23, "f302_forward_s": 2.205, "f302_denoise_s": 13.27, "f302_encoder_s": 0.40,
        "f302_vae_s": 1.28, "f302_rest_s": 0.28, "f302_load1": 5.2,
        "blx04_call_s": 17.186, "blx04_forward_s": 2.234, "blx04_denoise_s": 13.99, "blx04_encoder_s": 1.45,
        "blx04_vae_s": 1.43, "blx04_rest_s": 0.32, "blx04_load1": 44.8,
        "machine_change_id": 8516, "sulphur_tasks": states,
    },
    "tried": [
        {"title": "stay-off gate in the submit wrapper (HOLD file with an epoch)", "outcome": "kept",
         "result": "check reads BUSY (exit 75) until the lane is opened"},
        {"title": "worker-ready gate (/health device_ready and worker_up) beside sulphur's idle check", "outcome": "kept",
         "result": "7 cases on a stub: true/true passes, false, missing, not JSON and no answer are BUSY (exit 75)"},
        {"title": "task #1598's stop path ported into job1599.sh (stop file, SIGTERM at 4 s, stack dump at 8 s, no SIGKILL, no timeout(1))",
         "outcome": "kept",
         "result": "stoptest1599.sh, stub driver, no device: 3 of 3 cases end with the driver's own close, exit 0; staged on the box only by open1599.sh open, after the STOPPATH line"},
    ],
    "followups": [],
}
if mode == "waiting":
    late, seen = sys.argv[4:6]
    late_s = time.strftime("%H:%M EST %m-%d", time.localtime(int(late)))
    r.update({
        "status": "waiting",
        "summary": (
            "cells: allowed done, exception present, note answered, setup done, wrapper done, proof-clip done, ready "
            "held (the text is finished; it is issued by one command once sulphur says f302 is free). "
            "conclusion: what holds the lane: two things. (1) The serving project sulphur has not said f302 is free: it "
            "asked for no FastH3 job before that note, even if the idle check reads idle in a gap (its notes "
            "89873ce2fd76d25b, 8f87da30dff21360, d5b42ce215252d3b). Its newest notes, read 06:28 EST 12-09 (b72fb8c1f33e17a6, "
            "7972095bbe1be582), free f202 only and say f302 still gets one more update, about 07:30-08:30 EST; its Flash "
            "proof on f302 (task 9870) has not run. Its tasks at " + now + ": " + states + ". "
            "(2) After job 526 on f202 no job goes out before task #1598's stop path is proven on a box of ours (task #1639, "
            "note line `STOPPATH: ok <commit>`). Our job body now carries that stop path (the stop goes to the driver as a "
            "stop file, SIGTERM after 4 s, a stack dump at 8 s, never SIGKILL, no timeout(1) around the driver); "
            "stoptest1599.sh ran it against a stub driver here with no device: the broker's SIGTERM, a driver deaf for "
            "12 s and a busy hold check all ended with the driver's own close and exit 0. It is not staged on the box "
            "yet: `open1599.sh open` stages it with the proven driver before it issues READY and refuses without the "
            "STOPPATH line. Who was asked: sulphur; no new note was sent in this run. "
            "READY line: not issued. On the box READY.held holds the text; the lane's HOLD file shuts the gate until "
            "06:00 EST 12-10 or the opening step; nothing of ours is in f302's broker or runs there; no job was sent and "
            "the box was not touched in this run. "
            + proof + gate + ret
        ),
        "waiting_for": "sulphur's note that f302 is free (after its update of f302 and its task 9870) and task #1639's STOPPATH line",
        "retry_after_s": 1800,
        "retry_when": T + "/open1599.sh probe",
        "wake_tier": "light",
        "wait_kind": "external",
        "eta": "2026-12-09T08:30:00-05:00",
        "eta_basis": "sulphur's note b72fb8c1f33e17a6: f302's update 'about 07:30-08:30 EST', its Flash proof after it "
                     "(conservative 10:30 EST); task #1639 runs now; the probe also passes at " + late_s,
        "next_step": (
            "Read sulphur's notes newer than message " + seen + ": `tt-project/harness/bin/ttp said --notes --days 1 -n 8 "
            "f302`. If one says f302 is free for FastH3: `tt-project/t1599/open1599.sh open <that note's id>` (it checks "
            "the STOPPATH line, stages the fixed job body and driver, issues READY, files the receipts and writes the "
            "done hand-off). If none does, or open exits 4 (no STOPPATH line yet) or 3 (staging; the box busy): "
            "`tt-project/t1599/open1599.sh rewait <id of the newest note read> 120` (progress on o634 and o639 and the "
            "waiting hand-off). Open exits 5: job1598.sh changed after the port; rewait 30 and set wake_tier standard. "
            "Send no job and no note to sulphur."
        ),
    })
else:
    note, line, sha = sys.argv[4:7]
    r["artifacts"] += ["om-f3-gbh02:/mnt/sulphur/fasth3/READY", "/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-lanes.txt"]
    r["metrics"]["ready_sha256_16"] = sha
    r.update({
        "status": "done",
        "outcome": "kept",
        "summary": (
            "cells: allowed done, exception present, note answered, setup done, wrapper done, proof-clip done, ready done. "
            "conclusion: READY: f302 /mnt/sulphur/fasth3/READY, proof clip bytes equal to its blx04 twin: yes. Issued "
            + now + " after sulphur's note " + note + " that f302 is free (its tasks: " + states + "). "
            "The gate's live read right after: " + line + ". "
            "One device job from blx04: `tt-project/t1599/send1599.sh submit <tag> <budget s, 150..570> <label> [<file>]` "
            "(exit 75 = busy, nothing sent); the lane's line is in tt-project/harness/bin/fasth3-lanes.txt. "
            + proof + gate + ret
        ),
    })
json.dump(r, open(out + ".tmp", "w"), indent=1)
os.replace(out + ".tmp", out)
print("result", r["status"], len(r["summary"]), out)
