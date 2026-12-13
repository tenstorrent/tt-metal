#!/usr/bin/env python3
"""Task 1717, after the tip job's chain ended (chaintip1717.sh wrote chain-tip.done).

PASS (chain exit 0 and a VERDICT_TIP PASS line for the landed commit in the verdict and in the tipjobs file):
move the serve line, send the landing note to the serving project, write the done hand-off to $TTP_RESULT, exit 0.
Anything else: print the rows and exit 1, so the task wakes with them; the serve line stays.
Safe to run twice: markers in onpass/. ONPASS_DRY=1 writes nothing outside onpass/ and sends nothing.
"""
import datetime, json, os, pathlib, re, subprocess, sys

os.environ["TZ"] = "America/Los_Angeles"
import time

time.tzset()

SHA = "a03c58046a9251c7cee886445dae86053f7c009f"
PREV = "2e1ce1686eb7740911f61719f9914b2e8bbc73e0"
ROOT = "/home/smarton/fasth3/tt-metal"
TTP = ROOT + "/tt-project/harness/bin/ttp"
Q = pathlib.Path("/home/smarton/fasth3/data/t1717")
M = Q / "onpass"
DRY = os.environ.get("ONPASS_DRY") == "1"
DONE = pathlib.Path(os.environ.get("ONPASS_DONE", Q / "chain-tip.done"))
VERDICT = pathlib.Path(os.environ.get("ONPASS_VERDICT", Q / "tip-verdict.txt"))
TIPMD = pathlib.Path(os.environ.get("ONPASS_TIPMD", f"/home/smarton/fasth3/data/tipjobs/{SHA}.md"))
OUT = pathlib.Path(os.environ.get("ONPASS_OUT", Q / "out/last/tip"))
TREE = os.environ.get("ONPASS_TREE", SHA[:12])
SERVE = pathlib.Path("/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt")
COMMIT_URL = f"https://github.com/tenstorrent/tt-metal/commit/{SHA}"
REPLY_TO = "c60b7afbd03d319a"  # the serving project's answer to our note 2adf67caf4f5df03 (update of 20:42 PST)
M.mkdir(exist_ok=True)


def tail(p, n):
    try:
        return pathlib.Path(p).read_text(errors="replace").splitlines()[-n:]
    except OSError as e:
        return [f"(cannot read {p}: {e})"]


def back(why):
    print(f"ONPASS1717 not passed: {why}")
    print(f"chain-tip.done: {' '.join(tail(DONE, 1))}")
    print("tip-verdict.txt, last lines:")
    for l in tail(VERDICT, 25):
        print("  " + l[:300])
    print("chain.log, last lines:")
    for l in tail(Q / "chain.log", 6):
        print("  " + l[:300])
    print("The serve line was not moved by this script and no note names the commit.")
    sys.exit(1)


# 1. the verdict
if not DONE.exists():
    back("the tip chain has not ended (no chain-tip.done)")
if DONE.read_text().strip() != "0":
    back("the tip chain ended with " + DONE.read_text().strip())
want = f"VERDICT_TIP PASS {SHA[:12]}"
vline = [l for l in tail(VERDICT, 400) if l.startswith("VERDICT_TIP")]
if not vline or not vline[-1].startswith(want):
    back("no VERDICT_TIP PASS line in tip-verdict.txt")
if not any(l.startswith(want) for l in tail(TIPMD, 400)):
    back(f"no VERDICT_TIP PASS line in {TIPMD}")
vline = vline[-1]

# 2. the tip job's rows
rows = [json.loads(l) for l in (OUT / "results.jsonl").read_text().splitlines() if l.strip()]
if any(not str(r.get("tree", TREE)).startswith(TREE) for r in rows):
    back(f"{OUT}/results.jsonl has rows of another tree than {TREE}")
job = str(rows[0].get("job", "?"))
load = next((r for r in rows if r.get("event") == "model_load"), {})
warm = next((r for r in rows if r.get("event") == "warm_rungs"), {})
clip = {}
for r in rows:
    if "total_s" in r and r.get("name") in ("anc-s42", "a5-s42"):
        clip.setdefault(r["name"], r["total_s"])
if set(clip) != {"anc-s42", "a5-s42"} or "s" not in warm or "create_s" not in load:
    back(f"{OUT}/results.jsonl lacks the two first requests, the warm-up row or the load row")
anc, a5, w, c = clip["anc-s42"], clip["a5-s42"], warm["s"], load["create_s"]
dev_s = int(round(c + w + sum(r["total_s"] for r in rows if "total_s" in r)))

# 3. the serve line
first, *rest = SERVE.read_text().split("\n")
m = re.match(r"serve: ([0-9a-f]{40})\s+# (.*)$", first)
if not m:
    back("line 1 of the serve file is not a serve line")
cur = m.group(1)
mark = M / "serve.moved"
if cur == SHA:
    when = mark.read_text().strip() if mark.exists() else "an earlier step"
    serve_txt = f"{when} (line 1 of LTX-RT-SERVE.txt)"
elif cur == PREV:
    now = datetime.datetime.now()
    when = now.strftime("%H:%M PST %m-%d")
    old = m.group(2).split(" Before it, ")[0]
    line = (
        f"serve: {SHA}  # set {now.strftime('%Y-%m-%d %H:%M')} PST (task 1717: audio ref cut 3: "
        "warmup(rungs=..., rung_requests=...) binds a host's own padded lengths and, on a traced denoise, their traces "
        "at load and runs nothing else; device pair on the project host's galaxy, broker job 658, both arms in one job, "
        "base H3 + LightX2V ref2v 4 forwards, 10 s 1344x768, seed 42: the first request at the audio-ref padded length "
        "79872 costs 12.44 s after the call against 17.69 s before and 12.49-12.54 s warm (-0.05 s over warm, before "
        "+5.15 s), the first plain first+last clip of a worker 12.51 s against 36.34 s; 5 of 5 clips equal by bytes "
        "before and after; the call itself 37.4 s for two lengths at load with kernels already compiled; tip job "
        f"{job} on a tree and build of the landed commit: the call {w:.1f} s because that new build compiled its "
        f"kernels inside it (0 of 2306 cached), then first requests {anc:.2f} s and {a5:.2f} s, both equal by bytes with job 658, clean exit at "
        f"device close, dispatch kernel compiled from the tip's source, rows /home/smarton/fasth3/data/tipjobs/{SHA}.md; "
        "below it on the branch: b59f548ea540 (keep_audio_encoder, off by default, task 1709) and 7521c0d87053 "
        "(dispatch_s); to change on the serving side: call warmup(prompt, rungs=<every served padded length>, "
        "rung_requests=<a request per length>) after the ladder is set at load and after each model swap, then the "
        "audio-ref warm clip per cell can go; a new soundtrack still pays the audio encoder reload, 2.7-2.8 s, until "
        f"keep_audio_encoder is on). Before it, {PREV}: {old}"
    )
    if DRY:
        (M / "serve.dry").write_text(line + "\n")
    else:
        for s in "defghijk":
            bak = pathlib.Path(f"{SERVE}.bak-1212{s}")
            if not bak.exists():
                bak.write_text(SERVE.read_text())
                break
        tmp = pathlib.Path(f"{SERVE}.tmp1717")
        tmp.write_text("\n".join([line] + rest))
        os.replace(tmp, SERVE)
        mark.write_text(when + "\n")
    serve_txt = when
else:
    anc_of = subprocess.run(["git", "-C", ROOT, "merge-base", "--is-ancestor", SHA, cur]).returncode
    if anc_of != 0:
        back(f"the serve line names {cur[:12]}, which is neither {PREV[:12]} nor a commit that holds {SHA[:12]}")
    serve_txt = f"an earlier move to {cur[:12]}, which holds it"

# 4. the note to the serving project
tip = (
    f"Tip job {job} on a tree and build of the landed commit: create {c:.1f} s; the call {w:.1f} s, because that new "
    "build compiled its kernels inside it (0 of 2306 cached; the first load on a new build pays this once, whichever "
    f"call runs first); then first plain first+last request {anc:.2f} s and first audio-ref request {a5:.2f} s, both "
    "equal by bytes with job 658's clips; clean exit at device close."
)
note = (Q / "job/sulphur-note.tmpl").read_text().replace("{SERVE}", serve_txt).replace("{TIP}", tip).strip()
if len(note) > 4000:
    back(f"the note to the serving project is {len(note)} characters")
sent = M / "sulphur.sent"
if DRY:
    (M / "sulphur.dry").write_text(note + "\n")
    note_out = "dry run 0000000000000000"
elif sent.exists():
    note_out = sent.read_text()
else:
    r = subprocess.run([TTP, "note", "--reply", REPLY_TO, note], capture_output=True, text=True, cwd=ROOT)
    note_out = (r.stdout + r.stderr).strip()
    if r.returncode != 0:
        print(note_out[-600:])
        back(f"ttp note --reply {REPLY_TO} exited {r.returncode}; the serve line is at {SHA[:12]} since {serve_txt}")
    sent.write_text(note_out + "\n")
h = [x for x in re.findall(r"\b[0-9a-f]{16}\b", note_out) if x != REPLY_TO]
note_id = h[0] if h else "see onpass/sulphur.sent"

# 5. progress lines (not needed for the hand-off; a refusal is ignored)
if not DRY and not (M / "progress.sent").exists():
    ev = (
        f"task 1717: tip job {job} on the landed commit a03c58046a92 passed (first requests {anc:.2f} s and {a5:.2f} s, "
        f"equal by bytes with job 658, clean device close); serve line moved {serve_txt}; note {note_id} to the serving "
        f"project names the warm-up call; rows /home/smarton/fasth3/data/tipjobs/{SHA}.md"
    )
    for cmd in (["obligation", "progress", "o671", ev], ["note", "landed and checked: " + ev]):
        try:
            subprocess.run([TTP] + cmd, capture_output=True, text=True, cwd=ROOT, timeout=120)
        except Exception as e:  # noqa: BLE001
            print(f"ttp {cmd[0]}: {e}")
    try:
        subprocess.run(
            [
                ROOT + "/tt-project/harness/bin/fasth3-box-hours",
                "add",
                "blx04",
                "1717",
                str(dev_s),
                f"tip job {job} on a03c58046a92: load, warmup(rungs) and the first requests, bytes against job 658",
            ],
            capture_output=True,
            text=True,
            cwd=ROOT,
            timeout=60,
        )
    except Exception as e:  # noqa: BLE001
        print(f"fasth3-box-hours: {e}")
    (M / "progress.sent").write_text(ev + "\n")

# 6. the hand-off
message = f"""Audio ref cut 3 is checked on the landed commit, and the serve line names it since {serve_txt}.

- **Commit:** [a03c58046a92]({COMMIT_URL}) on ltx-rt since 20:10 PST 12-12 (task #1717).
- **Check on that commit itself** (blx04 job {job}): first plain first+last clip {anc:.2f} s, first clip with an audio ref {a5:.2f} s, the same bytes as the pair's clips, clean exit when the device closed.
- **The pair's numbers** (blx04 job 658, before and after in one job): first request with an audio ref 17.69 s before, 12.44 s after; the same request warm 12.49 s; its first+last twin 12.51 s. First against warm went from +5.15 s to -0.05 s (target: within 1.0 s). All 5 clips are the same by bytes.
- **Cost:** the warm-up call takes 37.4 s once at load for two padded lengths when the build's kernels are already compiled. In the check on the landed commit it took {w:.1f} s, because that new build compiled its kernels inside the call (0 of 2306 were cached). A new build pays that compile once, in whichever call runs first.

**What serving must do.** The gain needs one call in sulphur's worker: `warmup(rungs=..., rung_requests=...)` after it sets its ladder at load and after each model swap. Then its warm clip at worker load and its audio-ref warm clip per cell can go. Until then served workers gain nothing from this commit. I answered sulphur's note with the call, the padded length of each served cell, the costs and its first-job time (first plain first+last request 36.34 s before, 12.51 s after) (note {note_id}). Not measured: the padded length of the ErosMax audio-ref cell (h3-10eros-max-r2v); sulphur reads it from its worker's log.

**The step-time jump with reference length** is padding, not the reference: the audio-ref request pads to 79872 rows against 77824 for its twin, 2.59 s against 2.54 s a forward, 0.2 s a clip. A finer padding step (1024 rows) gave no gain and failed flicker and background on seed 42, so I left it.

**Still open.**
- A new soundtrack of another length still costs 2.7 to 2.8 s more (15.30 s for the 8 s one): the audio encoder reload, cut 1 (task #1709). Its switch `keep_audio_encoder` is on ltx-rt but off by default.
- On a quad the reference request pads to 90368 rows, about 1.5 s a clip by task #1707's rate (estimated, not measured).

Rows: `/home/smarton/fasth3/data/t1717/ROWS-1717.md` and `/home/smarton/fasth3/data/tipjobs/{SHA}.md`."""


result = {
    "status": "done",
    "outcome": "landed",
    "no_push": "the code reached ltx-rt through this task's own ttp push from the land worktree as a03c58046a9251c7cee886445dae86053f7c009f; the task branch holds only notes and drivers",
    "summary": (
        "Cut 3 landed on ltx-rt as a03c58046a9251c7cee886445dae86053f7c009f at 20:10 PST 12-12 (warmup(rungs=..., "
        "rung_requests=...) binds a host's own padded lengths and their traces at load; review task #1727 pass, checks "
        "832 passed). Device pair blx04 job 658, both arms in one job: first request at the audio-ref padded length "
        "17.69 s -> 12.44 s against warm 12.49-12.54 s (+5.15 s -> -0.05 s over warm, target 1.0 s), first plain "
        "first+last clip 36.34 s -> 12.51 s, 5 of 5 clips equal by bytes (frames, sound, latents), the call 37.4 s for "
        "two lengths at load with kernels compiled. First forward at a new reference length: 6.9-8.6 s before (5.9 s "
        "as serving saw it) against 2.6-2.8 s warm; after, 2.82 s against 2.59 s steady (tip job). Steady forward "
        "2.59 s at 79872 rows against 2.54 s at 77824 (0.2 s a clip): the jump is the padded length, not the "
        "reference; a 1024-row step gave 0.00 s and failed flicker and background on seed 42, so it stays. "
        f"Tip job {job} on a tree and build of the landed commit passed: first requests {anc:.2f} s and {a5:.2f} s equal "
        f"by bytes with job 658, clean exit at device close, dispatch kernel compiled from the tip's source ({vline}); "
        f"its warm-up call took {w:.1f} s because the new build compiled its kernels inside it (JIT cache 0 of 2306). "
        f"After it the serve line moved to a03c58046a92 ({serve_txt}) and note {note_id} went to sulphur as the reply "
        f"to its note {REPLY_TO}, with the serve line, the tip job's rows, the warm-up call with the padded length of "
        "each served cell, the 37.4 s at load, the first plain first+last request 36.34 s -> 12.51 s and what is not "
        "covered. Served workers gain nothing until sulphur's worker makes the call (follow-up). Clip time: warm "
        "audio-ref 10 s clip 12.49 s on blx04 (LightX2V ref2v, 4 forwards), 8.8 s over the 3.7 s target; open cuts: "
        "audio encoder reload on a new soundtrack 2.7-2.8 s measured (cut 1, task #1709, keep_audio_encoder off by "
        "default), new-soundtrack encode 0.6-0.75 s (cut 4, tasks #1722 and #1725), quad padding to 90368 about 1.5 s "
        "a clip estimated. No row of fasth3-rows-owners.json is this task's, so no fasth3-gap-row. Progress filed on "
        "o671; its receipt is left to the order's last owner, since cuts 1 and 4 are still open. The steps after the "
        "tip job ran from job/onpass-tip.py in run 6791 (the 20:42 PST update changed the note to a reply)."
    ),
    "self_check": (
        "Checked: the landed test test_warmup_of_named_rungs_binds_them_all_then_captures_them_and_runs_nothing_else "
        "passes on the head and stops with a TypeError on the base (review run 6774); checks 832 passed on the push; "
        "the device pair ran both arms in one job on one box (job 658) and 5 of 5 clips are equal by frame, sound and "
        "latent hashes; the tip job ran a tree and build of the exact landed commit and its two clips equal job 658's; "
        "the first review's block (trace_audio set False on the rungs path) is fixed and asserted in the test. "
        "Not checked: no served worker has made the call yet, so the gain in serving is unproven; the padded length of "
        "the ErosMax audio-ref cell is not measured (old Eros stays dropped); only seed 42 and LightX2V ref2v ran on "
        "the device; a named length with no rung_requests entry runs the default request halved (follow-up); the "
        "37.4 s call time holds only with compiled kernels (359.6 s on the tip job's new build)."
    ),
    "message": message,
    "artifacts": [
        COMMIT_URL,
        "/home/smarton/fasth3/data/t1717/ROWS-1717.md",
        f"/home/smarton/fasth3/data/tipjobs/{SHA}.md",
        "/home/smarton/fasth3/data/t1717/c4-verdict.txt",
        "/home/smarton/fasth3/data/t1717/tip-verdict.txt",
        "/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt",
        "/home/smarton/fasth3/data/t1717/onpass/sulphur.sent",
    ],
    "metrics": {
        "landed": SHA,
        "first_audio_ref_request_s_before": 17.69,
        "first_audio_ref_request_s_after": 12.44,
        "warm_audio_ref_request_s": 12.49,
        "first_over_warm_s_before": 5.15,
        "first_over_warm_s_after": -0.05,
        "first_plain_clip_s_before": 36.34,
        "first_plain_clip_s_after": 12.51,
        "warmup_rungs_call_s": 37.4,
        "clips_equal_by_bytes": "5 of 5",
        "tip_job": job,
        "tip_first_plain_s": anc,
        "tip_first_audio_ref_s": a5,
        "tip_create_s": c,
        "tip_warmup_call_s": w,
        "sulphur_note": note_id,
        "gap_to_3_7_s": 8.8,
    },
    "tried": [
        {
            "title": "warmup(rungs=..., rung_requests=...): bind a host's own padded lengths and their traces at load",
            "outcome": "kept",
            "result": "first request at a new padded length -0.05 s against warm (before +5.15 s); landed a03c58046a92",
        },
        {
            "title": "rung 80896 on the reference ladder (a4e6f5094eea)",
            "outcome": "shelved",
            "result": "as served no audio-ref request lands on it (they pad to 79872); unpushed",
        },
        {
            "title": "a finer padding step, 1024 rows (78848 against 79872)",
            "outcome": "rejected",
            "result": "0.00 s mean gain on LightX2V, seed 42 fails flicker and background; ErosMax no gain (task #1712)",
        },
    ],
    "followups": [
        {
            "title": "Audio ref cut 3 on in serving: sulphur's worker makes the warmup(rungs=...) call, then one first-request row from a served worker",
            "spec": (
                f"Read sulphur's reply to note {note_id} (the landing note of task #1717, commit a03c58046a92). Once its "
                "worker calls pipeline.warmup(prompt, rungs=<every served padded length>, rung_requests=...) after it sets "
                "its ladder at load and after each model swap, read from a served worker's log the seconds of the first "
                "audio-ref request against a warm one (target: within 1.0 s) and file them on o671. No device job of ours. "
                "If its worker cannot name the padded lengths, say which call it needs instead."
            ),
        },
        {
            "title": "warmup(rungs=...): a named padded length with no entry in rung_requests raises a clear ValueError",
            "kind": "code",
            "spec": (
                "On ltx-rt (models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py, warmup, landed in a03c58046a92): a "
                "rung named in `rungs` with no entry in `rung_requests` now runs the default request halved until it "
                "fits (the open note of the second review of 347da6f53d63). Raise a ValueError that names the rung "
                "instead, with one CPU test. No device job."
            ),
        },
        {
            "title": "Audio ref on a quad: the reference request pads to 90368 rows on the tree's ladder (about 1.5 s a clip, estimated)",
            "spec": (
                "On the quad preset (4, 32) the tree's own ladder holds: plain first+last pads to 82688 and the reference "
                "path to 90368 rows, about 0.37 s a step and 1.5 s a clip by the rate of task #1707's stage table "
                "(/home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md); not measured. Ask sulphur whether quad "
                "serves audio ref with its dense ladder; if it serves the tree's ladder, measure the pair on a quad and "
                "add the rung or the dense ladder there. Order o671 (message id 5000)."
            ),
        },
    ],
    "context_gaps": [
        "The 19:25 PST tip-job order came after the landing was planned; the tip build's kernels compiled cold on blx04.",
        "The text of the serving project's note c60b7afbd03d319a was not in the spec, only the coordinator's summary of it.",
    ],
}
dst = os.environ.get("TTP_RESULT")
if DRY or not dst:
    dst = str(M / ("result.dry.json" if DRY else "result.json"))
tmp = dst + ".tmp1717"
pathlib.Path(tmp).write_text(json.dumps(result, indent=1) + "\n")
os.replace(tmp, dst)
print(f"ONPASS1717 PASS: serve line {serve_txt}; note {note_id}; hand-off written to {dst}")
