# Builds run 7885's result.json for task 1965.  python3 mkresult.py landed <sha12> '<GATE json>' | waiting | nopush '<why>' '<GATE json or {}>'
import json, os, sys

RUN = "/home/smarton/fasth3/tt-metal/tt-project/state/runs/7885"  # the run that made the evidence files
OUT = os.environ["TTP_RUN_DIR"]  # the run that hands off
mode = sys.argv[1]
C = "https://github.com/tenstorrent/tt-metal/commit/"
SHEET = "/home/smarton/fasth3/private/lcm-device-step-1965/"

table = """| ErosMax plain fast first + last, 10 s, 1344x768 (3 small + upscale + 2 full) | switch off | switch on | saved |
|---|---|---|---|
| denoise section | 6.661 s | 6.386 s | 0.275 s |
| step 1 (small) | 0.858 | 0.759 | 0.099 |
| step 2 (small) | 0.755 | 0.667 | 0.088 |
| step 3 (small, last of its stage) | 0.670 | 0.656 | 0.014 |
| step 4 (upscale + set-up + first full forward) | 2.455 | 2.381 | 0.074 |
| step 5 (full, last) | 1.932 | 1.909 | 0.023 |
| text encode / picture encode / audio | 0.48 / 0.18 / 0.06 | 0.44 / 0.17 / 0.07 | |
| decode | 1.22 | 1.24 | |
| whole clip | 8.622 s | 8.320 s | 0.302 s |
| 1-minute host load, chip clock | 42-47, 1350 MHz | 46-50, 1350 MHz | |"""

quality = f"""Quality on same-noise pairs, seeds 42 / 43 / 44 (sheets: `{SHEET}`, `sheet-s42.png` to `sheet-s44.png`, off left, on right, with the six clips, the worst frames, `bg/` and `vb/`):
- VBench, means of the 3 seeds (subject / background / imaging): off 0.9723 / 0.9759 / 0.7215, on 0.9723 / 0.9769 / 0.7243. Not worse. The largest drop on one seed is 0.0010 (background, seed 43), against 0.0025 between off's own seeds.
- Look: the worst frame of each pair viewed side by side: same scene and background, no tile seams, no artifacts with the switch on. Hands and expression differ in the middle of the clip: another take of the same motion.
- Background stability: swim 0.158 / 0.149 / 0.167 off against 0.158 / 0.148 / 0.158 on; ratio 1.02 / 1.09 / 0.94, the line is 1.116 (twice off's seed-to-seed spread of 0.058): inside. Static share 0.70 / 0.66 / 0.69 against 0.71 / 0.68 / 0.70. Not swimming. The cameras stand still in these clips (0.04 px a frame), so by the rule they are not camera-motion pairs; the rows are given anyway.
- First pass: PCC 0.994 / 0.998 / 0.998; PSNR over all frames 31.3 / 35.4 / 33.4 dB (lowest frame 24.4 / 28.6 / 22.7 dB); 46-47 dB at the first and last frame. Audio cosine 0.15 / 0.75 / 0.75: the 0.15 on seed 42 is a first-pass miss, reported, not a drop. The sound's own quality is alike in both arms: rms 0.100 / 0.125 / 0.111 off against 0.099 / 0.121 / 0.109 on, silent windows of 100: 30 / 38 / 42 against 28 / 38 / 42, no clipping worth a row."""

reconcile = """Reconcile (off minus on): forwards 0.200 s (3 x 0.711 + 2 x 1.932 against 3 x 0.666 + 2 x 1.907) + stage set-up 0.087 s = 0.287 s in the parts the switch changes; the one read-back after the last step takes 0.012 s back: 0.275 s. Residue to the clip's 0.302 s: text encode 0.044 s (the switch does not touch it: host noise at load 42-50), every other part under 0.02 s.
ab-check: task #1954's profile put the host LCM step without its noise draw at 0.294 s a clip (latent uploads 0.182 + velocity read-back and the fp32 step 0.112); the A/B measures 0.275 s: they agree (`fasth3-reconcile bucket` passes). The noise draw (0.029-0.045 s a clip in task #1954's job) stays on the host, beside the forward. No profiler ran here.
Gap: 8.32 s a clip with the switch on at host load 46-50 (job a1) and 8.22 s at load 26-29 (job a2), against the 8.0 s target: 0.32 s and 0.22 s left (4.62 s and 4.52 s to the older 3.7 s line). From the quiet-host base (8.45 s after cut A, less task #1962's 0.10 s, less 0.275 s) about 8.08 s: about 0.08 s left. That is an estimate, not a measured clip."""

left = """What is left to 8.0 s after this cut and task #1962's (from task #1954's profile and this job's table):
- Forwards: 5.80 s of device time (3 x 0.67 + 2 x 1.91). No host cut on record; each 1 % is 0.058 s.
- Decode: 1.19-1.24 s, device-bound (dispatch 0.52 s, 0.58 s waiting on the read-back). No host cut of 0.1 s on record: estimate 0 to 0.1 s.
- Encodes: 0.53 s (text 0.35 s, picture 0.28 s fresh or 0.04 s kept). A kept text encode for a repeated prompt: up to 0.3 s on repeats, 0 on a new prompt. The picture encode's read-back: about 0.08 s.
- Stage hand-over (set-up 0.57 s, of it the learned upscale 0.29-0.39 s, closed by task #1355): keeping the latents on the device from the small stage through the upscale: estimate 0.05 to 0.1 s."""

followups = [
    {
        "title": "ErosMax plain fast first + last 10 s: MINIMAX_H3_LCM_DEVICE_STEP on by default for this cell (0.275 s a clip measured, pairs passed)",
        "kind": "code",
        "spec": "Default-on change named by task 1965. Cell: ErosMax plain fast first + last, 10 s, 1344x768, 3 small forwards + learned upscale + 2 full forwards, LCM sampler, untraced. Setting: MINIMAX_H3_LCM_DEVICE_STEP=1 (the switch is on ltx-rt, off by default). Off switch: MINIMAX_H3_LCM_DEVICE_STEP unset or 0. Two ways: (1) the coordinator hands sulphur the key for this cell's process, which also turns it on for every other untraced LCM job of that process, so only after those cells passed; or (2) a per-cell entry in models/tt_dit/pipelines/minimax_h3/policy.py (weights digest, job kind, forwards) that turns it on for this cell alone, with =0 as the off switch and one CPU test, plus one blx04 A/B on the exact head (task 1965's kit: tt-project/t1965/ on branch ttp/t1965-erosmax-plain-fast-first-last-10-s-the-l). Evidence: task 1965 job a1, 6 timed clips an arm: denoise 6.661 -> 6.386 s; VBench not worse, look and background rows pass (sheets in /home/smarton/fasth3/private/lcm-device-step-1965/). When it is on by default, record the gap row: bin/fasth3-gap-row beyond-list <the row's value then + 0.275> <commit> <task> (0.405 with today's 0.13 of tasks 1954 and 1962; the script overwrites the row, it does not add). gap: clip time against 8.0 s (message id 3131): 8.32 s measured at host load 46-50, about 8.08 s on the quiet-host base.",
    },
    {
        "title": "MINIMAX_H3_LCM_DEVICE_STEP on the other LCM cells: same-noise pairs per cell before it is turned on there",
        "kind": "code",
        "spec": "The switch MINIMAX_H3_LCM_DEVICE_STEP=1 acts on every LCM job that runs untraced (SAMPLER_LCM_DEFAULT is empty, so that is every job serving sends with MINIMAX_H3_SAMPLER=lcm on a process that does not trace the denoise). Task 1965 judged only ErosMax plain fast first + last 10 s 1344x768 (3 + 2 forwards). The other cells it would touch, each needing its own A/B in one blx04 job (off and on, same noise, seeds 42-44) with VBench through fasth3-score, a side-by-side look and the background-stability row before it is on there: the voice forms (audio reference; also the audio's own quality, since the audio latents are stepped on the device too), and only after the live bug of order o954 (voice clips with first + last pictures lose the voice; tasks 1946, 1947, 1952, 1959, 1964, 1966) is fixed, with the speaker-similarity row beside the pairs, stream clips at 4 steps (first + last, chained), Mystic (8 forwards and the two-pass 8 + 3 recipe), ErosMax two-pass 8 + 3, ErosMax start-picture and text jobs with LCM, portrait and square. Expected saving: about 0.09 s per non-last LCM step at the small size, 0.07 s at the full size. Kit: tt-project/t1965/ (run1965.sh, drive1965.py, pairs1965.py, gate1965.py) on branch ttp/t1965-erosmax-plain-fast-first-last-10-s-the-l. verdict: VBench not worse than off plus the look; background: a cell that swims does not land.",
    },
    {
        "title": "ErosMax plain fast first + last 10 s: keep the latents on the device from the small stage through the learned upscale (estimate 0.05-0.1 s)",
        "kind": "code",
        "spec": "Left to 8.0 s after task 1965 and task 1962. With MINIMAX_H3_LCM_DEVICE_STEP=1 the small stage reads its latents back once after its last step (0.012 s), the learned upscale and the noise for the full stage then go through the host and are uploaded again (set-up 0.57 s a clip in task 1965's on arm, of it the learned upscale 0.29-0.39 s, which task 1355 closed, and about 0.1 s of uploads a stage). Candidate: hand the latents from the small stage to the upscaler and on to the full stage on the device. Estimate 0.05 to 0.1 s a clip, from the set-up rows, not measured. First step: split the set-up of step 4 from one blx04 job's logs; under 0.05 s reachable: stop and report. Behind the same switch, off by default; same-noise pairs as in task 1965.",
    },
    {
        "title": "ErosMax plain fast first + last 10 s: the encodes (0.53 s): kept text encode for a repeated prompt, picture encode read-back",
        "kind": "code",
        "spec": "Left to 8.0 s after task 1965 and task 1962. Task 1954's profile: text encode 0.351 s (0.44-0.48 s in task 1965's job at host load 42-50), picture encode 0.279 s fresh (0.078 s of it the read-back) and 0.04 s when kept. Candidates with estimates: (1) keep the text encode of a repeated prompt, as the picture encode is kept: up to 0.3 s on a repeat, 0 on a new prompt: first check from serving's request log how often a prompt repeats within a stream; (2) leave the encoded picture latents on the device: about 0.08 s on a fresh picture. Each byte-identical, so the check is the clip's sha against ltx-rt in one blx04 A/B job.",
    },
    {
        "title": "ErosMax plain fast first + last 10 s: forwards 5.80 s and decode 1.19-1.24 s are device time: no host cut on record",
        "kind": "work",
        "spec": "Left to 8.0 s after task 1965 and task 1962, for the ranking, not a ready change. Forwards: 5.80 s a clip with the switch on (3 x 0.67 s small + 2 x 1.91 s full); each 1 % is 0.058 s; no host part is left in them beyond the noise draw (0.03-0.045 s, already drawn beside the forward). Decode: 1.19-1.24 s, device-bound in task 1954's profile (dispatch 0.52 s, joining 0.01 s, 0.58 s waiting on the read-back threads); estimate 0 to 0.1 s from the host side. On the quiet-host base the clip stands at about 8.08 s with the switch on, so 0.08 s is left to 8.0 s: the encodes follow-up or the stage hand-over follow-up would cover it; start a device-time task here only if those do not.",
    },
    {
        "title": "harness: add task 1965 as an owner of gap row beyond-list",
        "kind": "harness",
        "spec": "In tt-project/harness/bin/fasth3-rows-owners.json add 1965 to the owners of row beyond-list (now [925]; task 1962 wrote 0.13 s there, its own saving plus task 1954's). Task 1965 wrote no gap row: its switch is off by default, so served clips do not have its 0.275 s yet; the default-on follow-up records it (0.405 with today's 0.13).",
    },
]

tried = [
    {
        "title": "LCM step on the device for untraced LCM jobs (MINIMAX_H3_LCM_DEVICE_STEP=1)",
        "outcome": "kept",
        "result": "0.275 s a clip saved on ErosMax plain fast first + last 10 s (denoise 6.661 -> 6.386 s); off is byte-identical",
    },
    {
        "title": "gap row beyond-list for this saving",
        "outcome": "shelved",
        "result": "not written: the switch is off by default; the default-on follow-up records 0.405",
    },
]

metrics = {
    "saved_s_a_clip": 0.275,
    "denoise_off_s": 6.661,
    "denoise_on_s": 6.386,
    "clip_off_s": 8.622,
    "clip_on_s": 8.320,
    "host_load1": "42-50",
    "chip_clock_mhz": 1350,
    "added_lines": 52,
    "vbench_off_mean": [0.9723, 0.9759, 0.7215],
    "vbench_on_mean": [0.9723, 0.9769, 0.7243],
    "bg_ratio_own": [1.022, 1.085, 0.939],
    "audio_cosine": [0.147, 0.750, 0.746],
}

artifacts = [
    SHEET,
    RUN + "/ponytail.json",
    RUN + "/checks.log",
    "/home/smarton/fasth3/data/t1965/out/a1-1/rows.jsonl",
    "branch ttp/t1965-erosmax-plain-fast-first-last-10-s-the-l (NOTES.md, tt-project/t1965/)",
]

gaps = [
    "No link form for a task was given: tasks are written as `task #N`.",
    "The gap-row rule does not say what a saving behind an off-by-default switch records; I wrote none and left it to the default-on follow-up.",
    "`ttp checks --tests` could not route the single new scheduler test; the full `ttp checks --target origin/ltx-rt` ran it.",
    "The spec has the hand-off add this task to bin/fasth3-rows-owners.json; that file is in the harness repository, which a code worker does not edit: handed on as a harness follow-up.",
]

reuse = "Reused: the Euler device-step pattern, `_pad_host_rows`, `from_torch` and `lcm_noise` in the pipeline; task #1962's A/B kit and staged tree; bgstab.py; fasth3-score; task #1954's land script."

out = {"artifacts": artifacts, "metrics": metrics, "tried": tried, "context_gaps": gaps, "followups": followups}

if mode == "landed":
    sha, gate = sys.argv[2], json.loads(sys.argv[3])
    a2 = (
        f"Device test on the exact head (job a2, blx04): all {gate['clips'][1]} clips carry the bytes of job a1's clips, "
        f"all {gate['on_clips']} switch-on clips were stepped on the device, denoise {gate['off']['denoise_s']} -> {gate['on']['denoise_s']} s "
        f"({gate['saved_s']} s saved, clip 8.53 -> 8.22 s, host load {min(gate['off']['load1'][0], gate['on']['load1'][0])}-{max(gate['off']['load1'][1], gate['on']['load1'][1])}, chip clock {gate['on']['aiclk'][0]} MHz)."
    )
    metrics["a2_saved_s"] = gate["saved_s"]
    metrics["a2_denoise_off_on_s"] = [gate["off"]["denoise_s"], gate["on"]["denoise_s"]]
    head = (
        f"**ErosMax plain fast first + last, 10 s: the LCM step on the device (task #1965)**\n\n"
        f"The switch `MINIMAX_H3_LCM_DEVICE_STEP=1` saves 0.275 s a clip (denoise 6.66 -> 6.39 s), its same-noise pairs pass, and it is on ltx-rt, off by default: [{sha}]({C}{sha}). "
        f"With the switch off the clips are byte-identical to before. Nothing is turned on in serving and nothing was sent to sulphur.\n\n"
    )
    land = (
        f"Landed: [{sha}]({C}{sha}), the switch alone in its commit (52 added lines), with a CPU test of the device step against the host step; checks and the ponytail review passed on that head. {a2}\n"
        f"No gap row yet: the switch is off by default, so served clips do not have the saving. The default-on follow-up records it (row beyond-list: the 0.13 s of tasks #1954 and #1962 + 0.275 = 0.405 s)."
    )
    nxt = "Follow-ups handed to the coordinator: turning the switch on for this cell (the coordinator does the hand-over to sulphur); pairs for the other LCM cells the switch touches (voice forms, stream clips at 4 steps, Mystic, the two-pass 8 + 3 recipes, start-picture and text jobs with LCM, portrait and square) before it is on there; the cuts below."
    out.update(
        {
            "status": "done",
            "outcome": "landed",
            "cells": {
                "cpu-test": "pass: the device-step arithmetic against the host step, in ttp checks on the land head",
                "ab-seconds": "0.275 s a clip saved (job a1, denoise 6.661 -> 6.386 s); 0.271 s on the exact head (job a2)",
                "pairs-s42": "pass: VBench not worse, look clean; PCC 0.994, export PSNR 31.3 dB, audio cosine 0.147 (first-pass miss, reported)",
                "pairs-s43": "pass: VBench not worse (largest drop 0.0010, background), look clean; PCC 0.998, export PSNR 35.4 dB, audio cosine 0.750",
                "pairs-s44": "pass: VBench not worse, look clean; PCC 0.998, export PSNR 33.4 dB, audio cosine 0.746",
                "background": "inside: ratio 1.022 / 1.085 / 0.939 against the 1.116 line, static cameras",
                "landing": f"landed {sha} on ltx-rt, switch off by default",
            },
            "no_push": f"the code reached ltx-rt through this task's own ttp push from the land branch ttp/t1965-land: {sha}; the task branch holds only notes and kit above it",
            "summary": (
                f"Landed {sha} on ltx-rt: MINIMAX_H3_LCM_DEVICE_STEP=1 (off by default) steps an untraced LCM job on the device; off is byte-identical (all off clips carry task 1962's shas). "
                f"blx04 job a1 (6 timed clips an arm, seeds 42-44, load 42-50, 1350 MHz): denoise 6.661 -> 6.386 s, 0.275 s a clip saved, clip 8.622 -> 8.320 s; job a2 on the exact head: {gate['saved_s']} s saved, clips byte-equal to a1's. "
                "Same-noise pairs pass: VBench not worse (0.9723/0.9759/0.7215 -> 0.9723/0.9769/0.7243), look clean, background ratio 1.02/1.09/0.94 inside the 1.116 line; audio cosine 0.15 on seed 42 is a first-pass miss, reported. "
                "Gap: 8.32 s at load 46-50 and 8.22 s at load 26-29 against 8.0 s; about 8.08 s on the quiet-host base (estimate). No gap row written (switch off by default). Coordinator update on order o954 (voice clips with first + last lose the voice): nothing changed for it here: the switch is off by default and off is byte-identical, so it is not in the served voice path; the voice forms are put behind that fix in the other-cells follow-up. The chat message was not sent by ttp notify: it is the `message` field. Nothing sent to sulphur. "
                + reuse
                + "\nwhy this size: the code change is 52 added lines (3 files, the switch and its CPU test) and is already on ltx-rt as "
                + f"{sha}; the 1096 lines the check counts are this task's device-job drivers and hand-off kit under tt-project/t1965/ "
                "(the A/B driver 407, the copy of fasth3_ab.py 196, the hand-off builder 193, the pairs, gate, chain and submit scripts), "
                "which stay on the task branch, never go to ltx-rt (no_push) and hold no code to split off."
            ),
            "message": head
            + "Seconds (blx04 broker job, 05:37-05:42 PST, both arms in one job, same noise, 6 timed clips an arm):\n\n"
            + table
            + "\n\n"
            + reconcile
            + "\n\n"
            + quality
            + "\n\n"
            + land
            + "\n\n"
            + left
            + "\n\n"
            + nxt,
            "self_check": "cells: cpu-test pass (ttp checks on the land head); ab-seconds 0.275 s (job a1) and job a2 on the exact head; pairs-s42/43/44 pass (VBench, look), audio cosine miss on s42 reported; background inside; landing done with the switch off by default. Stop condition not met (saving over 0.1 s, pairs pass).",
        }
    )
elif mode == "waiting":
    out.update(
        {
            "status": "waiting",
            "waiting_for": "the ttp push of d2770f22abba to ltx-rt (its checks), started detached in run 7885 as t1965-land",
            "retry_after_s": 600,
            "wake_tier": "light",
            "retry_when": "/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7885/t1965-land.rc",
            "next_step": 'read /home/smarton/fasth3/tt-metal/tt-project/state/runs/7885/t1965-land.rc and the tail of /home/smarton/fasth3/data/t1965/land.log; `land: landed <sha>` there: in the worktree run `python3 tt-project/t1965/mkresult.py landed <sha12> "$(cat tt-project/t1965/gate-a2.json)"` (it writes the final hand-off to the waking run\'s folder), then remove worktree t1965-land and branch ttp/t1965-land; push failed: quote its first error line and last 20 lines, and hand the land head to the review instead (`mkresult.py` has no mode for that: status done without no_push, the numbers as they are)',
            "summary": (
                "All cells but the landing are done; the landing runs: ttp push of d2770f22abba (52 added lines, switch off by default) from the land worktree, detached as t1965-land; its script writes the `landed:` note. ttp checks and the ponytail lane passed on that head. "
                "blx04 job a1: denoise 6.661 -> 6.386 s, 0.275 s a clip saved, off byte-identical to ltx-rt. Job a2 on the exact head: 0.271 s saved (6.638 -> 6.367 s), all 17 clips byte-equal to job a1's, all 8 switch-on clips stepped on the device, clip 8.53 -> 8.22 s at load 23-31. "
                "Pairs pass: VBench 0.9723/0.9759/0.7215 -> 0.9723/0.9769/0.7243, look clean, background inside the line; audio cosine 0.15 on seed 42 is a first-pass miss. "
                "Order o954 (the voice bug) changes nothing here: the switch is off by default and off is byte-identical. tt-project/t1965/mkresult.py builds the final hand-off with the chat message; NOTES.md has every number."
            ),
        }
    )
json.dump(out, open(OUT + "/result.json", "w"), indent=1)
print(mode, len(out.get("message", "")), "chars message;", len(json.dumps(out)), "bytes")
