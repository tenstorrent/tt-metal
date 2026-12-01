# t1079 notes (render sweep of the model-call inputs never varied)

All times PST. Rule: /home/smarton/fasth3/private/fine-noise/settings-marks/RULE.txt as written (never changed here);
amendment 2 (method only: check sheets at full size, a clip marked until one window passes or two markings found none)
was appended to settings-marks/AMENDMENTS.txt at 22:17 PST 11-30, before any new clip was opened.

## Plan (posted as a note before the first submit)
Tree: origin/ltx-rt tip ad0eadcc6592 (copy in /home/smarton/fasth3/data/t1079/tree-ad0eadcc6592; test-only driver
drive_t1079.py wraps the pipeline, the tree copy is not edited and nothing is pushed).
Control: 10Eros-Max v1.0 Turbo (v1t), 8 forwards all dense, five exactness switches on, text job, hedgehog slow-camera
prompt (s4, case 4), seeds 42 and 43, 10 s, 1344x768. Each arm changes one input.

| input | arm | what changes | check in the driver |
| --- | --- | --- | --- |
| control | ctl | nothing | packed rows 73656, sigmas of shift 12, default noise sha |
| text handling | txtchat | the prompt inside the Qwen chat turn (278 tokens, not 270) | packed rows 73664 |
| text handling | txtpad | the prompt padded to 512 tokens with the pad token (pad rows reach the DiT) | packed rows 73898 |
| shift | shift6 | video shift 6 (audio stays 3) | sigma list = shifted(6) |
| shift | shift24 | video shift 24 | sigma list = shifted(24) |
| frame spacing | fs2 | video time positions x2 about the origin | every grid call scaled by 2 |
| frame spacing | fs05 | video time positions x0.5 | every grid call scaled by 0.5 |
| start noise | nzphilox | CUDA-style Philox 4x32-10 draw (assumption: equals torch cuda randn; no CUDA box checked it) | noise sha differs from default, std ~1 |
| start noise | nzaudio1st | same CPU generator, audio drawn before video | noise sha differs from default |
| base H3 | base | /home/smarton/models/minimax-h3 weights, 49 forwards (our pipeline's default: the card gives no count, an assumption), step cache off | no Sol schedule, 49 steps |

Not rendered for text handling (at most 2 values an input): attention mask, another hidden layer or layer mix, final
norm on, fp32 or quantised text encoder.

Jobs: turbo-sw 18 clips at about 31.5 s + 60 s load + 44 s warm-up a job: 2 jobs, about 16 box-minutes. base-sw 2 clips
at about 190 s (49 forwards x 3.6 s + decode): 1 or 2 jobs, about 9 box-minutes. Total 3-4 jobs, about 25 box-minutes
(limit 8 jobs, 100 box-minutes). 600 s jobs, preemptable, behind other tenants.

Risks: the base H3 converted cache (sulphur's, read only, dated 10-21) may not load at this commit; on-device AdaLN at
49 forwards and the text encoder at 512 tokens are untested. A failure is reported as 'not rendered' with its log lines.

## How to run
- `ttp detach chain1079 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1079/chain1079.sh ad0eadcc6592 chain1079`
- results: tt-project/t1079/chain1079.results; end: chain1079.done (exit code); clips: render-sweep/clips
  (<clip>.mp4 = x264 veryfast crf 17, <clip>.lossless.mp4 = qp 0); driver records:
  /home/smarton/fasth3/data/t1079/out/ad0eadcc6592-{turbo-sw,base-sw}/results.jsonl

## State at 22:50 PST 11-30 (run 3902) and the exact next step

- Chain `chain1079` runs detached (pid 714471, started 22:42 PST): `chain1079.results` (one PST line a label), `chain1079.log`,
  `chain1079.done` (its exit code, written when it ends). First job: turbo-sw.1 = blx04 job 821, submitted 22:42:37 PST behind
  another project's job 819 and sulphur's 820. It runs turbo-sw (18 clips, up to 3 jobs), then base-sw (2 clips, up to 3 jobs),
  and exports after every job (`export1079.py`: lossless + crf 17 into render-sweep/clips, raw frames deleted).
- Measuring is one round once the clips are on disk: `m1079.py` (wrapper over t1073's tools; its head lists the steps) and
  `LOOKS.md` (the four blind-look briefs, fixed before any sweep clip was opened, and the order of steps).
  Already read: tex_ratio of Chili's own files (render-sweep/tex.jsonl: cals4 s42 0.447, slo s42 0.447, slo s43 0.433).
- Next step when the chain has ended (or turbo-sw has and base-sw is stuck in the queue):
  1. `cat chain1079.results`; per out dir check `results.jsonl` (arm applied: packed rows, sigma list, positions, noise hash),
     `failed-*.txt`, `exported`/`BAD` lines in chain1079.log; job ids, device seconds and box-minutes from `tt-device-mcp status`
     and the broker logs. A failed job: its last 20 log lines and first error line in the hand-off.
  2. `SCR=$(mktemp -d /tmp/t1079.XXXXXX)`; follow LOOKS.md's order (subagents for the looks; tight briefs).
  3. `m1079.py table` writes render-sweep/TABLE.txt; one `result:` note an input; side-by-sides only for a near arm.
  4. result.json: `cells`, `no_push`, `message` (the deliverable); remove the scratch folder; `tp-commit --check`.

## State at 00:30 PST 12-01 (run 3918) and the exact next step

Done: the 18 Turbo clips are rendered (blx04 jobs 821, 503.2 s, and 827, 296.3 s: 13.3 box-minutes; job 821's exit 7 is
`run1079.sh`'s own "time slice over, clips done" exit, not a fault), every arm's input checked in
`/home/smarton/fasth3/data/t1079/out/ad0eadcc6592-turbo-sw/results.jsonl`, and measured by the rule:
- Width: both blind looks failed the gate (look 1 ratio 1.25, look 2 ratio 1.27 against 1.41, three and two gate clips out):
  W = "no valid width" for the Turbo rows, their verdicts rest on L, P, N.
- Windows: first marking 30 windows on 17 clips, check kept 7; second marking 24 on 12 clips, check kept 2. 8 of 18 clips
  have a kept window; 10 are "no fur window" (the control pair among them).
- Rule verdict: "does not" for text-handling, shift, frame-spacing, start-noise (TABLE.txt, verdict.json).
- Added to `m1079.py`: `scanall` (the same marks of the windows the check look dropped -> marks-dropped.jsonl) and an
  INDICATION ONLY block in the table (decides nothing): there shift 24 has P near on both seeds and the chat-turn prompt N near
  on both seeds, one mark each; frame spacing is clearly worse both ways; nothing has two marks near on both seeds.
- tex_ratio read for all 18 clips (tex.jsonl). Five `result:` notes posted at 00:23 PST (their text says 00:40: corrected).
- PY is `/home/smarton/fasth3/tt-metal/python_env/bin/python` (the tree copy has no python_env; LOOKS.md's last line is wrong there).

Open: base-h3. Job 835 (base-sw.1) was next in the blx04 queue at 00:25 PST; the chain (pid 714471) exports its clips and
writes `chain1079.done`. `wait1079.sh` passes when the chain has ended or died.

Next step (the base round; the base clips get looks of their own, because the rule's gate belongs to the look that reads W):
1. `cat chain1079.results`; `/home/smarton/fasth3/data/t1079/out/ad0eadcc6592-base-sw/results.jsonl` (49 steps, all dense, base
   weights, no Sol schedule); job ids and seconds from `timeout 40 tt-device-mcp status`. A failed job: the last 20 lines and the
   first error line of `.../ad0eadcc6592-base-sw/batch/run.log` in the hand-off, base-h3 "not rendered", the reason.
2. `cd tt-project; SCR=$(mktemp -d /tmp/t1079.XXXXXX)`; `harness/bin/fasth3-cpu $PY -I t1079/m1079.py rows` (28 rows; the 26 old ids
   keep their places). Then with `T1079_ROUND=base` in the environment (sheets hold only the 2 base clips and the 8 gate clips,
   everything goes under `render-sweep/base-round/looks/`): `grab $SCR`, `locate $SCR` -> look A -> `locate.json`;
   `width $SCR .../base-round/looks/locate.json` -> look B -> `width-look1.json`, `gate`; failed: `width2` -> look B by another
   model -> `width-look2.json`; `belly $SCR locate.json` -> look C -> `wins-mark.json`; `check $SCR wins-mark.json` -> look D ->
   `check1.json`; a base clip without a kept window: `ids-nowin.json`, second marking, `check2.json`. Briefs: LOOKS.md, word for word.
3. Without the round variable: `scan`, `scanall`, `tex` (TMPDIR=$SCR), `table`. `table` reads both rounds.
4. `result:` note for base-h3; a near arm: side-by-side mp4 a seed (control left, arm right), VBench through
   `harness/bin/fasth3-score`, background row; then the final hand-off (`cells`, `message`, `no_push`), scratch removed.

## State at 00:45 PST 12-01 (run 3923) and the exact next step

Base H3, first try: blx04 job 835 (00:26-00:34 PST, 463 s, 7.7 box-minutes) computed both base clips (49 forwards each, all
dense, no Sol schedule, sigmas of shift 12, 185 s and 173 s) and kept neither. Cause: this driver's own end check
(`drive_t1079.py`, the `BASE` line after the frame-shape check) read `_is_sol_dense_step`'s answers as "sparse steps"; with no
Sol schedule the pipeline answers False for every step and names the attention dense (pipeline_minimax_h3.py at ad0eadcc6592,
lines 3772-3774 and 4269). No device or model fault. Records of that try:
`/home/smarton/fasth3/data/t1079/out/ad0eadcc6592-base-sw/try1-job835/` (results.jsonl, failed-*.txt, run.log).
Fix: the check now refuses only a Sol schedule on the base model. Rerun: `chain1079b` (the same chain1079.sh under a new name,
so its state file is new and job 835 is not adopted), detached from run 3923 at 00:36 PST (pid 832544); it skips turbo-sw
(done), submits base-sw.1 behind the FastH3 jobs in the queue (t1082's 842, t1081's 843), exports, writes `chain1079b.done`.
One job should hold both clips (about 466 s); a second resumes if not. Jobs so far: 821, 827, 835 = 21.0 box-minutes.

Next step when `wait1079.sh` passes: steps 1-4 of the section above, reading `chain1079b.results` in step 1 (job id and
seconds; a failed job: last 20 lines and first error line of `.../ad0eadcc6592-base-sw/batch/run.last.log`). If the rerun
keeps no clip again: base-h3 is "not rendered" with the reason, no third try without a new cause fixed.

## State at 01:58 PST 12-01 (run 3933): finished

Base H3 rerun: `chain1079b` ended 01:44 PST with exit 0; blx04 job 851 (01:36-01:43 PST, 447.7 s) kept both clips
(`/home/smarton/fasth3/data/t1079/out/ad0eadcc6592-base-sw/results.jsonl`: 49 forwards, no Sol schedule, sigmas of shift 12
video / 3 audio, step cache off, packed rows 73656, 183.8 s and 172.2 s). Device use of the task: jobs 821, 827, 835, 851 =
1710.2 s = 28.5 box-minutes in 4 jobs (limits 8 jobs, 100 box-minutes).

Base round of looks (`render-sweep/base-round/looks/`): width look 1 failed the gate (two control clips of seed 43 read 276 and
278 against 250 on record), look 2 by another model passed (ratio 1.33), so the base rows have a valid W (250, 288). Marking:
seed 42 one kept window, seed 43 none after two markings.

Result by the rule (TABLE.txt written 01:51 PST): base-h3 "does not" (s42: W 250, L 62.8 near but darker than Chili's 86.7,
P 7.7/7.2, N no reading at equal brightness, raw F/A 3.12/5.91; s43: W 288, no fur window). All five inputs: "does not".

Outside the rule (after the result; decides nothing): `render-sweep/BASE-INDICATION.txt`. The base clips' whole-frame tex_ratio
is 0.074 and 0.173 against the control's 0.40 at the same camera motion (`motion1079.py` -> `render-sweep/motion.jsonl`:
coarse change 1.73/1.59 against 1.70/1.95; Chili's 3.97/3.09): fine-detail flicker 2.5 to 4.5 times lower with more fine
detail, on the same device port. The fur window is not quieter. Model file and forward count both differ; not split here.
No background row, VBench or side-by-side was made (the task makes them only for an arm that comes near by the rule).

Nothing is left to do in this task. A further arm (which part of the Turbo recipe brings the whole-frame flicker) needs the
coordinator's go; it is a follow-up in the hand-off.
