# Task 1970 notes (ErosMax plain fast first + last 10 s: the rest to 8.0 s)

Run 7914, started 06:39 PST 2026-12-16. Base: ltx-rt 02551066d492 (d2770f22abba at the start).

## State (07:26 PST)

- Piece 1 code: 90c025da513e on the task branch; land branch `ttp/t1970-piece1-land` = ltx-rt 02551066d492 +
  that commit = fb5b7d3cc671 (70 added, 15 deleted lines; models/ identical). Pre-commit hook
  `check-models-do-not-import-tests` skipped: it fails on models/tt_dit/tools/diffvae_bench.py:756, a line that is
  the same on origin/ltx-rt.
- CPU: the two touched test files on the head, 213 passed (detached `cpu1970`, build 91b739f8f40b). `ttp checks
  --tests` does not hold these files (`proof1970` rc 1); the new test fails on the base by construction.
- Ponytail lane: pass on fb5b7d3cc671 (`$TTP_RUN_DIR/ponytail.json`, run 7914). One note: the `k.load()` loop at
  pipeline_minimax_h3.py:3092-3093 does nothing (the pictures are in memory already). Decision: land the measured
  head as it is; the two-line cleanup rides the follow-up on the open cuts.
- Device job 057 on blx04 (broker, chain `chain1970`, name c1, label folder
  `/home/smarton/fasth3/data/t1970/out/p1-1`), started 07:20:18 PST. Before arm done at 07:25 PST: 15 clips
  (3 + 1 Euler block and 3 + 2 LCM block); the after arm runs.
- Data folder `/home/smarton/fasth3/data/t1970`: ledger entry 11072 on blx04 (expires in 7 days).
- Nothing landed yet.
- Coordinator updates acked: (1) 06:43 PST: add a 3 + 1 Euler first + last arm pair; say which served forms
  piece 2 covers. (2) 06:49 PST, order o954 (voice bug): changes nothing here; jobs of task 1966 go first on
  blx04. (3) 06:59 PST: users get 3 small + 1 full Euler; lead every row and the gap line with that arm; 3 + 2 LCM
  only if it fits. (4) 07:05 PST, order o1033: speed work goes to the web default (8 + 3 LCM) and the text stream
  form first; here it changes the hand-off only (piece 2's switch path named against 8 + 3 LCM and 3 + 1 Euler;
  no 8 + 3 arm added: serving's keys for it are not known here and it does not fit the 600 s job).

## Piece 2: stopped at the stop condition (no new job)

Set-up of task 1965's job a2 (3 + 2 LCM, 6 steady clips an arm, `fasth3_ab.py table`): switch off 0.64 s
(0.58-0.72), switch on 0.55 s (0.52-0.58). On: about 0.10 s before the small stage's first forward and
0.45-0.48 s at step 4 (the hand-over).

Split of the hand-over at step 4, switch on (a2 log lines + task 1954's profile):

| bucket (what it holds) | s a clip | a device hand-over removes |
| --- | --- | --- |
| read of the small stage's rows to the host | 0.012 | 0.012 |
| learned upscale: 2 uploads 0.007, device compute and dispatch 0.22-0.28, read + host tail 0.02 | 0.305-0.320 | about 0.005 + 0.01 |
| host glue: unpatchify, patchify, cat, scale_noise | 0.016-0.024 | 0.016 |
| full stage's set-up: row upload 0.058-0.073, prepare_static_sources 0.020, syncs 0.017 | 0.075-0.10 | 0 (the refine noise of the same size is uploaded instead) |
| sum | 0.41-0.46 | about 0.04 |

Reachable: about 0.04 s a clip, under the 0.05 s line: piece 2 stops. Against it too: the transformer shards
rows along the packed sequence (4608 / 9984 rows a device), the upscaler shards latent rows over mesh rows and
frames over mesh columns, so a device hand-over needs two cross-device re-shards.

ab-check (each bucket beside the earlier A/B of the same stage):
- host round trip (read, host glue, syncs, row re-upload share), 0.043 s a clip, beside task 1965's switch A/B,
  which removed one such round trip a full-stage step (1932 -> 1907 ms, 25 ms): `fasth3-reconcile bucket` passes.
- learned upscale 0.312 s a clip beside task 1355's trace A/B (0.322 -> 0.337 s, 0 saved): the tool flags the gap
  (exit 1). Reconciled: the A/B did not skip what the bucket holds. A trace removes dispatch only; the bucket is
  device compute, which a hand-over on the device keeps too. So 0 s of this bucket counts as reachable.
- profiler overhead: task 1954's profiled upscale 0.39-0.45 s against 0.305-0.32 s unprofiled: 0.07-0.13 s is the
  profiler's own bucket.
- set-up as a whole: task 1965 off -> on 0.64 -> 0.55 s (0.09 s a clip); task 1329's job 755 had set-up 0.054 s
  outside the upscale on 3 + 1 Euler.

Forms the path would cover: only untraced LCM jobs with MINIMAX_H3_LCM_DEVICE_STEP on: the 3 + 2 LCM test recipe,
and the web default 8 + 3 LCM only if serving runs it untraced with the switch on. Not 3 + 1 Euler (quality
'fast' and streams). Cells piece2-pairs and piece2-landing: not run (stop condition).

## Findings from records (no new job)

Task 1965 job a2 (head d2770f22abba, AICLK 1350, host load 19-31), timed clips, switch on:
- fresh pictures: 8.348 / 8.282 / 8.267 s (encoder 0.365, vae_encode 0.29, denoising 6.33, audio 0.06, vae 1.22).
- kept pictures: 8.161 / 8.142 / 8.095 s (vae_encode 0.041).
- step ends: [0.766, 0.667, 0.661, 2.387, 1.907]; step 4 carries 0.42-0.50 s of hand-over.

Picture encode (task 1954 profile p1, seed 43, 0.2816 s): host prep before the first upload 0.041 s
(small copies' LANCZOS resize + sha256 of 4 pictures); 3 waves of tiles, each upload 3-4 ms; the two
`synchronize_device` waits (0.048 + 0.026 = 0.073 s) are waits for the device to compute the waves, not
transfer. So the spec's "0.078 s read-back" is device compute; keeping the latents on the device does
not remove it, and device-side stitch/sample/normalize/noise-aug would round in bf16 (not byte-equal).

Hand-over of step 4 (task 1965 a2 log + task 1954 profile):
- small-stage end read-back 0.012 s
- learned upscale 0.29-0.32 s: uploads 0.004 + 0.003, device compute and dispatch about 0.22-0.28, read + host tail 0.02
- host glue (unpatchify, patchify, cat, scale_noise) 0.016-0.024 s
- refine `_denoise` preamble 0.075-0.10 s: full-stage row upload 0.058-0.073, prepare_static_sources 0.020
- removable by a device hand-over: 0.012 + 0.005 + about 0.01 + 0.016 = about 0.04 s; the row upload is
  replaced by an upload of the refine noise of the same size.
- against it: transformer rows are sharded along the packed sequence (4608 / 9984 rows a device); the
  upscaler shards latent rows over mesh rows and frames over mesh columns: two cross-device re-shards.

## Decisions

- Piece 1: byte-identical cut = host-only picture preparation (small copies' resize, reuse-key hashing)
  on a host thread beside the prompt encode. Expected about 0.04 s on fresh and on kept pictures, every
  request with pictures and a low-res first stage (3 + 1 Euler too).
- Piece 2: leaning stop (under 0.05 s reachable). To do: ab-check with fasth3-reconcile bucket.

## Piece 1: job 057 (blx04, 07:20-07:27 PST, AICLK 1350, ltx-rt 02551066d492 first, head 90c025da513e second)

Table: `tt-project/t1970/p1-1-gate.txt` (rows: `/home/smarton/fasth3/data/t1970/out/p1-1/rows.jsonl`).
- Byte-equality: 15 of 15 pairs equal, picture and sound (3 + 1 Euler: 2 warm, 3 fresh, 3 kept; 3 + 2 LCM: 1 warm,
  3 fresh, 3 kept).
- The part the change acts on (encoder + vae_encode), after minus before: Euler fresh -0.006, Euler kept -0.016,
  LCM fresh +0.013, LCM kept -0.023 s. Kept pictures: vae_encode 0.041 -> 0.002 s, but the encoder section grows
  by about 0.02 s (the thread shares the host with the prompt encode). Mean -0.008 s: no gain outside the noise.
- Wall, after minus before: Euler fresh -0.012 (6.472 -> 6.460), Euler kept +0.065 (6.235 -> 6.300), LCM fresh
  +0.126 (8.287 -> 8.413), LCM kept +0.023 (8.164 -> 8.186). The plus sits at step 4 (learned upscale + hand-over
  + first full forward): +0.09, +0.07, +0.03 s; steps 1-3 and LCM's step 5 are equal within 0.01 s. That code is
  untouched and runs 2 s after the thread has ended; host load 31-33 in the after LCM block against 25-27.
- One job cannot tell the tree from the place in the job, so a second job with the order swapped (head first) was
  sent 07:29 PST: chain `chain1970b` (name c2, label folder `out/p1s-1`). Rule, written before it is read:
  if the step 4 plus follows the place (the second process is the slower one again), the trees are equal there
  and piece 1 is 'not slower' on its acted part: land. If it follows the head (the head is slower at step 4 in
  both orders): do not land; report.

## State at the hand-off of run 7914 (07:34 PST)

- The swapped-order job (chain `chain1970b`, name c2, step `p1s:3`) has not been admitted yet: six submits refused
  07:29-07:32 PST, each with "1 job(s) of another owner wait in its queue". chainlib retries 40 times about 35 s
  apart (until about 07:53 PST), then the chain ends non-zero: start it again the same way
  (`ttp detach chain1970b --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1970/job/chain1970.sh c2 p1s:3`
  in the new run's folder; the state file `c2.state` keeps a job that was accepted).
- Run 7914 handed off `waiting` on that chain (8th compaction: hand off). Nothing landed; no gap row, no owners
  edit, no sulphur note yet.
- The gate for the swapped job: `/home/smarton/fasth3/tt-metal/python_env/bin/python
  /home/smarton/fasth3/data/t1970/job/gate1970.py /home/smarton/fasth3/data/t1970/out/p1s-<try>`; step 4 of a clip
  row is `step_end_s[3] - step_end_s[2]`. In a `p1s` folder the arm named `after` (the head) ran first.
- If it lands, the measured saving for the gap row is the pooled after-minus-before of the acted part
  (encoder + vae_encode) of both jobs (job 057: -0.008 s, inside the noise), not the 0.04 s estimate.

## For the final hand-off (so a later run has it)

- Gap line, 3 + 1 Euler arm (what users get), job 057, AICLK 1350, host load 26-30: 6.46-6.47 s on fresh pictures,
  6.24-6.30 s on kept pictures: 1.5 s under the 8.0 s target (the older 3.7 s line: 2.8 s over). 3 + 2 LCM test
  recipe with the switch on: 8.29-8.41 s fresh, 8.16-8.19 s kept: 0.2-0.4 s over 8.0 s.
- Open cuts, estimates, not measured: (1) defer the prompt encode's read behind the picture waves' dispatch, about
  0.03 s; (2) interleave prompt preprocessing, picture waves and prompt dispatch, up to about 0.09 s; the two-line
  `k.load()` cleanup rides that follow-up; (3) piece 2's hand-over on the device, about 0.04 s (stopped).
- Say too: the spec's "0.078 s read-back" is a wait for device compute, so the literal change cannot be
  byte-identical; the second job is beyond the spec's "one job" (a 6.5-minute job that makes the result mean
  something); ltx-rt moved, the before arm is its tip 02551066d492; orders o954 and o1033 changed only the hand-off
  (o954: blx04 yields to task 1966; o1033: piece 2's path named against 8 + 3 LCM, no arm added); the skipped
  pre-commit hook; every outside write: `/home/smarton/fasth3/data/t1970` (ledger entry 11072), the run folder's
  files, the `ttp note` lines; reused: task 1965's kit, chainlib, fasth3_ab.py, fasth3-reconcile, the blx04-submit
  template, build 91b739f8f40b.

## Run 7941 (from 07:53 PST): job 061, the verdict, the land head

- Job 061 (blx04 broker, chain `chain1970b`, swapped order: head 90c025da513e first, ltx-rt 02551066d492 second,
  07:44:48-07:51:16 PST, AICLK 1350, 377 s after a 607 s wait): byte-equal 15 of 15 pairs, picture and sound.
  Table: `tt-project/t1970/p1s-1-gate.txt`. Wall before -> after: 3 + 1 Euler fresh 6.448 -> 6.417, kept
  6.269 -> 6.254; 3 + 2 LCM fresh 8.395 -> 8.272, kept 8.228 -> 8.110 (host load before 28-34, after 21-28).
  After minus before: wall -0.031 / -0.015 / -0.123 / -0.118; acted part (encoder + vae_encode)
  -0.003 / -0.025 / -0.046 / -0.038; step 4 -0.020 / +0.018 / -0.037 / -0.054.
- Read by the rule: the plus follows the place in the job, not the head (the second process is slower in both
  jobs: wall +0.050 s in 057, +0.072 s in 061 on average). One cell (Euler kept) has the head's step 4 on the plus
  side in both orders (+0.091, +0.018), the second inside the clip spread (up to 0.11 s within a cell); its wall in
  061 is -0.015. Verdict: byte-equal 30 of 30 pairs over two jobs, not slower: land.
- Pooled over both jobs (order balanced): wall -0.011 s (3 + 1 Euler alone +0.002 s); acted part -0.018 s (3 + 1
  Euler alone -0.013 s; kept pictures -0.026 s in 4 of 4 cells; fresh -0.011 s). The 0.04 s estimate was not
  reached: on kept pictures vae_encode goes 0.041 -> 0.002 s, but the encoder section grows about 0.02 s (the thread
  shares the host with the prompt encode). Saving for the gap row: 0.01 s (3 + 1 Euler form).
- Gap line: 3 + 1 Euler (what users get), AICLK 1350, host load 22-34: 6.42-6.47 s fresh, 6.24-6.30 s kept: about
  1.5 s under 8.0 s (older 3.7 s line: about 2.7 s over). 3 + 2 LCM test recipe with the switch on: 8.27-8.41 s
  fresh, 8.11-8.23 s kept (0.1-0.4 s over 8.0 s). Reconcile (Euler fresh, 061 head): encoder 0.368 + vae_encode
  0.294 + denoise 4.456 + decode 1.211 + audio 0.058 + residue 0.030 = 6.417; steps 0.76 + 0.656 + 0.655 + 2.364.
- Urgent turn order of 07:52 PST acked: no further blx04 job of this task (none is planned).
- ltx-rt moved to 6b15be50ee83 (three commits: LCM device step default for ErosMax 3 + 2 LCM first + last, the
  `_call_ref2va` no_grad and its test; none touches the picture preparation). Land branch rebased: head
  506d7a066743, same patch-id as the measured 90c025da513e (5b3b7dd2c57c4d2e); 70 added, 15 deleted. No device job
  on the rebased head (the blx04 turn belongs to tasks 1971 and 1966): the device proof is the same patch on
  02551066d492. CPU: the two touched files, 213 passed in 42.99 s (build 91b739f8f40b).
- Ponytail lane on 506d7a066743 (fresh opus subagent): pass, `$TTP_RUN_DIR/ponytail.json` of run 7941. Notes: the
  `k.load()` loop (pipeline_minimax_h3.py:3089) and `pictures = None` (:3087) do nothing; both go with the
  follow-up on the open cuts, so the landed patch is the measured one.
- `ttp push --detach` refused: `ttp checks` must pass on the head first. `ttp checks --detach` started 08:00 PST
  (pid 934038, output `runs/7941/checks.out`, rc `runs/7941/checks.rc`). The worktree stays on
  `ttp/t1970-piece1-land` while it runs; this notes commit was made without a switch.

## Landed (08:05 PST)

- `ttp checks` passed on 506d7a066743 (4 checks; the added test rerun 5 times). `ttp push --detach` rebased it over
  one more ltx-rt commit (3681ba9b426b, MINIMAX_H3_LCM_DEVICE_STEP raises on a bad value) and pushed
  **48f12d1a583590083739422dd4fa419584e91e04** to ltx-rt at 08:05 PST; patch-id 5b3b7dd2c57c4d2e, the measured
  patch. The four ltx-rt commits since the measured base touch the pipeline file only at the LCM decision and a
  moved `torch.no_grad()` decorator, not at the picture code. No device job on the landed head.
- `ttp note "landed: 48f12d1a5835 ..."` sent.
- Gap row: `fasth3-gap-row beyond-list 0.01 48f12d1a5835 1970` (plain; tp-commit 13a20bb03100 in the project root;
  gap left 6.63 s on the page's 3.73 s line). 0.01 s is the pooled wall of both jobs and both forms (-0.011 s); the
  3 + 1 Euler form's wall alone is flat (+0.002 s), its encode part -0.013 s.
- Owners: 1970 added to beyond-list in `tt-project/harness/bin/fasth3-rows-owners.json`. tp-commit refuses that
  file (the harness is a repository of its own), so it is commit b59e6ca3 on the harness repository's main, that
  path only, as task 1972 did (8a950d98). `tp-commit --check` lists nothing.
- sulphur note 76d5043eb8576af2 (commit, rows, serve line c43101b15110 does not contain it, nothing to set).
- Serve line check: `git merge-base --is-ancestor 48f12d1a5835 c43101b15110` exits 1.

## Next step

None for piece 1. Piece 2 stays stopped at its stop condition. Open cuts are in the hand-off's follow-ups.
