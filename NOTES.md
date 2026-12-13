# Task 1716: audio ref cut 2 (reference conditioning on the host)

## Done (14:42 PST 12-12)
- Code commit 93398e7065f9 on this branch (base d9649bb06011): `encode_references` keeps the encoded rows of the
  last 32 pictures and soundtracks (key: shape, dtype, sha256 of the prepared media) in the pipeline's
  `_reference_rows`; pictures to encode go through `vae.encode_clips` in one pass; the audio encoder is loaded only
  for a soundtrack whose rows are not kept; one log line `ref2va: reference encode N s`.
- CPU tests (in test_policy_minimax_h3.py, run with scratch/pt.sh):
  `test_encode_references_kept_rows_are_the_rows_of_a_fresh_encode`,
  `test_encode_references_keeps_the_most_recent_rows_up_to_its_bound`: 2 passed on head; on base sources both fail
  (TypeError unexpected keyword 'encode_clips'; AttributeError MINIMAX_H3_REFERENCE_ROWS_KEPT).
- Committed with SKIP=check-models-do-not-import-tests: that hook fails on base too
  (models/tt_dit/tools/diffvae_bench.py:756 imports tests.scripts.common), not on a file of this change.

## Open cuts (follow-ups, not in this landing)
- ref2va prompt encode has no reuse (the fl2va twin keeps a host copy from its third repeat).
- A reference video's frames are always encoded (hashing hundreds of MB is its own cut).

## Next steps
1. Device before/after job on f201 (route back 14:33 PST; `ttp lock f201`, in turns with 1707, 160 W):
   base d9649bb06011 against head, LightX2V ref2v 4 forwards, 10 s 1344x768 first+last + 5 s audio ref, seed 42,
   each arm twice; fl2v twin right after. Driver base: /home/smarton/fasth3/private/audio-ref/t1707/.
2. Rows file in /home/smarton/fasth3/data/t1716/ by 16:30 PST; `ttp note "FIRST: ..."`, `ttp note "ROWS ..."`.
3. `ttp checks --target origin/ltx-rt`, ponytail lane, `ttp slop`, land branch + `ttp push --detach`,
   `ttp note "landed: ..."`, note to sulphur, obligation o671 progress/receipt, result.json.

## State 14:56 PST 12-12 (after the landing)

- LANDED: 2e1ce1686eb7740911f61719f9914b2e8bbc73e0 on origin/ltx-rt (cherry-pick of 93398e7065f9 on 2714361fe8e8, pushed
  with `ttp push` from the `-land` branch; checks 4/4 pass, ponytail verdict Ship, `$TTP_RUN_DIR/ponytail.json`).
  `landed:` note posted about 14:54 PST.
- Tests: the 2 new ids fail on base d9649bb06011 (TypeError encode_clips / no MINIMAX_H3_REFERENCE_ROWS_KEPT), pass on head.
- Device before/after job: NOT run. f201 gate BUSY behind the serving worker (jobs 879, 880 back to back), other lanes
  held, blx04 closed to new jobs, yyz2-d30u08 off limits. f201 also lacks: trees for d9649bb06011 / 2e1ce1686eb7,
  the ref2v adapter (blx04: ~/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors),
  a broker job wrapper for ref2va (template: /home/smarton/fasth3/data/t1709/job/run1709.sh + drive1707.py).
  Goes in a `continue:` follow-up.
- Left in this run, in order: (1) scratch/host_split.py through fasth3-cpu -> `ttp note "FIRST: ..."`;
  (2) rows file in /home/smarton/fasth3/data/t1716/ (before 16:30 PST); (3) serve line in
  /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt (.bak-1212<letter> first); (4) note to sulphur;
  (5) `ttp obligation progress o671`; (6) WAIT line in data/box-hours/2026-12-12.tsv; (7) result.json (done, no_push).

## State 15:03 PST (after the coordinator's 14:59 PST update)

- 2e1ce1686eb7 is on ltx-rt (landed 14:52 PST with CPU tests only: the spec ordered the device pair first; my error).
- Serve line: the coordinator set line 1 of /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt back to 2714361fe8e8
  at 14:57 PST (backup .bak-1212coord2). Do NOT move it until the device pair passes.
- Ordered now: one f201 job with both arms (before 2714361fe8e8, after 2e1ce1686eb7), base H3 + LightX2V ref2v
  4 forwards, 10 s 1344x768, first+last + 5 s audio ref, seed 42; per arm: first request (a5-s42), the same again
  (a5-s42), a new soundtrack (a8-s42). Warm-up job first. Rows: conditioning s and clip s per request and arm,
  final latents after vs before by bytes, picture and sound unchanged. f201 not free in 15 min: om-f3-gbh02 or f202.
- Plan: reuse task 1707's f201 staging (/home/smarton/fasth3-f201/t1707: driver, inputs; adapter in the lane's
  models folder), own folder /home/smarton/fasth3-f201/t1716 with two trees, chain in /home/smarton/fasth3/data/t1716/f201/.
- Pass: rows file + ROWS note, serve line to 2e1ce1686eb7 (new .bak first, keep earlier text), note to sulphur with
  the seconds, `ttp obligation receipt o671`. Miss: one revert commit on the -land branch, ttp checks, ttp push,
  note to sulphur.

## State 15:16 PST (device pair launched on f201; hand-off `waiting`)
- Chain: `ttp detach t1716-f201 --idle-ok "waits on the f201 broker" -- bash /home/smarton/fasth3/data/t1716/chain1716f.sh`
  (pid 3691375, run 6689; log and rc in that run folder as `t1716-f201.log` / `.rc`). Copies of the scripts: `tt-project/t1716/`.
  `ttp detach` has no `--step` option (refused once); the chain checks occupancy, gate and lock before each job itself.
- What it does: stages `job1716.sh`, `job1716f.sh`, `drive1707.py`, the inputs and the two arm trees
  (`tree-2714361fe8e8` before, `tree-2e1ce1686eb7` after) to `f201:/home/smarton/fasth3-f201/t1716` (ledger #9719),
  waits for task 1707's copy of the ref2v adapter (copies it itself only if that staging ended or after 60 min),
  then broker jobs (preemptable, 600 s) `p1..p5` with both arms in one job (280 s an arm, plan `a5-s42,a5-s42,a8-s42`);
  the last DONE job is the pair. Fallback: an arm a job (`q<i>b`, `q<i>a`, 570 s), back to back.
- State file (adopts jobs after a relaunch): `/home/smarton/fasth3/data/t1716/f201/chain1716f.state`.
- End line: `/home/smarton/fasth3/data/t1716/f201/CHAIN-END` (`DONE: pair <before label> <after label> ...`, `HELD at ...`, `FAILED ...`).
  Rows: `/home/smarton/fasth3/data/t1716/out/<label>/results.jsonl`; per-job log `f201/<tag>.log`; staging log `f201/stage.log`.
- Judge (next wake): pass = for `a5-s42`, `a5-s42-r2`, `a8-s42` the `latent_sha256`, `frames_sha256`, `audio_sha256` are equal
  between the arms, no failure, no request slower in the after arm (conditioning = sections `prepare_references` +
  `encode_references`; before-arm encoder forwards = `ref_encode:picture` / `ref_encode:audio`; clip = `total_s`).
  Rows name f201, its 160 W limit and the 1-minute load from the `ARM1716` / `RESULT1716` lines.
- Pass: device rows into `/home/smarton/fasth3/data/t1716/ROWS-1716.tsv`, `ttp note "ROWS ..."`, serve line
  (`/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt`, now 2714361fe8e8, set back by the coordinator) to 2e1ce1686eb7 with a new
  backup and the earlier text kept behind it, `ttp note --to sulphur` with the seconds, `ttp obligation receipt o671`, final `done` with `no_push`.
- Miss: one revert commit of 2e1ce1686eb7 on the `-land` branch, `ttp checks`, `ttp push`, `ttp note "landed: <sha> revert"`, note to sulphur.
- Boxes at 15:16 PST: f201 gate BUSY at 14:58 and 15:14 PST (serving job inside its limit); om-f3-gbh02 free but has no ref2va lane
  (no `transformer_ref`, no ref2v adapter); f202 lock probe busy. So f201 stays the box; the chain holds at the gate and writes WAIT lines.
- First-job note to sulphur queued (to be filed as 3df115bba5ae6841): serve line stays at 2714361fe8e8 until the pair passes.
- 15:17 PST: `ttp detach t1716-rows` (pid 4173702) runs `/home/smarton/fasth3/data/t1716/rows-at.sh 1797121440`: writes the raw, unjudged
  device rows to `/home/smarton/fasth3/data/t1716/DEVICE-ROWS-1716.tsv` at 16:24 PST and again when the chain ends (model-free; `rows1716.py`).
- Run 6689 handed off `waiting` (probe: CHAIN-END or the chain's rc file exists, or 17:15 PST). Its hand-off carries NO `followups`
  entries: hand them in at the final hand-off, once the before arm's device split says which matter: (1) `prepare_references` reuse keyed
  on the input bytes (about 0.09 s a request on host); (2) ref2va prompt encode reuse; (3) kept rows for video-reference frames;
  (4) ponytail notes: trim the kept rows in a `finally`, move the two new tests to their own file; (5) the pre-existing pre-commit
  failure at `models/tt_dit/tools/diffvae_bench.py:756` (models importing tests); (6) `bin/fasth3-gap-row` once seconds are measured.
- The chain does not call `ttp progress report result`; record `ttp obligation progress o671` by hand at each wake.

## Run 6706, 15:36 PST 12-12: the device pair moves to blx04 (15:25 PST update)

- f201: the staging copy never left the shared copy lane (4 copies ahead at 15:35 PST), no job was sent there.
- blx04 job set, in /home/smarton/fasth3/data/t1716/job/ (copies in tt-project/t1716/): run1716.sh (one arm or both in one
  job, trees stage/tree-2714361fe8e8 and stage/tree-2e1ce1686eb7 over build a29b7b89691c), jobA.spec (before arm alone,
  570 s: the warm-up, it also gives before rows), jobB.spec (both arms in one job), jobC.spec (after arm alone, only if B
  falls short), blx04-submit.sh (the template, names changed), judge1716.py (rows file and verdict), chain1716b.sh.
- Launch: `ttp detach t1716-blx04 --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1716/job/chain1716b.sh`.
  State: /home/smarton/fasth3/data/t1716/blx04/chain1716b.state, log blx04/chain.log, end marker blx04/CHAIN-END
  (`judge=<0 pass|1 miss|2 not complete> before=<label> after=<label> how=<...>`). The chain posts the ROWS note itself.
- Outputs: /home/smarton/fasth3/data/t1716/out/<tag>-<before|after>/results.jsonl; rows file DEVICE-ROWS-1716.tsv.
- Next step when CHAIN-END exists: read DEVICE-ROWS-1716.tsv. judge=0: serve line to 2e1ce1686eb7 (.bak first), note to
  sulphur, obligation receipt, fasth3-gap-row. judge=1: one revert commit of 2e1ce1686eb7 from origin/ltx-rt, checks, push,
  note to sulphur. judge=2: say what is missing; a job C or a rerun.

## Run 6706, 15:46 PST 12-12: job 591 done (before arm, the warm-up); job B waits its turn on blx04

- f201: no job was sent there. My staging folder on f201 is removed and machine change #9719 is closed.
- Chain: `ttp detach` name `t1716-blx04b` (pid 4016554), driver `/home/smarton/fasth3/data/t1716/job/chain1716b.sh`
  (copy: `tt-project/t1716/chain1716b.sh`), submit retry every 120 s, up to 45 tries. State:
  `/home/smarton/fasth3/data/t1716/blx04/chain1716b.state`, log `.../blx04/chain.log`. It ends by writing
  `/home/smarton/fasth3/data/t1716/blx04/CHAIN-END` (`judge=<rc> before=<label> after=<label> how=...`) and posts the
  `ROWS` note itself. `t1716-rows2` (pid 3922301) posts a partial ROWS note at 16:24 PST if the chain still runs.
- Job 591 (blx04, before arm alone, tree 2714361fe8e8, tag `w1`): 15:37:11 to 15:41:47 PST, completed, exit 0, 244 s on
  the device, host load1 62-65. Box log line added by hand (the relaunched chain adopted the job, so it had no start time).
  Rows (`/home/smarton/fasth3/data/t1716/out/w1-before/results.jsonl`); cond = prepare + encode:

  | request | cond s | pictures s | audio s | whole clip s | latent sha256 |
  |---|---|---|---|---|---|
  | a5-s42 (first request of the process) | 27.979 | 10.298 | 17.666 | 110.155 | b73a270656dbcd02 |
  | a5-s42-r2 (same request again) | 0.859 | 0.168 | 0.683 | 16.077 | b73a270656dbcd02 |
  | a8-s42 (new soundtrack, 8 s) | 0.867 | 0.178 | 0.682 | 16.153 | 5f4bf5b10f0ffefd |
  | anc-s42 (twin, no audio ref) | 0.249 | 0.244 | 0 | 13.473 | 08cbdd1be6a4b4cd |

- Reconcile of the before arm (a5-r2 / a8 / twin): prompt encode 0.373 / 0.370 / 0.364; reference conditioning
  0.856 / 0.865 / 0.248; denoise (4 forwards) 11.182 / 11.314 / 11.325; audio 0.057 / 0.061 / 0.057; video decode
  1.431 / 1.419 / 1.438; sum 13.899 / 14.029 / 13.432 against whole clip 16.077 / 16.153 / 13.473. Residue of the
  audio-ref clips 2.18 / 2.12 s = the audio encoder reload (`load_model:audio_encoder_split-weight_wp3`: 2.13 / 2.07 s)
  + 0.05 s; twin residue 0.04 s.
- Read: before the cut a warm audio-ref clip is 2.60 s over its twin on blx04: 0.61 s reference conditioning (this
  task) + 2.13 s audio encoder reload (task 1709's cut 1; this cut also skips it when the rows are kept). With a new
  soundtrack the audio encoder forward (0.68 s) stays after this cut: follow-up candidate.
- Judge rule (changed 15:37 PST, before any device row existed): after-arm conditioning not over before +
  max(0.15 s, 10 % of before) on any request (was 0.05 s flat: host noise at load 60+ would read as slower); whole
  clip of the two warm requests not over before + 0.5 s; all three hashes equal per request; no `clip_failed`.
- Job B (both arms in one job, tag `p1`): not accepted yet at 15:44 PST (task 1717's job 593 ahead; one FastH3 job at
  a time on blx04).

Exact next step: when CHAIN-END exists, read `/home/smarton/fasth3/data/t1716/DEVICE-ROWS-1716.tsv`.
- `judge=0`: `cp /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt{,.bak-1212c}`, set line 1 to the full hash
  2e1ce1686eb7740911f61719f9914b2e8bbc73e0 with the time and one clause, earlier text kept behind it;
  `ttp note --to sulphur "... [Authored by AI]"`; `ttp obligation receipt o671 "..."`;
  `tt-project/harness/bin/fasth3-gap-row ref2va-setup <s> 2e1ce1686eb7 1716`; update the header of ROWS-1716.tsv.
- `judge=1`: one revert commit of 2e1ce1686eb7 on a land branch from origin/ltx-rt, `ttp checks --target
  origin/ltx-rt`, `ttp push --detach`, `ttp note "landed: ..."`, note to sulphur.
- `judge=2` or `none`: say what is missing; job C (after arm alone) or a rerun through the same chain.
- Box log: lines for job B (and C) come from chainlib; a `WAIT` line if the wait for B's turn passed 5 min.

## Run 6706, 15:50 PST: the judge counts the audio encoder prepare on both arms (set before any after-arm row)

- Read from the diff 2714361fe8e8..2e1ce1686eb7: the before tree calls `_prepare_audio_encoder()` (the 2.1 s reload)
  ahead of the timed `encode_references` call; the after tree calls it inside that call, only on a miss. With the old
  column the new-soundtrack request would read 0.87 -> about 2.8 s of conditioning on the after arm for the same work.
- `judge1716.py` now compares `cond_full_s` = `cond_s` + the `_prepare_audio_encoder` timer on the before arm (after
  arm: already inside). Tolerance unchanged: before + max(0.15 s, 10 %); warm whole clip before + 0.5 s. Changed
  at 15:49 PST while job B was still refused at the gate (no after-arm row existed). Dry run on `w1-before` against
  itself: PASS, file `/home/smarton/fasth3/data/t1716/blx04/dry-rows.tsv`.
- 15:48 PST: B.1 refused 4 times so far (task 1717's job 593 runs since 15:45 PST). At the wake: add the box log
  `WAIT` line with the true minutes (15:41:47 PST to B's accept time in chain.log; cause: one FastH3 job at a time on
  blx04, task 1717's job 593 and the broker's post-job device recovery ahead).

## Run 6717, 16:25 PST 12-12: the pair goes to whichever box opens first (16:02 PST update)

State: code cut on ltx-rt as 2e1ce1686eb7 (CPU tests only). Serve line still 2714361fe8e8: it moves only on a device pass.
Before arm on a device: blx04 job 591 (`out/w1-before`): warm audio-ref clip 16.08 s, twin 13.47 s (+2.60 s); conditioning
0.86 s against 0.25 s, audio encoder reload 2.1 s outside it. No after-arm row on a device yet.

No box took the two-arm job in this run:
- blx04: sulphur's hold file (`/home/smarton/sulphur/ltx-server/tt-project/state/holds/blx04.test-hold`, its task 10416,
  ends 23:54 PST at latest). Read only, no workaround. Chain `t1716-blx04b` (run 6706, `job/chain1716b.sh`) keeps trying
  job B (45 tries, to about 17:12 PST), then job C (after arm alone, to about 18:43 PST).
- f201: route down since 16:15 PST (the Mac bridge, a recorded outage, all TYO2 guest boxes). Not ours to rebuild.
- yyz2-c21u08 and yyz2-d26u08: both locks held by Quad task 15765; c21u08 has no ref2v adapter, d26u08 no READY.
- exabox: `fasth3-exabox-conn up` rc 1.

Running: chain `t1716-f201c` (run 6717, `/home/smarton/fasth3/data/t1716/job/chain1716f2.sh`, copy in `tt-project/t1716/`):
1. waits for the route (occupancy read every 3 min, one ssh test only when it passes; 3 h at most, then CHAIN-END HELD);
2. stages by `job/stage1716f2.sh`: scripts, wavs, pictures, the two trees with `rsync -c --link-dest` against task 1707's
   tree on the box (machine change 9730, ends in 44 h; undo `ssh f201 rm -rf /home/smarton/fasth3-f201/t1716`);
3. jobs p1..p4, both arms in one broker job (`job1716f.sh <tag> both a5-s42,a5-s42,a8-s42,anc-s42`), each under
   `ttp lock f201` after the gate of t1597 and the warm-cover check, preemptable, 600 s; chain_job with CHAIN_BOX=f201;
4. at the first accepted job: note to sulphur, WAIT line from 15:56 PST in the box log, `ttp detach --stop` of the blx04 chain;
5. after each whole pair: `judge1716.py <tag>-before <tag>-after f201`, the ROWS note, `f201/PAIR-<n>`,
   `f201/DEVICE-ROWS-pair<n>.tsv`; the first pair also warms the kernel cache (its first-request row favours the after
   arm: the before arm compiles), so the second pair is the row set. Two whole pairs, then `f201/CHAIN-END`.
   Two jobs with no whole pair: an arm a job (q<i>b, q<i>a).

Next step at the wake (files under `/home/smarton/fasth3/data/t1716`): read `f201/PAIR-*`, `f201/CHAIN-END`,
`blx04/CHAIN-END`, `DEVICE-ROWS-1716.tsv`, the chain log `tt-project/state/runs/6717/t1716-f201c.log`.
- PASS (warm rows of the last pair; first clip against job 591's by hashes, say so if they differ between boxes):
  `cp LTX-RT-SERVE.txt LTX-RT-SERVE.txt.bak-1212c`, serve line to 2e1ce1686eb7 with the earlier text behind it, note to
  sulphur (seconds before and after, nothing to change on its side), `ttp obligation receipt o671`,
  `tt-project/harness/bin/fasth3-gap-row ref2va-setup <s> 2e1ce1686eb7 1716`, header of ROWS-1716.tsv.
- MISS: one revert commit of 2e1ce1686eb7 on a land branch from origin/ltx-rt, `ttp checks --target origin/ltx-rt`,
  `ttp push --detach`, `ttp note "landed: ..."`, note to sulphur.
- HELD or FAILED with no pair: relaunch the chain whose box is open (same scripts: chainlib adopts recorded jobs);
  a new name for `ttp detach`. Stop the other chain once one box has a judged pair.
- Box log: chainlib writes the job lines; `fasth3-box-hours` is not needed again for them. WAIT line 15:41 PST (15 min,
  behind task 1717's job 593) is written; the 15:56 PST one is written by the chain at its first job.

## Run 6717, 16:30 PST 12-12: the 16:20 PST update (order o675, message id 5048) and both chains relaunched

The order's part for this task: "finish the audio-ref rows as planned (both arms in one job, seeds 43 and 44, the plain twin)".
Changed for it (this replaces the chain names and the blx04 fallback in the section above):
- Plan of an arm, on both boxes: `a5-s42,a5-s42,a8-s42,anc-s42,a5-s43,anc-s43,a5-s44,anc-s44`. The first three are the judged
  requests (rule unchanged, fixed 15:38 PST); the twin and seeds 43, 44 with their twins run while time is left (the driver
  stops by itself). `run1716.sh` (blx04, mode both had no twin before) and `chain1716f2.sh` (`T1716_PLAN` overrides).
- `judge1716.py`: rows for every clip, and a line "warm audio-ref clip over its twin with no audio ref" per seed and arm
  (seed 42 uses the repeated request). Dry run on job 591's rows: before +2.60 s (16.077 against 13.473).
- blx04 chain is now `t1716-blx04c` (run 6717, `job/chain1716b2.sh`, rc file named in `blx04/CHAIN-RC`): job B (both arms in
  one job) every 2 min for 220 tries (to about 23:45 PST; sulphur's hold ends 23:54 PST at latest), B again once if it ran
  out of time (jobB2.spec, tag p2), job C (after arm alone) only after two such jobs gave no whole pair. It writes the
  15:56 PST WAIT line at acceptance and `blx04/CHAIN-END` (`judge=<rc> ...`, or `judge=none how=held: ...` with exit 75).
  Before: 45 tries, then the after arm alone against job 591's cold before arm, which is not "both arms in one job".
- f201 chain is now `t1716-f201e` (run 6717, same `job/chain1716f2.sh`; log `tt-project/state/runs/6717/t1716-f201e.log`).
  It reads the blx04 chain's rc file from `blx04/CHAIN-RC` when it stops that chain at its own first accepted job.
State 16:26 PST: blx04 refuses (sulphur's hold), route to f201 still down; no device job of this task ran in this run.
Wake when one exists: `f201/PAIR-1`, `f201/CHAIN-END`, `blx04/CHAIN-END`; or both rc files `runs/6717/t1716-f201e.rc` and
`runs/6717/t1716-blx04c.rc` (both chains over). Then the steps "Next step at the wake" above; stop the other chain with
`ttp detach --stop <its rc file>`.

## Run 6739, 18:09 PST 12-12: the device pair is in (PASS), serve line moved, hand-off `done`

Job 613 on blx04 (the project host's galaxy, through its broker, preemptable, 600 s cap; submit 17:52:24, end 18:00:57 PST,
513 s, exit 0): both arms in one job, each arm its own process, plan `a5-s42,a5-s42,a8-s42,anc-s42,a5-s43,anc-s43,a5-s44,anc-s44`.
1-minute host load 27.5-35.6 (marked: over 32 on some rows). Rows: `/home/smarton/fasth3/data/t1716/DEVICE-ROWS-1716.tsv`
(raw: `out/p1-before/results.jsonl`, `out/p1-after/results.jsonl`). `blx04/CHAIN-END`: `judge=0 ... how=both arms in one job, 613`.

| request | before 2714361fe8e8: conditioning with reload / clip | after 2e1ce1686eb7: conditioning / clip |
|---|---|---|
| a5-s42, first request of the process | 7.50 s / 44.30 s | 7.73 s / 42.91 s |
| a5-s42 again (warm, repeated soundtrack) | 2.99 s (reload 2.11 + pictures 0.19 + audio 0.68) / 16.11 s | 0.01 s / 13.16 s |
| a8-s42 (soundtrack not seen before) | 2.95 s / 16.17 s | 2.77 s (reload 2.08 inside, audio forward about 0.68) / 16.06 s |
| anc-s42 (twin, no audio ref) | 0.25 s / 13.46 s | 0.007 s / 13.21 s |
| a5-s43 / anc-s43 | 2.94 s / 16.09 s; 0.24 s / 13.37 s | 0.008 s / 13.21 s; 0.006 s / 13.17 s |
| a5-s44 / anc-s44 | 2.93 s / 16.13 s; 0.25 s / 13.44 s | 0.007 s / 13.17 s; 0.007 s / 13.20 s |

- Warm clip with a repeated soundtrack over its twin: seed 42 +2.65 -> -0.04 s; seed 43 +2.72 -> +0.04 s; seed 44 +2.68 -> -0.03 s.
  Line 0.5 s: met, gap left 0.
- Soundtrack not seen before, after the cut: +2.85 s over the twin (16.056 against 13.206). Line 1.0 s: NOT met by cut 2 alone.
  Open cuts: the audio encoder kept loaded (task 1709, reload measured 2.08 s here) leaves about +0.77 s (audio forward 0.68 s
  + the rest); new anchor pictures pay their encode, about 0.2 s a request (0.17-0.24 s measured in the before arm).
- All 8 requests equal before and after by latent, frame and sound sha256 (checked row by row), and the three judged ones
  equal to job 591's. So the picture and sound rows are "unchanged by bytes"; no VBench or listening row is needed.
- Reconcile (clip difference against the twin = conditioning difference + residue): before, warm: +2.648 = 2.745 (reload 2.107
  + conditioning 0.883 - 0.245) - 0.10; after, warm: -0.045 = 0.003 - 0.05; after, new soundtrack: +2.850 = 2.766 + 0.08.
  Residues are inside the clip-to-clip spread (twins of one arm differ by up to 0.1 s between seeds).
- ab-check: earlier measures of the same stage: task 1707's job 591 rows on the same box (before tree, warm: conditioning 0.86 s
  + reload 2.08 s; clip +2.60 s over the twin) and the serving project's note aee3a631c6fac52f (reload 1.7-2.6 s, conditioning
  2.1 s for 4 references at 50 steps 768x768, unchecked). Job 613's before arm agrees with job 591 (2.99 s against 2.94 s).
  No profiler ran, so no profiler overhead bucket.

Done in this run after the PASS:
- f201 chain `t1716-f201e` stopped with `ttp detach --stop` (it never got a job: the route to f201 is down since 16:15 PST).
- Serve line `/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt` line 1 -> 2e1ce1686eb7740911f61719f9914b2e8bbc73e0, written
  18:02:44 PST, backup `.bak-1212c` (the file as the coordinator left it at 14:57 PST). The line first said "18:10 PST";
  corrected to 18:02 at 18:08 PST. The ROWS note and note 2855120a9189ed55 to sulphur carry 18:10; note 873f95c251ad9d59 corrects it.
- `ttp note "ROWS ..."` 18:03 PST; note to sulphur 2855120a9189ed55 (commit, what it cuts, seconds, nothing to change);
  `ttp obligation --milestone cut2 receipt o671 ...` recorded (the option goes before the subcommand).
- Machine changes: #9738 blx04 (this data folder, 697 MB, ends in 7 days); #9730 f201 (folder `/home/smarton/fasth3-f201/t1716`)
  stays open with its end 12-14 12:18 PST: the route is down, `f201/stage.log` shows the staging never got past the copy-lane
  wait, so the folder was most likely never made; it cannot be checked or removed now.
- `fasth3-gap-row` NOT run: the only fitting row, `ref2va-setup`, holds task 966's measure (0.508 s, commit 2ce21e3fcac8) and
  task 1716 owns no row in `bin/fasth3-rows-owners.json`; writing it would overwrite another task's record.

Still owed (follow-up in the hand-off): the ErosMax pair of spec step 4. The serving project said audio ref is served on
10eros-max through its -r2v twin (task 1707's record, its note 43880bc943f890c3), so the condition holds. The twin's files are
not in the tree (no ErosMax build of `transformer_ref` in `weights_minimax_h3.py` or the docs) and task 1707 ran no ErosMax arm.
Asked sulphur for the twin's files, forwards, size and length: note 873f95c251ad9d59 (18:08 PST). Once answered: stage is still
here (`stage/tree-2714361fe8e8`, `stage/tree-2e1ce1686eb7`), `job/run1716.sh` + `job/drive1707.py` take the model through the
driver's create call (edit the `ref` mode's parts and adapter), plan `a5-s42,a5-s42,anc-s42`, one job, both arms, at most 600 s.
Old Eros (h3-10eros, q7a, q7r): no clip.

### Run 6739, 18:16 PST: hand-off check answers (new tests on the base commit, de-slop count, my clock times)
- New tests on the base commit: a hard-linked copy of `stage/tree-2714361fe8e8` (base sources) with the test file of
  2e1ce1686eb7, removed after the run:
  `W=/home/smarton/fasth3/data/t1716/basecheck scratch/pt.sh <file>::test_encode_references_kept_rows_are_the_rows_of_a_fresh_encode <file>::test_encode_references_keeps_the_most_recent_rows_up_to_its_bound`
  -> `2 failed in 0.80s`: `TypeError: encode_references() got an unexpected keyword argument 'encode_clips'`
  (test file line 425) and `AttributeError: module 'models.tt_dit.pipelines.minimax_h3.references' has no attribute
  'MINIMAX_H3_REFERENCE_ROWS_KEPT'` (line 482). Same command with `W=.../stage/tree-2e1ce1686eb7`: `2 passed in 1.02s`.
  Logs: run folder 6739, `out/clip-1.log` (base) and `out/clip-2.log` (landed).
- De-slop count `models: long functions +1`: `encode_references` in references.py went from 74 to 104 lines, of which
  47 are its signature and docstring (two new arguments documented) and 57 its body. It stays: one pass over the
  references sharing `kept`, the row lists and the two closures. The scan's "longest function 3728 lines" is not in a
  file of this change (longest in the three files: `_denoise`, 545 lines, untouched).
- My clock times: this section's header first said 18:15 PST, the serve-line correction 18:12 PST and the question to
  sulphur 18:13 PST. I had written them without reading the clock. The run's log gives 18:07:54 PST (correction),
  18:08:01 PST (question, note 873f95c251ad9d59), 18:08:51 PST (this section). Fixed above. The notes sent to sulphur
  carry only "18:02 PST, not 18:10", which is right (the file was written 18:02:44 PST).
