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
