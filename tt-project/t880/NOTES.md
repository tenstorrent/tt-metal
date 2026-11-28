# t880: ship the 10Eros-Max Sol preset that keeps audio level with dense

State at 17:20 PST 2026-11-27 (run 3247). Resume here; do not redo what is listed as done.

## Done
- #863's hand-off read: the arm level with dense is 3 dense steps (its d3): after sulphur's export, fox -1.0/-0.4 LU
  against dense (dense seed spread 0.86 LU), card13 (2 dense steps) -2.9/-7.4 LU. The mask already keeps every pair
  with an audio token (probe 1.000); the cause was the count of dense steps, so there was no mask change to take.
- Code on branch `ttp/t880-ship-the-sol-preset-that-keeps-audio-lev`, stacked on #821's head 421b7614fb9
  (#821's preset table is not on ltx-rt yet):
  - 3db42b2d217 `SOL_PRESETS["10eros-max"] = SolSchedule(tau=1.13, dense_steps=3, dense_layers=0)` + tests
  - 086ce4e995d test only (review): `H3_SOL_DENSE_STEPS=2` gives the card's setting back
- CPU: test file 50 passed (`state/runs/3247/out/clip-5.log`); on 421b7614fb9's policy.py the preset test fails
  (`dense_steps: 2 != 3`). `ttp checks --target origin/ltx-rt` passed on 3db42b2d2177 (4 checks); rerun on
  086ce4e995d started 17:15 PST (`ttp checks --result tt-project/state/runs/3247`).
- `ttp slop --diff 421b7614fb9..HEAD` rc 0; opus ponytail review: no block; its should + nit are 086ce4e995d.

## Running: chain880 (detached, pid in state/runs/3247/detached.json)
- `chain880.sh`: `line 158 4 0,1 2` then `line 243 4 0,1 1`; each job is `run880.sh <frames> <seeds> <reps>` through
  `blx04-submit.sh` (preemptable, 600 s, one model load, a rerun resumes from results.jsonl). Two lengths are two
  jobs: a process keeps one clip length (audio decoder trace).
- Arms as blocks (fasth3_ab.plan; every block behind a cold and a warm untimed clip): dense, card13
  (`H3_SOL_ATTN=1 H3_SOL_PRESET=10eros-max H3_SOL_DENSE_STEPS=2`), preset (`H3_SOL_ATTN=1 H3_SOL_PRESET=10eros-max`).
- Results: `/home/smarton/fasth3/data/t880/out/f158|f243/results.jsonl`, clips `<arm>/fox_s<seed>.mp4|.npy`,
  job logs `batch/run.log`; chain log `tt-project/state/runs/3247/chain880.log`, per-job lines `chain880.results`,
  end marker `chain880.done`.
- Done check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/3247/chain880.rc`.
- If a line stopped ("made no progress", a failed job): quote the job log's last 20 lines and first error line,
  fix, relaunch the same driver: `ttp detach chain880 --idle-ok "waits on the blx04 broker" -- bash tt-project/t880/chain880.sh`
  (it adopts recorded jobs; finished timed gens are skipped).

## Next (after the chain)
1. Per length: `python3 tt-project/t880/fasth3_ab.py table <results.jsonl>`; then
   `... table <results.jsonl> --reconcile dense preset forwards,set-up | tt-project/harness/bin/fasth3-reconcile`
   (and `dense card13`). Report ms per forward (dense / sparse), set-up, decode device and joining apart, whole clip,
   the residue named, host load and free memory.
2. Audio: copy `tt-project/t863/export863.py` + `audio863.py` to t880 with OUT at `/home/smarton/fasth3/data/t880/out/f<frames>`
   and arms dense, card13, preset; run `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I <script>`: LU after
   sulphur's export and before its lift, range, clipping, for dense and each arm.
3. Video: `tt-project/harness/bin/fasth3-score --list FILE` on the timed clips (dense vs preset); side-by-side look;
   page under `/home/smarton/fasth3/private/sol-audio-preset/`.
4. Landing: needs #821's stack on ltx-rt first (`landed:#821`). Then rebase onto origin/ltx-rt, rerun the test file
   and `ttp checks --target origin/ltx-rt`, hand off for the daemon's review, which lands with `ttp push` after one
   standard e2e on the exact landing head.
5. After landing: `ttp note --to sulphur` (commit, `H3_SOL_ATTN=1 H3_SOL_PRESET=10eros-max`, cost, Sol off by default);
   `ttp obligation receipt o93` and `o165`.

## Known
- 10Eros-Max is picked by `H3_SOL_PRESET=10eros-max` only (no detection): `H3_SOL_ATTN=1` alone runs the generic
  schedule (tau 1.0, 2 dense steps, 2 dense layers). Sulphur sets both and no other `H3_SOL_*`.
- #863's cost of the third dense step at 6 s: +0.30 s a clip against card13 (denoise 6.686 -> 6.986 s; dense 8.480 s).
- Commits need `SKIP=check-models-do-not-import-tests` (an LTX file fails that hook; not ours to touch).
