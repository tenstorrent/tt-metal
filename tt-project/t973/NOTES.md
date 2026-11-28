# t973: land #962's low-res warm-up (device proof in a shape that fits 600 s, then push)

State 2026-11-28 06:25 PST (run 3451).

- Landing head: c3ea38345902 on branch `ttp/t973-continue-land-962-low-res-warm-up-device-land` = #962's two code
  commits (a274788be1f, 41bf5c01dc2) cherry-picked onto origin/ltx-rt 2ce21e3fcac8; `git range-diff` marks both '='.
  Diff +57 -4 in 3 files. The worktree `tt-project/worktrees/t973` is checked out on it and must stay clean until the
  push (land973.sh checks it).
- Host tests on it (exact ids, env of worktree t889's build): `test_lowres_steps_minimax_h3.py` and
  `tests/unit/test_h3_audio_ccl_preparation.py`: 48 passed, 15 subtests. The new test fails 3 of 3 on the base
  (`AttributeError: ... no attribute 'lowres_default_requests'`).
- `ttp checks --target origin/ltx-rt`: 4 checks passed on c3ea38345902 (run 3451 `checks.log`).
- Lean check (one fresh opus subagent, tt-ponytail-review): no findings, "Ship." Verdict in run 3451 `ponytail.json`.
- Device proof: the files here are copies of run 3451's `e2e/` (the running chain uses those). Job shape
  (`drive_t973.py`): pipeline with `warmup=False`; `base` = the full-resolution request of each default cell
  (`MINIMAX_H3_LOWRES_STEPS=0`); `loop` = `for r in pipeline.lowres_default_requests(): pipeline(TEXT, seed=0, **r)`
  (twice on a traced denoise) = the added warm-up seconds; `served` = each default cell once (seed 1): must add 0
  programs and 0 trace captures and log a low-res line; then the off cell (10Eros-Max 10 s at 4 forwards): no
  low-res line. One line per call in `/home/smarton/fasth3/data/t962/out/c3ea38345902/<plan>/results.jsonl`.
- Chain `chain973a` (detached, run 3451 `chain973a.log/.rc`): plans `eros` then `hyperflow`, one 600 s preemptable
  blx04 broker job each, up to 3 jobs a plan. Its files: `/home/smarton/fasth3/data/t962/chain973/chain973a.*`.
  Job 086 (eros) queued 06:16 PST behind jobs 084 and 085.
- Landing: detached `land973` (run 3451 `land973.log/.rc`; `land973.sh a c3ea38345902`) waits for the chain, runs
  `proof973.py` (writes `chain973/proof-c3ea38345902.json`), waits for `e2e/go-c3ea38345902` (created 06:22 PST:
  checks and lean check passed), then `ttp push --detach`, and on the landing posts `ttp note "landed: ..."`, the
  note to sulphur (`note973.py`), `fasth3-gap-row low-res 0 <sha> 962` and the o176 receipt. What it did is in
  `chain973/land973.posted`, the sha in `chain973/land973.sha`.

## Next step (the wake after land973 ended)
1. `cat <run 3451>/land973.rc; tail -30 <run 3451>/land973.log; cat /home/smarton/fasth3/data/t962/chain973/land973.posted`.
   - rc 0: landed. Do what `land973.posted` lacks (note to sulphur, gap row, o176 receipt). Copy the proof numbers
     here and into the hand-off.
   - rc 3: a job failed, a cell compiled, or the head moved: quote the failed job's last 20 log lines and first error
     line (`out/c3ea38345902/<plan>/batch/run.last.log`). A plan that ran out of time three times: run the one-cell
     plans (`eros10off`, `hyperflow10`) in a new chain name. Never a bigger timeout.
   - rc 4: the push did not land: read its output in land973.log; rebase the -land branch if it conflicted (device
     jobs stand under the 05:00 PST rule unless a landing edits the warm-up functions).
2. Remove `/home/smarton/fasth3/data/t962` and `ttp machines change close 6551`.
3. Switch the worktree back to the task branch; write the done hand-off.

## Not checked (say so in the hand-off)
- The served request of the proof uses the warm-up prompt (other seed). Whether a much longer prompt puts the low-res
  stage on another rung, and so still compiles, is not checked.
- The host test proves `lowres_default_requests()`; that `warmup()` calls it is shown by the audio unit test's stub
  and by job 078's warm-up line (head 41bf5c01dc20: loop 27.3 s, 2 requests, +23 programs).
