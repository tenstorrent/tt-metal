# t962 notes (updated 2026-11-28 04:40 PST, run 3422)

Task: H3 warm-up covers the default-on low-res first-step cells. Order key o176.

## State
- Land branch `ttp/t962-h3-warm-up-covers-the-default-on-low-res-land` at 41bf5c01dc20 = origin/ltx-rt bc3430de84e +
  a274788be1f (warm-up loop, `lowres_default_requests`, digest cache, scale-alone log, docstring) +
  41bf5c01dc2 (test fix of the lean review). The task worktree is checked out on it and must stay clean there until
  the landing job has ended. This branch (the task's own) is the land head plus this notes commit.
- Host tests on 41bf5c01dc20: test_lowres_steps_minimax_h3.py and unit/test_h3_audio_ccl_preparation.py, 48 passed,
  15 subtests. `ttp checks --target origin/ltx-rt` started 04:35 PST on it (run dir `checks.rc`).
- Lean review: pass (run dir `ponytail.json`, head 41bf5c01dc20; reviewed as f2c1638334c9, rebase patch-identical).
- Device proof: chain962c (run dir `e2e/chain962c.{state,log,results,done}`), one blx04 broker job per model on
  41bf5c01dc20: eros = job 067, then hyperflow. Results: /home/smarton/fasth3/data/t962/out/41bf5c01dc20/{eros,hyperflow}/
  results.jsonl (one `warmup` line, then one line per served request), batch/run.log, batch/run.last.log.
  The driver's warm-up is cut to fit one 600 s job: five-rung ladder, 6 and 10 s audio lengths, no keyframe images,
  VAE canvas warm skipped. Job 058 (whole start-up warm-up, old head) timed out at 555 s inside the audio warm.
  Job 066 (f2c1638334c9, before the rebase) was cancelled while queued.
- Landing: detached job land962 (run dir `land962.log`, `land962.rc`; script `e2e/land962.sh c 41bf5c01dc20`) waits
  for the chain, checks both jobs and every default cell (+0 programs, 0 captures), then `ttp push --detach`, waits
  for it, and posts `ttp note "landed: ..."` and o176 progress. It writes `e2e/land962.sha` (sha and time).

## Next step (the wake after land962 ended)
1. `cat <run 3422>/land962.rc; tail -30 <run 3422>/land962.log`.
   - rc 0: landed. Send the one note to sulphur (sha; its worker calls create_pipeline(warmup=full), true only with
     H3_WARMUP=full, so on its default path the tree warmup() does not run: HyperFlow's cells are covered by its own
     9-point warm requests, 10Eros-Max 6 s at 4 forwards needs `for r in pipeline.lowres_default_requests():
     pipeline(prompt, seed=0, **r)` after its warm requests or keeps the stopgap; added warm-up seconds = `loop_s`;
     the question on HyperFlow's video shift, audio shift, adapter strength: rows judged at 12.0, 3.0, 1.0).
     Then `tt-project/harness/bin/fasth3-gap-row low-res 0 <sha> 962`, `ttp obligation receipt o176 "..."`,
     publish this branch (`ttp push --own --detach` from it), write the done hand-off.
   - rc 3: a device job failed or a cell compiled: quote the job's last 20 log lines and first error line. If the
     warm-up still does not fit 600 s, fall back: `warmup=False`, the driver runs `lowres_default_requests()` itself
     as a server would, then the first served requests.
   - rc 4: the push did not land: read its output in land962.log; rebase the land branch if it conflicted.
2. Remove /home/smarton/fasth3/data/t962 when done (ledger entry 6551 on blx04).

## Update 2026-11-28 05:52 PST (run 3446)
- land962 rc=3, nothing pushed. Job 067 (eros, 41bf5c01dc20): pytest timeout 555 s inside warm-up, 0 requests, kernel cache 69.6% hits. Job 078 (hyperflow, 41bf5c01dc20): load 86.5 s, warm-up 407.7 s (low-res loop 27.3 s, +23 programs, 0 captures), 1 served request, stopped 22 s short of hf-6s-8f.
- origin/ltx-rt moved to 2ce21e3fcac (10 commits; Sol defaults, prompt-window fix). Not rebased yet.
- Budget ran out. Next: the continue follow-up in run 3446 result.json: rebase, proof jobs in the fallback shape (warmup=False, lowres_default_requests() loop, then each cell served once), lean check, checks, push, notes.
