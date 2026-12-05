# Task 1355: trace the learned upscaler of the two-pass recipe (order o497)

State at 10:25 PST 12-05 (run 4882). Times PST.

## Done
- Code on branch `ttp/t1355-trace-the-learned-upscaler-of-the-two-pa`, base origin/ltx-rt 91179de6a19a, code only
  (241 added lines, under 400):
  - a7c3172462d0 the learned latent upscaler replays one trace per input shape (key: latent shape + target size);
    a capture that fails logs one line and that shape runs eager from then on, never an error.
    Off switch, read at each request: `MINIMAX_H3_LOWRES_UPSCALER_TRACE=0` (eager). Default: traced.
  - dca74c60578d no refine noise is drawn for a request whose first pass does not run.
- CPU: 100 tests pass on the head (/tmp/t1355/tests1.log); on base 91179de6a19a the new tests fail
  (6 failed + 1 import error of test_lowres_steps, /tmp/t1355/tests-base2.log). `ttp checks` 4 of 4 passed on
  dca74c60578d (run 4882; it does not collect test_latent_upscaler_minimax_h3.py, which I ran myself).
  Opus review: pass, no blocking finding (state/runs/4882/ponytail.json). Slop: models magic +2.
- Drivers in tt-project/t1355/ (tp-commits b1c60a92f4b1, 0b1ab5e5bc3a). Data: /home/smarton/fasth3/data/t1355
  (ledger entry 7417 on blx04, ends 12-12).
- This run had TTP_NO_DEVICE=1 (task record has no device tag) although the spec orders a broker job:
  blx04-submit.sh refused 3 times; the chain now submits under `ttp lock blx04-device --` (the harness's route).
  missing-entry note filed.

## Running
- Chain `chain1355b` (detached, run 4882): blx04 job 011, submitted 10:00 PST, place 4 in line at 10:19.
  Log tt-project/t1355/a.log, state a.state, done marker a.done. One 570 s job, label srv (decode overlap 64 for
  every arm), tree dca74c60578d. Blocks: 3+1 Euler fl (f3r1-2e), 4+1 lcm fl (f4r1-2p), 8+3 lcm start picture
  (f8r3-2p); per arm eager warm-up, eager seeds 44 and 42 (.old1), traced warm-up, traced seeds 44 and 42 (.new1).
  Exit 7 = budget ran out, the chain submits one resume job.
- Wake check: `ttp detach --check .../state/runs/4882/chain1355b.rc`.

## Next steps (the wake that reads the job)
1. `tail -5 tt-project/t1355/a.log`; a failed job: last 20 log lines + first error line before any cause.
2. `python3 -I tt-project/t1355/table1355.py /home/smarton/fasth3/data/t1355/out/srv/renders.jsonl | head -80`
   - `_learned_upscale` old against new per arm (job 755: 0.300 s eager); clip time old against new.
   - same output: f4r1-2p against job 755 (seed 42 ca586b31a1c53acc / ac31f7a1 / 38ecb0b53fc51685; seed 44
     3d6fd43c0400a8ef / f8946e8b / 309f34522612574c); f3r1-2e against tree f08d45a1ebf1 (seed 42 4bbaf901225284c8 /
     5dc961cf; seed 44 05ff5d6955c95367 / 06535569; sound not held: not checked); old against new for all.
   - bits differ: task 1316's quality rows (perframe.py BOX=100,330,320,240 MARGIN=16, python3 -I), go only if
     no row is worse.
3. `FIRST:` note: upscale and clip seconds before/after; the eager 3+1 Euler arm on dca74c60578d (base
   91179de6a19a) with its stage split beside 7.10 s on f08d45a1ebf1; overlap 64 for every arm; equal output or not.
   `fasth3-reconcile bucket "learned upscale" <ms> 1 <saving ms> "task 1329 job 755"`.
4. `ttp note --reply c48ad649b0568ffd "..."` to sulphur (first line names our note f17a7231734021ee): eager and
   traced 3+1 Euler seconds on the ltx-rt tip. Ends `[Authored by AI]`.
5. Landing: `git fetch origin ltx-rt`; if still 91179de6a19a: `ttp push --detach` of dca74c60578d from the worktree
   (the job's .new clips are the e2e on that exact head). If ltx-rt moved: rebase the two commits, CPU tests,
   `ttp checks --detach`, and say the e2e ran on the pre-rebase head unless the moved files touch the pipeline.
6. After the landing: `ttp note "landed: <sha> ..."`; `ttp note --to sulphur` (commit, seconds saved per two-pass
   clip, off switch, warm one request of each two-pass shape per worker after load so the trace exists);
   `ttp obligation receipt o497 "<evidence>"`. fasth3-gap-row: the gap table (t879) is the 8-forward text clip;
   its `low-res` row belongs to other tasks: not run unless the saving belongs there (say so).
7. result.json: cells trace-code, cpu-tests, job-ab, same-output-proof; message for the chat; context_gaps: the
   task record lacked the device tag.
- o497: progress recorded 10:00 PST; next due by 12:00 PST (`ttp obligation progress o497 "<evidence>"`).
