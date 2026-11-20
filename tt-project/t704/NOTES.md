# t704: why blx06 jobs 757 and 760 failed, the fix, the chains (notes for the next run)

## Cause (from reads; a driver fault in both drivers, not an ltx-rt regression)
- Both drivers build the pipeline with `warmup=False`, as sulphur does, but skipped the audio trace guard
  sulphur installs on every build it serves: `_h3_guard_audio_trace(pipeline)`,
  `/home/smarton/sulphur/ltx-server/ltx_server/worker.py:742` (comment at 739-741 names the same error).
- Without it the first clip captures the audio decoder trace and keeps it. A later clip of another mode or
  length allocates buffers under that live trace, and the trace's replay overwrites them. tt-metal warns of
  this in both logs: `Allocating device buffers is potentially unsafe due to the existence of an active trace`
  (allocator.cpp:139).
- Job 760 (chain702 hifi2.1.2), `/home/smarton/fasth3/data/t702/out_hifi2/hifi2.log`: t2v clips pass, the
  first fl2v clip passes, the next one fails `RuntimeError: 618 of 2016 video conditioning rows changed during
  denoising` (`pipeline_minimax_h3.py:3528`). Same pattern as worker.py's guard docstring ("the first
  reference clip passed, every later one was noise").
- Job 757 (chain701 cold), `/home/smarton/fasth3/data/t701/out_cold/run.log`: w, a0, a1, b2 pass; c4 (the
  first clip of another length, 209 frames) raises `RuntimeError: audio CCL is not prepared for this
  decoder/shape; warm before capture` (`models/tt_dit/models/audio_vae/vocoder_ltx.py:497`).
- Job 756 (chain702 hifi2.1.1, exit 0, no `complete`): the driver's own room check stopped it before
  fl2v_warm (it asked for 300 s; a warm clip takes about 22 s). Inferred: its log was overwritten by 760.
- Between sulphur's served e0812fb0b0d and ba46fbe2627 no commit touches `pipelines/minimax_h3`, the VAE or
  `transformers/minimax_h3`. sulphur's serving cannot hit this: its guard is on for every build.

## Fix (commit e68c64a6641 on fasth3-opt; drivers only, nothing lands)
- `tt-project/t704/h3_serving_guard.py`: worker.py lines 1231-1456 of ltx-server 84a47672f7b1, unchanged.
  Copies in `tt-project/t701/` and `tt-project/t702/`.
- `test_t701_drive.py` and `test_t702_drive.py`: `_serving_guard(pipeline)` right after `create_pipeline`
  (loads the copy, installs the guard, asserts it installed, prints `[t70x] audio trace guard installed`).
- `test_t702_drive.py`: the warm-clip room check asks for 150 s, not 300 s (job 756).
- Staged on blx06 at the same paths at 03:49 PST 11-20 (sha256 equal on both hosts), before job 764 started.
  blx06 change ledger #5617.

## Chains (both drivers never ended, so no relaunch was needed; they pick the fixed driver up per job)
- chain702 (`tt-project/t702/chain702.state`): `hifi2.1.3` = job 764, the first device run of the fix. Then
  lofi.1.x, hifi2x.1.x, the compare. Exit 21 means hifi2 failed three times: the fix did not hold.
- chain701 (`tt-project/t701/chain701.state`): `cold2` is retried every 300 s (40 tries, the last about
  06:40 PST) while a FastH3 job is queued. Then base, new, the compare. Exit 41 means cold2 failed too.
- blx06's queue alternates one sulphur yield guard (about 9 min) and one tenant job, so each FastH3 job
  starts about 15-20 min after the one before. Six jobs left at 03:55 PST: likely done by about 06:15 PST.
- blx04 reboots about 07:00 PST and kills both chain drivers. If a done marker is missing after it, relaunch:
  `ttp detach chain701 --idle-ok "waits on the blx06 broker" -- bash tt-project/t701/chain701.sh`
  `ttp detach chain702 --idle-ok "waits on the blx06 broker" -- bash tt-project/t702/chain702.sh`
  (chain_job adopts the recorded jobs).
- A chain that ended on a failed arm (21, 22, 41-43) adopts those failed rows on relaunch. To rerun the arm,
  first write the state file again without that key's rows (temp file, then rename), then relaunch.

## With the guard the t701 expectations change
- `t701/NOTES.md` "Expected in the new arm" assumed no guard. Now the audio decode of each clip is untraced,
  a capture or a replay as the guard decides (`PERF|audio_trace_*` lines in `run.log`), and a clip whose
  shape, length or device memory changed drops the trace first. The byte compare of the arms still stands:
  both arms run the same guard. If only an audio sha256 differs, compare the arms' `PERF|audio_trace_*`
  lines before blaming the cache.

## 04:20 PST 11-20: the fix holds on device (job 764)
- blx06 job 764 (chain702 hifi2.1.3): completed, exit 0, `complete=yes`, 32 chips, 311.7 s. Its log has
  `[t702] audio trace guard installed`, 14 `[t702] gen` lines and `1 passed in 294.45s`.
- chain702 went on to `lofi.1.1`; chain701 is on `cold2` (try 11). Both drivers never ended, so nothing was relaunched.
- The staged t701 driver on blx06 matches blx04's (md5 57b2490c...) and installs the same guard file as t702.
- Both submits now wait for the shared lock `blx06-device`, held by Quad #13447 since 04:00 PST (its job 767 is
  queued behind sulphur's yield guard 766). Both passed the "no FastH3 job queued" check before waiting, so
  two FastH3 jobs may sit in the broker queue at once when the lock frees. The broker still runs them one at a time.
- chain701's result lines (`cold2: blx06 job ...`, `compare rc=`) go to `t701/chain701.results`, not
  `t701/chain701.log`. #703's start gate greps the log, so the coordinator was told to re-point it (`ttp note`).

## Next step
The task waits on chain701's end: `ttp detach --check tt-project/state/runs/2731/chain701` (or 08:00 PST).
`t704/onpass.sh` then writes the done hand-off if `chain701.results` has a `compare rc=` line.
If it wakes the task instead:
1. chain701 stopped with exit 41-43: read the failed job's `run.log` under `/home/smarton/fasth3/data/t701/out_<job>/`
   on blx06 (`bash tt-project/t701/blx06-sh.sh '<cmd>'`), first error line and last 20 lines.
2. chain701 is gone with no `chain701.done` (blx04 rebooted): relaunch it,
   `ttp detach chain701 -- bash tt-project/t701/chain701.sh`. It adopts the jobs in `chain701.state`.
   chain702 is #702's to relaunch.
3. Still running at 08:00 PST: report the queue state and wait again.
