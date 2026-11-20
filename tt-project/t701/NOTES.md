# t701: 10Eros H3 denoise preamble cache (notes for the next run)

Worktree `tt-project/worktrees/t701`, branch `ttp/t701-10eros-h3-cache-the-denoise-preamble-by-`,
based on origin/ltx-rt ba46fbe2627 (checked 2026-11-20 02:09 PST: still the tip).

## Build
- `ttp detach build701 --cores 32 -- bash tt-project/t701/build701.sh` (run 2731).
  Done marker: `tt-project/t701/build701.done` (exit code), built commit in `tt-project/t701/BUILD_COMMIT`.
- ltx-rt's C++ moved since e0812fb0b0d (3 files, none in denoise), so t697's tree is not reused.

## Design (decided)
- The cache is the existing StateTensors: per rung (`_BucketState`: rope cos/sin, adaln, tile map,
  tsi, assembly idx) plus the three shared index tensors (`_tt_logical_n`, `_tt_video_out_idx`,
  `_tt_audio_out_idx`). No new device buffer.
- Key (`shape key`): sha256 of the layout's tensors + cond row counts, rung, condition_spec, caps,
  v_target, a_target, the mixed-tiles env value. One key per rung state, one for the shared tensors
  (rungs share them, so they carry their own).
- On a hit both the host build and the upload are skipped. On a miss: key cleared first, set last.
- Trace safety: a replay may overwrite any buffer allocated after that trace's capture. The audio
  decoder trace is kept (MINIMAX_H3_RECAPTURE_KEEPS_AUDIO default 1) when a new rung binds, so a
  buffer bound then can be overwritten by the audio replay; today's per-request upload heals it.
  So `StateTensor` records at each (re)bind whether any trace was captured (`live_tracers()` / `trace_captured`);
  a hit is honoured only when every tensor of the group was bound with no trace live.
  With sulphur's warmup every rung is bound before any trace is captured, so all are safe.
- Weights reload: `_prepare_transformer` drops the cache when it actually loads (`not is_loaded()`).
  Non-coresident presets reload per request, so they never hit (today's behaviour).
- Hit-rate limit: the layout depends on the prompt's token count (text rows shift the media clock),
  so only a repeat of the same token count on the same canvas hits. Say so in the hand-off.

## Device test (blx06 broker, one arm per job, -t 1400 --preemptable)
- Driver set in this folder, adapted from `tt-project/t697/`: `run701.sh <cold|base|new>`,
  `test_t701_drive.py`, `blx06-submit.sh`, `blx06-sh.sh`, `env701.yaml`, `stage701.sh`,
  `chain701.sh`, `compare701.py`, `arm/{base,new}/` + `arm/{base,new}.sha256`, `COMMIT`.
- One tree on blx06 (`worktrees/t701`, rsync of the worktree at COMMIT). Each job installs its arm's
  three source files (tracing.py, packing.py, pipeline_minimax_h3.py) from `arm/<arm>/` and checks
  their sha256; the job's exit puts the new arm back. Same build, env and caches for both arms.
- Data on blx06 and blx04: `/home/smarton/fasth3/data/t701` (`out_<job>`, `jit`, `dit_cache/eros` =
  hardlink copy of t697's). blx06 staging is in the blx06 change ledger.
- Shapes: A = served request (243 frames, 1344x768); B = same canvas, longer prompt; C = 209 frames.
  Plan, same in both arms: w:A:100, a0..a3 (A seeds 0-3), b2:B:2, a0r:A:0, c4:C:4, a0s:A:0, c5:C:5,
  a1r:A:1, c4r:C:4. The cold job (new arm) runs w, a0, a1, b2, c4, c5 to fill the kernel cache.
- The preamble stamps are wrappers the driver installs (nothing in the tree). Each gen_<tag>.json has
  wall, sections, steps, preamble_s, stamps, rung_rebuilt, index_rebuilt, video/audio sha256.
- Expected in the new arm (driver uses warmup=False): a0..a3 reuse everything; b2 and a0r rebuild in
  place; C binds under the live audio trace so it never reuses, and from c4 on the shared index
  tensors are rewritten per request; a0s and a1r still reuse the rung part.
- Chain: `ttp detach chain701 --idle-ok "waits on the blx06 broker" -- bash tt-project/t701/chain701.sh`.
  It runs cold, base, new (each once more as <name>2 if it left no `complete` marker), fetches
  `out_<job>` to blx04, then writes `compare.txt` (exit 0 = all sha256 equal) and
  `data/t701/out_new*/a1_t3s.png`. Done marker `chain701.done`; job ids in `chain701.state` and
  `chain701.results`.
- After a blx04 reboot (planned about 07:00 PST 2026-11-20): relaunch the same command; chain_job
  adopts the recorded jobs.

## State
- Code: 80f95488283 (one commit on ba46fbe2627), 5 files. CPU tests by exact id pass: 6 new
  (`models/tt_dit/tests/unit/test_minimax_h3_shape_cache.py`), packing and trace-release ids.
- Not pushed with `ttp push` (target is ltx-rt through the review, no_push in the hand-off).
- Device jobs: see `chain701.results` (job ids) and `compare.txt` (results).

## Resume (2026-11-20 02:17 PST; budget spent, so the wake does only this)
- Waiting on `chain701` (detached from run 2731): cold, base, new on blx06's broker, then the compare.
  Done marker: `tt-project/t701/chain701.done` (the chain's exit code); detach rc:
  `tt-project/state/runs/2731/chain701.rc`. Broker job ids: `tt-project/t701/chain701.state` and
  `chain701.results` (one line per job: id, status, exit, complete marker, chips after).
- When it ends, read `tt-project/t701/compare.txt` (the chain wrote it). To rerun the compare:
  `python3 tt-project/t701/compare701.py /home/smarton/fasth3/data/t701/out_base /home/smarton/fasth3/data/t701/out_new`
  (use `out_base2` / `out_new2` if `chain701.results` says the rerun was the one that completed).
- Expected: chain exit 0; last line of compare.txt `bit-identical across arms for all 12 requests: yes`;
  rows a0..a3 show `0 0` (nothing rebuilt in the new arm) and a lower preamble in the new column;
  the line before the last gives the mean clip and preamble times of both arms for those requests.
  Video `/home/smarton/fasth3/data/t701/out_new/a1.mp4`, still `.../out_new/a1_t3s.png`.
- Then hand off: compare passes -> done with commit 80f95488283, the job ids, the compare result and
  the time saved per clip as logged (cells: cold, base, new, compare). A job or the compare fails ->
  failed, with the error (last 20 log lines of `data/t701/out_<job>/run.log`, first error line). No debugging.
- Chain exit codes: 40 chip count changed (stop, tell the coordinator), 41/42/43 cold/base/new did not
  complete twice, 1 a sha256 differs. If blx04 rebooted under it (no done marker, chain not running):
  relaunch `ttp detach chain701 --idle-ok "waits on the blx06 broker" -- bash tt-project/t701/chain701.sh`.
- Also pending from run 2731: `ttp checks --result tt-project/state/runs/2731` (the 10 exact CPU test ids
  on 80f95488283) and `tt-project/state/runs/2731/slop701.log` (ttp slop on the diff).

## 2026-11-20 03:55 PST, from #704: job 757 failed on a driver fault, fixed
- Cause and fix: `tt-project/t704/NOTES.md`. The driver now installs sulphur's audio trace guard
  (`h3_serving_guard.py` here) right after `create_pipeline`, as sulphur's worker does on every build.
- "Expected in the new arm" above assumed no guard. With it each clip's audio decode is untraced, a capture or
  a replay as the guard decides (`PERF|audio_trace_*` lines in `run.log`), so which requests reuse may differ.
  The byte compare still stands: both arms run the same guard. If only an audio sha256 differs, compare the
  arms' `PERF|audio_trace_*` lines before blaming the cache.
- The chain was not relaunched: its driver never ended and `cold2` runs the fixed driver.

## Result (2026-11-20 06:00 PST, run 2755): bit-identical yes; head cdb45996201
- chain701 ended rc 0. blx06 broker jobs: 757 cold (failed, driver fault, see below), 771 cold2, 781 base
  (ltx-rt ba46fbe2627), 794 new (80f95488283). 32 chips after each. `chain701.results`, `compare.txt`.
- Byte compare: all 12 requests have the same video and audio sha256 in both arms (`compare.txt` lists them;
  the sha256 is of the output frames and samples, `_digest` in `test_t701_drive.py`). a1: video 67bbd58986…,
  audio d361c04369….
- Preamble, requests that reused everything in the new arm (a0-a3): base 0.231/0.370/0.389/0.202 s (mean
  0.298), new 0.130/0.139/0.125/0.121 s (mean 0.129). Clip wall a1-a3: base 11.18/11.18/10.97, new
  10.97/10.96/10.93 s (a0 is 14.4 s in both arms, the first clip after the warm-up). Steady step time is
  unchanged (2254-2257 against 2250-2258 ms).
- A request whose shape differs from the last one on its rung rebuilds as before (b2, a0r, c4, a0s, c5):
  preamble 0.14-0.39 s base, 0.15-0.29 s new, no gain. The base preamble itself swings 0.14-0.39 s.
- Hit-rate limit, unchanged: the shape includes the prompt's token count, so only a request with the same
  canvas, frame count and token count as the last one on that rung reuses.
- Video `/home/smarton/fasth3/data/t701/out_new/a1.mp4`, still at t=3s `.../out_new/a1_t3s.png` (looked at: a
  fox walking on snow, no fault).
- Job 757: `RuntimeError: audio CCL is not prepared for this decoder/shape; warm before capture`
  (`data/t701/out_cold/run.log:1026`). The driver lacked sulphur's audio trace guard (#704); 771 ran the fixed one.
- cdb45996201 (test only, on 80f95488283): `test_ltx_prompt_handoff.py` execs `StateTensor` alone, and
  80f95488283 made it call `live_tracers()`, so 3 tests raised NameError. The stub now loads `live_tracers`.
  The three device-tested files are unchanged. With #706's 5da8a9af63e on a scratch copy,
  `ltx-unit-tests.sh` gives 180 passed, 0 failed; `ltx-ref-tests.sh` 127 passed; the 10 exact ids pass.
- Not pushed. Review #703 lands the branch on ltx-rt; it needs #706's fix on ltx-rt first.
