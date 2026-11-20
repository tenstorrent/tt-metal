# t701: 10Eros H3 denoise preamble cache (notes for the next run)

Worktree `tt-project/worktrees/t701`, branch `ttp/t701-10eros-h3-cache-the-denoise-preamble-by-`,
based on origin/ltx-rt ba46fbe2627 (checked 2026-11-20 ~02:40 PST: still the tip).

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
  So `StateTensor` records at each (re)bind whether any trace was live (`Tracer._traces_live`);
  a hit is honoured only when every tensor of the group was bound with no trace live.
  With sulphur's warmup every rung is bound before any trace is captured, so all are safe.
- Weights reload: `_prepare_transformer` drops the cache when it actually loads (`not is_loaded()`).
  Non-coresident presets reload per request, so they never hit (today's behaviour).
- Hit-rate limit: the layout depends on the prompt's token count (text rows shift the media clock),
  so only a repeat of the same token count on the same canvas hits. Say so in the hand-off.

## Device test plan (blx06 broker, one arm per job, -t 1400 --preemptable)
- Driver set adapted from `tt-project/t697/` (run697.sh, test_t697_drive.py, blx06-submit.sh,
  stage697.sh, env697.yaml, chain697b.sh). Stamps are monkeypatched from the driver (not in the tree).
- Trees on blx06: `worktrees/t701` (new) and a hardlink copy with the changed .py files at base.
  Record the staging in the blx06 change ledger.
- Sequence (same in both arms): warm A, A s0, A s1, B (same canvas, longer prompt) s2, A s0 again,
  C (other rung) s4, A s0, C s5, A s1. Compare video+audio sha256 per request across arms.

## State
- (fill in: commits, job ids, results)
