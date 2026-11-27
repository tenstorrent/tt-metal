# t772 notes (Sol on H3 as served: schedule, quality gate, per-model default)

Times PST. Base f5a3c0431f34 (t764-sol-10eros-tip). Code head 60a701ca0a6f (build + COMMIT.t772 pinned to it).

## Code so far
- 88b055a0d294 schedule: H3_SOL_DENSE_STEPS (1), H3_SOL_DENSE_LAYERS (2), H3_SOL_TAU (1.0); H3_SOL_ATTN=1 turns Sol on (default off).
- 60a701ca0a6f H3_SOL_SINKS=0: no sinks (HyperFlow's recipe). Block 0 of each shard stays forced (ring op needs it).
- Not added: per-step tau (no arm needs it). Per-model default-on: not yet (needs the gate).
- Both commits used SKIP=check-models-do-not-import-tests (pre-existing failure in an LTX file I must not touch).
- CPU tests: tt-project/t772/cpu772.sh (BUILD_TREE=worktrees/t764): 204 passed, 1 skipped.

## Device matrix (blx04 broker, one arm per job, <= 600 s, preemptable, resumable)
- Files: tt-project/t772/{run772.sh, test_t772_drive.py, blx04-submit.sh, chain772.sh, s1.plan, eval772.py, probe772.sh}.
- Arms: dense | hf (2 dense steps, 2 dense layers, tau 1, no sinks = HyperFlow's published recipe) | hf1 (1 dense step)
  | d1 (1/2, sinks: hookup default) | d2 (2/2, sinks) | all (0/0, sinks) | tau05 (d1 at tau 0.5) | nv10 (10/2, no sinks; 50-step H3).
- Models: eros8, eros4 (10Eros-Max 8/4 forwards), hyperflow (8), lightx2v (4), base (50 steps). Tasks t2v and fl2v, seeds 0,1.
- Chain: `ttp detach chain772` (run 2958), plan s1 (38 units: A 6 s dense/hf/d1 x 4 models; B same at 10 s; C other arms at 6 s, base, tau05).
  State: tt-project/t772/s1.{log,state,results,done}; a unit line `... done=1` is a finished arm. Two failed units in a row or a device fault stop it.
  Relaunch unchanged to resume (finished arms are skipped, chainlib adopts a running job).
- Output: /home/smarton/fasth3/data/t772/out/<model>_f<frames>/<arm>/ (results.jsonl, <task>_s<seed>.mp4/.npy, run.log).
- Caches: /home/smarton/fasth3/data/t772/dit_cache/all/minimax-h3/<model dir>/<leaf> are symlinks to t648's caches (10Eros, LightX2V,
  text encoder, VAEs) and to sulphur's (standard H3, HyperFlow, vision tower; read-only for us). Reflink copies were dropped: `du` counted
  them in full (311 G) and pushed ~/fasth3/data over the 700 G cap other tasks' run scripts check.
- Read-out: `python3 tt-project/t772/eval772.py [--stills] [--only <model>_f<frames>]` (python_env) -> table + out/eval.json.

## Gate (fixed before any data; do not loosen)
Against the dense clip of the same seed and task: mean video PSNR >= 23 dB and mean audio waveform cosine >= 0.88 (HyperFlow's published
level), and stills show no visible loss; 5 seeds for the chosen arm. Fastest passing arm wins; no passing arm -> the model stays dense.
Target: >= 1.55x per sparse step (today 1.33-1.37x on 10Eros-Max, #764).

## Next steps
1. When probe772.sh s1 12 passes: run eval772.py --stills, read the table and stills, judge part A. If a unit failed, quote its log
   (last 20 lines, first error) before naming a cause.
2. After the chain ends: pick the arm per model; stage 2 plan: seeds 0,1,2,3,4 for dense and the chosen arm at 158 frames (resumes, adds
   only seeds 2-4) and both at 243 frames.
3. Serving: `_set_sol_attention` keeps one Sol key for the whole pipeline, so every change of length, task or prompt class goes cold with
   Sol (the `switch` gen measures it). Fix (Sol state per bucket) or report as the blocker for default-on under mixed traffic.
4. Per-model default-on for models that pass (H3_SOL_ATTN=0 stays the off switch), CPU tests, update COMMIT.t772 + rebuild if device
   jobs follow, ttp checks, base-commit run of the new test, slop, ponytail review, hand-off (no_push: lands on ltx-rt by its own step).
