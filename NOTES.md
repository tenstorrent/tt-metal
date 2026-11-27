# t772 notes (Sol on H3 as served: schedule, quality gate, per-model default)

Times PST. Base f5a3c0431f34 (t764-sol-10eros-tip). Code head 60a701ca0a6f (build + COMMIT.t772 pinned to it).

## Code so far
- 88b055a0d294 schedule: H3_SOL_DENSE_STEPS (1), H3_SOL_DENSE_LAYERS (2), H3_SOL_TAU (1.0); H3_SOL_ATTN=1 turns Sol on (default off).
- 60a701ca0a6f H3_SOL_SINKS=0: no sinks (HyperFlow's recipe). Block 0 of each shard stays forced (ring op needs it).
- Not added: per-step tau (no arm needs it). Per-model default-on: not yet (needs the gate).
- Both commits used SKIP=check-models-do-not-import-tests (pre-existing failure in an LTX file I must not touch).
- CPU tests: tt-project/t772/cpu772.sh (BUILD_TREE=worktrees/t764): 204 passed, 1 skipped.

## Device matrix (blx04 broker, one arm per job, <= 600 s, preemptable, resumable)
- Files: tt-project/t772/{run772.sh, test_t772_drive.py, blx04-submit.sh, chain772.sh, s1.plan, s2.plan, eval772.py, probe772.sh}.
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

## Part A so far (23:35 PST 11-26; 9 of 38 s1 units; 6 s, 2 seeds; jobs 703, 707, 713, 715, 716, 717, 720, 723)
Per sparse step against dense of the same tree (t2v / fl2v), whole clip dense -> arm, PSNR and audio cosine against dense:
- eros8 hf: 766 vs 1048 ms (1.37x) / 889 vs 1135 (1.28x); 10.32 -> 9.01 s / 11.22 -> 9.80 s; 19.3 / 17.7 dB; 0.62 / 0.64.
- eros8 d1: 771 (1.36x) / 940 (1.21x); 8.77 s / 10.17 s; 16.4 / 16.4 dB; 0.74 / 0.48.
- hyperflow hf: 833 vs 1193 (1.43x) / 949 vs 1305 (1.38x); 10.97 -> 9.35 s / 12.07 -> 10.75 s; 19.3 / 21.3 dB; 0.60 / 0.55.
- hyperflow d1: 842 (1.42x) / 1053 (1.24x); 8.37 s / 10.32 s; 17.7 / 18.5 dB; 0.65 / 0.84.
- eros4 hf1: 765 vs 1045 (1.37x) / 891 vs 1136 (1.28x); 5.91 -> 5.67 s / 6.34 -> 5.62 s; 19.7 / 18.5 dB; 0.83 / 0.82.
Reading: no arm reaches 23 dB / 0.88 (HyperFlow's published level) or 1.55x. More dense steps track dense better. Stills (HyperFlow,
mid clip, hf and d1): a different take of the same scene, equally sharp, no artifacts seen, so the low PSNR is a changed sample, not
blur. VBench and the frame-by-frame look on 5 seeds decide; nothing is default-on. fl2v sparse steps are 120-210 ms slower than t2v
sparse steps (dense: 90-110 ms): not explained yet. eros4 t2v saves 0.24 s per clip where its 3 sparse steps save 0.83 s (n=2, noisy):
check the first step and host time in run.log's `denoise breakdown`.

## 243-frame noise floor (spec update from #773)
Sol at 243 frames is not repeatable (two gens of one seed differ by 18-25 dB; 158 frames repeat bit for bit), so at 10 s PSNR and
audio cosine decide nothing: judge by VBench and the look over 5 seeds. Stage 2 (s2.plan, `ttp detach chain772s2`, run 3000) runs
eros8 and hyperflow `hf.r2` at 243 frames: run772.sh takes `<arm>.rN` as a repeat of `<arm>` in its own folder, and eval772.py reads
that row against `<arm>` (the noise floor), not against dense. Mask reuse and fixed per-model masks are rejected (#773): not proposed.

## Next steps
1. When probe772.sh s1 24 passes (A and B done) and s2 ended: eval772.py --stills; table per model and length with dense steps +
   sparse steps, per-sparse-step ratio, clip time, PSNR/audio (6 s) and the hf.r2 noise-floor row (10 s). A failed unit: quote its log.
2. VBench (`ttp find vbench`, the existing driver) on dense and hf (hf1 on 4 forwards) clips; stage 3 plan: seeds 2,3,4 for dense and
   the chosen arm at 158 and 243 frames (the chain adds only missing seeds). Listen proxy: audio cosine plus loudness/spectrum rows.
3. Amendment arms still open: tau rising by step 1.0/1.25/1.5 (needs H3_SOL_TAU as a per-step list in the hookup; only worth it if a
   tau 1.0 arm passes quality). Sinks against no sinks and 1 of 4 / 2 of 8 dense steps are covered by d1, d2, hf, hf1.
4. Serving: `_set_sol_attention` keeps one Sol key for the whole pipeline, so every change of length, task or prompt class goes cold
   with Sol. Fix (Sol state per bucket) or report as the blocker for default-on under mixed traffic.
5. Per-model default-on only for a model that passes; else it stays dense with its numbers. Send the per-model verdict to sulphur:
   `ttp note --reply eca8283075ff3ae2 "<verdict>"`. Then CPU tests, ttp checks, base-commit run of the new test, slop, ponytail
   review, hand-off (no_push: lands on ltx-rt by its own step).
