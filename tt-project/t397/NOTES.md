# t397: Turbo v1.0 adapter on t2va seeds 0-3 (ghost-fox check)

Setup as t396 (build t288/b 931b486dce on blx01, 768p 5 s, 4x8, CALIBRATED_FOX_PROMPT, 4 steps, shift 6/3),
adapter v1.0 (md5 8055a4c29702456f2bd82e0a12626861), re-downloaded 2026-10-11 to
/var/tmp/fasth3/models/lightx2v-h3-turbo/ on blx01 with blx01's own HF login (HF_HOME under /var/tmp/fasth3).
Scripts: run397.sh / chain397.sh (copies of t396 with paths renamed), specs/blx01/s0..s3.txt, TIMEOUT 360.
Driver: chain397.sh detached on g15blx02, log chain.log, done marker `T397_CHAIN_DONE <rc>`.
Next: when chain.log has T397_CHAIN_DONE, build sheets (1.5/2.5/3.5/4.5 s) per seed, check seed 0 at 2.5 and 4.5 s,
compare with t394/stills/sheet_s{1..3}.jpg (v1.2) and the t330 seed-0 clip.

## Run 1 (2026-10-10 23:55 PDT)
Chain detached (ttp detach t397chain, run 1505); seed 0 = blx01 job 655, queued 06:54:59 UTC.
Default-adapter change, for the next run: no default exists in code. At 931b486dce7 (origin/ttp/t288-adaln-ab,
the build on blx01) test_pipeline_turbo_minimax_h3.py:148 skips when MINIMAX_H3_TURBO_LORA_PATH is unset.
Local ttp/t288-adaln-ab (f7266236d90) is behind origin (fast-forward). ttp/t286-fasth3-baseline (0b22be8499c) is not an
ancestor of 931b486dce7. Plan: a fresh worktree from origin/ttp/t288-adaln-ab; when the env is unset, fall back to the v1.0
file name (repo lightx2v/Minimax-h3-Turbo) and log which adapter was bound.

## Result (2026-10-11 00:25 PDT)
Chain done, rc 0, no drops, no retries. blx01 jobs: seed 0 = 655, seed 1 = 656, seed 2 = 657, seed 3 = 658
(each completed, PASSED, about 4 min; log shows the v1.0 file bound, 208 targets, strength 1, shift 6/3).
Denoise 5.18 s / pipeline 6.72 s on seed 0 (900 MHz clamp, relative only).
Verdict, all four seeds: one fox in every sampled frame, no ghost or double.
- Seed 0: no translucent ghost at 2.5 s or 4.5 s; stills/scan_s0_v10.jpg covers every frame-step in 2.2-2.8 s and 4.2-4.8 s.
- Seeds 1-3 vs v1.2 (t394): stills/cmp_s{1,2,3}_v12_top_v10_bottom.jpg (top v1.2, bottom v1.0). v1.0 changes the scene
  (front-on walk past backlit brush or pines, instead of side-on on open snow) as on seed 4; no defects seen.
  Small orange puffs (lit breath or snow spray) appear near the fox in some frames, as in t396 seed 4.
Sheets: stills/sheet_s{0..3}_v10.jpg (0/1.5/2.5/3.5/4.5 s). mp4s in mp4/ (git-ignored).
Default change: e8a0cee3bfb on ttp/t288-adaln-ab (fast-forward from 931b486dce7, pushed) and ttp/t397-turbo-v10-default
(worktree tt-project/worktrees/t397). The 768p Turbo test now resolves TURBO_DEFAULT_ADAPTER (v1.0) from the HF cache
when MINIMAX_H3_TURBO_LORA_PATH is unset; host unit tests 10/10 pass. Device run of the new default path not done
(behaviour with the env var set is unchanged, which is how all jobs above ran).
Cleanup: v1.0 copied to g15blx02 ~/fasth3/models/lightx2v-h3-turbo/ (md5 8055a4c2... matches), then deleted on blx01 with
its HF .cache metadata; /var/tmp/fasth3/t397 deleted; per-seed outputs were deleted by the chain after md5-checked copies.
v1.2 is still on blx01 (not ours to drop in this task).
