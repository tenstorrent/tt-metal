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
