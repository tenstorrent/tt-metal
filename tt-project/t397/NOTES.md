# t397: Turbo v1.0 adapter on t2va seeds 0-3 (ghost-fox check)

Setup as t396 (build t288/b 931b486dce on blx01, 768p 5 s, 4x8, CALIBRATED_FOX_PROMPT, 4 steps, shift 6/3),
adapter v1.0 (md5 8055a4c29702456f2bd82e0a12626861), re-downloaded 2026-10-11 to
/var/tmp/fasth3/models/lightx2v-h3-turbo/ on blx01 with blx01's own HF login (HF_HOME under /var/tmp/fasth3).
Scripts: run397.sh / chain397.sh (copies of t396 with paths renamed), specs/blx01/s0..s3.txt, TIMEOUT 360.
Driver: chain397.sh detached on g15blx02, log chain.log, done marker `T397_CHAIN_DONE <rc>`.
Next: when chain.log has T397_CHAIN_DONE, build sheets (1.5/2.5/3.5/4.5 s) per seed, check seed 0 at 2.5 and 4.5 s,
compare with t394/stills/sheet_s{1..3}.jpg (v1.2) and the t330 seed-0 clip.
