# Task 1549: HiFi4 as the H3 VAE decoder's default fidelity (key H3_VAE_DECODER_MM_FIDELITY)

## State (2026-12-08 19:15 EST)
- Step 0 done: result-only note to sulphur queued (id d7de58aa0d8bdcee).
- Design (L3(b), per job): runtime setter `set_matmul_fidelity` on the decoder attention, block and decoder
  (swaps Linear.compute_config and the SDPA config), `MiniMaxH3Vae.set_decoder_matmul_fidelity`,
  `policy.vae_decoder_own_fidelity(env, keyframe_anchors)` and in the pipeline `_decoder_fidelity` +
  `_warm_decode` (the VAE warm-up decodes each canvas once per fidelity a job can ask for, default last).
  - Key unset: first+last-frame jobs (stream clips) keep each op's own config (the served bytes); every other
    job decodes at HiFi4.
  - `H3_VAE_DECODER_MM_FIDELITY=off`: each op's own config for every job (the off value).
  - A named fidelity (lofi/hifi2/hifi3/hifi4): that fidelity for every job.
- Model-code size by `git diff --numstat`: 73 added, 19 removed (net +54) before tests.
- Code is uncommitted in the worktree until the CPU tests pass; then one code commit.

## Inputs (task 1546's records, read-only)
- Driver to adapt: tt-project/t1546/{drive_t1546.py,run1546.sh,chain1546.sh,blx04-submit.sh,post1546.py,post1546b.py,map1546.py}
- Reference latent: /home/smarton/fasth3/data/t1437/ref/mystic-s44/p2-latent-video.npy (served crc 02a7562c, HiFi4 d1e73dfa)
- O latent: /home/smarton/fasth3/data/t1513/out/O/s44.latent5d.npy (served e9df60f2, HiFi4 68f6c408)
- Rule: text <= 0.4038, leaves <= 0.2568, sharpness >= 162.69, luma >= 118.34 (/home/smarton/fasth3/private/mystic-ref/decode/RULE-1546.txt)
- Candidate latents for steps 2-3 (identity still to check): t1513/out/SA/mys-ex4-4-E-s42|s43.latent.npy (static Mystic?),
  t1185/cpu-hf/final-latents.pt (HyperFlow CPU ref?), t1185/cpu-lx/final-latents.pt; no ErosMax (non-old) latent found yet.

## Next step
1. Replace PLACEHOLDER_ROWS in policy.py; rewrite test_vae_decoder_matmul_fidelity; add policy tests; run; commit code.
2. `ttp obligation progress o569 "<commit>"`.
3. Driver in tt-project/t1549/ from 1546's; device-lint; job A through the blx04 broker (<= 600 s, preemptable).
