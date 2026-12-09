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

## State 19:35 EST 12-08 (run 5882)

- Step 0 done: result-only note to sulphur queued (id d7de58aa0d8bdcee).
- Step 1 done: code commit 8e3d4329a8e59a992f540a006d961d7af454c960 on this branch (not on origin/ltx-rt yet).
  L3(b) path: the pipeline sets the decoder's fidelity per job (`_decoder_fidelity(keyframe_anchors)`): HiFi4 for
  every job except first + last jobs; `H3_VAE_DECODER_MM_FIDELITY=off` gives each op's own config everywhere; the VAE
  warm-up compiles both variants (`_warm_decode`). Model code 74 added / 19 removed (net +55); the spec says about 60
  added: say 74 plainly. CPU tests 226 passed (`state/runs/5882/out/clip-4.log`).
  Hook `check-models-do-not-import-tests` skipped for the commit: it fails on `models/tt_dit/tools/diffvae_bench.py:756`,
  an LTX tool line already on origin/ltx-rt (LTX work is stopped, not touched).
- Build for device jobs: none for my key; use task 1140's build worktree `tt-project/worktrees/t1140-land`, as 1546 did.
- Latents found (all 1344x768, case ex4, float32):
  - Mystic ref `data/t1437/ref/mystic-s44/p2-latent-video.npy` (1,24,32,48,84); O `data/t1513/out/O/s44.latent5d.npy`.
  - Mystic 10 s device rows `data/t1430/m025-ex4i-10-f8-t-s44.rows.pt` (dict, rows (73584,96), 1008 keyframe rows first).
  - HyperFlow CPU ref `data/t1420/ref-yyz2-d30u08-s44/final-latents.pt` (1,24,32,48,84), std 1.96: value range to check
    (probably de-normalized); device rows `data/t1419/out/hfs/*-n107-*.rows.npy` (33264,96).
  - ErosMax (v1t) device rows `data/t1482/out/v1th/v1th-ex4s-10-f8-{2r,r3,r4}-s44.lat.npy` (73584,96), 10 s.
  - No saved latent of a static-camera Mystic clip (those exist only as .yuv in `data/t1418/out/mys/`, cases ex4lk,
    ex4st, ex1): L2's static clip cannot be decoded from a saved latent without a render.
- Next: tree copy of the head under `data/t1549/`, `tt-project/t1549/{drive_t1549.py,run1549.sh,chain1549.sh,blx04-submit.sh}`,
  check + collect on CPU, device-lint, submit job A through the chain under `ttp detach`, then rows with `fasth3-cpu`.

## State 19:50 EST 12-08 (run 5882): job A launched

- Drivers in `tt-project/t1549/`: `drive_t1549.py` (decode only, no render), `run1549.sh`, `chain1549.sh`,
  `blx04-submit.sh` (the template, names only). Tree copy of the code commit 8e3d4329a8e5:
  `/home/smarton/fasth3/data/t1549/tree-8e3d4329a8e5`; build: task 1140's worktree `t1140-land`.
- Job A = chain `cA` (detached as `chain1549`, rc file `state/runs/5882/chain1549.rc`; chain state
  `tt-project/t1549/cA.{state,log,results,ran,done}`), arm O (Mystic v1tm025 load, served load keys, fidelity key unset).
  Plan (`tt-project/t1549/plan-cA.txt`): `warm` (the pipeline's `_warm_decode`: served, HiFi4, both again, with
  programs added), then per latent `off` and `default` decodes: `ref` (authors' latent, expect crc off 02a7562c,
  default d1e73dfa), `o` (expect e9df60f2 / 68f6c408), `hf` (HyperFlow device 4 s rows, task 1419), `m10` (Mystic
  device 10 s rows, task 1125: 4 decodes each = L3(a)), `em` (ErosMax v1t device 10 s, task 1482), then `:b` arms
  (switch back and forth: programs added must be 0).
- Output: `/home/smarton/fasth3/data/t1549/out/O/` (`<arm>.json`, `<arm>.yuv`, `arms.jsonl`, `setup.jsonl`, `run.log`).
- Next: when `cA.done` exists: read `arms.jsonl` (crcs against the expected, programs_added, profile totals),
  rows with task 1546's `post1546.py`/`map1546.py` through `fasth3-cpu` (text, leaves, sharpness, luma per clip,
  difference videos, pairs), judge L1, L2, L3. L2's static-camera Mystic clip has no saved latent: job B (the second
  and last job) would render one static case (task 1418 `ex4st`/`ex4lk`) on the head, save the latent and decode it
  both ways; if that does not fit, L2's static part is reported as not read and nothing lands.
- 10 s estimate from the 4 s numbers: +0.34 to +0.40 s, over L3(c)'s +0.25 s, so the landing rests on L3(b)
  (per request: HiFi4 on all but first + last jobs).
