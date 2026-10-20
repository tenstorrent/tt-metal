# t554 blx04 setup (no device) - notes

Run dir: tt-project/state/runs/2066 (build554.log/.rc, weights554.log/.rc, sha256_554.txt, checksums_554.json).

- Builds (detached `build554`): root ~/fasth3/tt-metal (fasth3-opt) Release + python_env; ~/fasth3/t503/tt-metal
  (git worktree, detached at df0b2742038 = ltx-rt f6547442b30 + Gemma-4 encoder commits) Release;
  ~/fasth3/t511/tt-metal (worktree at 923fffb239d, same C++, t503 build outputs hardlinked).
- Weights under ~/fasth3/data (copied read-only from /mnt/MLPerf snapshot 28dac7ac, layout as blx03's /var/tmp/fasth3/t503):
  ltx25/{diffusion_models,text_encoders(stale pre-08-17 encoder: #503 "old" arm),latent_upscale_models,vae(audio)},
  te0817/text_encoders (Aug-17 encoder, hardlink of data/t498), gemma-3-12b-it (MLPerf has only the README of the
  qat-q4_0-unquantized repo the LTX25_TEXT_STACK=gemma3 default looks for: set LTX25_GEMMA3_PATH).
- MISSING: ltx25/vae/ltx-2.5-video-vae-conv-bf16.safetensors (gated HF; no HF login on blx04 or exabox-login).
  Once it is there (sha256 685b06ee...), stage554.sh writes the t511 vae.-prefixed copy.
- Ported jobs (prepared, never submitted): spec-t503-ab.txt, spec-t511-{ab,e2e}.txt, run503.sh, run511.sh,
  env554.yaml (TT_MM_THROTTLE_PERF=4), blx04-submit.sh (refuses without state/user-backup-done, health, lint),
  chain503.sh / chain511.sh [ab|e2e]. device-lint (g15blx04) refuses only for the missing conv VAE (+ cold-cache warning).
- exabox-login: reachable from blx04 over ssh (127.0.0.1:22788 tunnel, slurm-login-01).

## Run 2070 (2026-10-20 14:15 PDT): results
- build554 rc=0: root ~/fasth3/tt-metal Release (build -> build_Release) + python_env; t503 and t511 trees built; `import ttnn` ok in both.
- weights554 rc=0: 113 GB under ~/fasth3/data (ltx25 65G, te0817 25G, gemma-3-12b-it 23G); /home has 14 TB free.
- Checksums: HF masks lfs sha256 for unauthenticated gated listings, so ptrcheck554.py rebuilds each LFS pointer from our
  sha256+size and compares its git sha1 with the tree `oid`. All 12 LFS files MATCH HF (sizes too); tokenizer_config.json
  git blob matches. ltx25/text_encoders matches the OLD (pre-08-17) HF encoder revision, te0817 matches current HF. See checksums554.txt.
- Still missing: conv VAE (HF size 1452269922, git oid 2905ee1b0e1c63ea00687989c5e5d27b5d15b8b6, sha256 685b06ee...). Not on
  /mnt/MLPerf or ~/fasth3; no HF login on blx04 or exabox-login. Once copied in: run stage554.sh, then device-lint again.
