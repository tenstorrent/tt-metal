# t702: 10Eros H3 ring-attention QK/PV matmul fidelity flag, with a same-seed A/B

Order o80, user #796. Branch `ttp/t702-10eros-h3-ring-attention-qk-pv-matmuls-a` from origin/ltx-rt ba46fbe2627.

## State (2026-11-20 02:00 PST)

- Code: commit f54355e39aa adds `sdpa_matmul_fidelity()` (`MINIMAX_H3_SDPA_MM_FIDELITY`: lofi, hifi2, hifi3, hifi4;
  unset keeps today's HiFi2 kernels) to `attention_minimax_h3.py` and ports
  `test_sdpa_mm_fidelity_minimax_h3.py` from ttp/t473 (nothing on ltx-rt tests the flag). Default unchanged.
- Build: `build702.sh` (ccache) in the worktree, detached as `build702` in run 2732; rc in `build702.done`,
  the built commit in `COMMIT`. A reboot of blx04 kills it: start it again the same way.
- CPU tests: the three tests in the new file, by exact id, once the build is done.
- Device A/B: on blx06's broker, not blx04. At 01:42 PST blx04 ran sulphur's serving worker (broker job 009) and
  awaited the soft reboot of machine change #5602. blx06 was free of streams, 32 chips, 1 GiB hugepages.

## Device A/B design

- One arm per broker job (`run702.sh <job>`), `-t 600`, preemptable, the job ends itself by 540 s. Profiler off.
- Jobs: `cold` (flag unset, warm clips only: fills this tree's kernel cache), `hifi2` (flag unset), `lofi`
  (flag `lofi`), `hifi2x` (flag `hifi2`: drift check and proof that the explicit value equals unset).
- Each arm, in one process: t2v warm clip, t2v ex1/ex2 x seeds 0-2, fl2v warm clip, fl2v ex1/ex2 x seeds 0-2.
  Setup as sulphur serves 10Eros H3 (same as t697): 4x8 ring mesh, t2va, yuv420, 243 frames 1344x768, 5-point
  grid, dense ladder, the served env. Cases ex1 and ex2 come from sulphur's `ltx_cases` (prompts through
  `prompt_for(c, "h3-10eros", mode)`, first and last frames from `deploy/monitor/mode_matrix_inputs/`), staged in
  `/home/smarton/fasth3/data/t702/cases/`. The reference sheet is only for ref2v (the other worker): out of scope.
- Weights cache: t697's own on blx06 (`data/t697/dit_cache/eros`). Kernel cache: `data/t702/jit`.
- The chain (`chain702.sh`, state `chain702.state`, results `chain702.results`, marker `chain702.done`) runs
  cold, then hifi2, lofi, hifi2x on one boot of blx06 (a reboot between arms starts one more round), stops at a
  chip drop (exit 40), then runs `cmp702.sh` on blx06 (CPU only) and fetches `data/t702/cmp/` to blx04.
- `cmp702.py` writes `cmp/table.txt` and `cmp/cmp.json` (ms per step from the pipeline's denoise breakdown line,
  clip wall, PSNR and PCC against the hifi2 arm per case and seed), `cmp/stills/<clip>_{hifi2,lofi,side}.png`
  (frame 72 = t 3 s) and `cmp/videos/<arm>/<clip>.mp4`. Raw frames stay on blx06 in `data/t702/out_<arm>/`.
- The breakdown line has no per-op time, so the ring op's ms per call is not reported.

## Next step

1. `cat tt-project/t702/build702.done` is 0, then run the three CPU tests.
2. `bash tt-project/t702/stage702.sh` (rsync of the tree and venv to blx06).
3. `ttp detach chain702 --idle-ok "waits on the blx06 broker" -- bash tt-project/t702/chain702.sh`.
4. When `chain702.done` exists: read `chain702.results` and `data/t702/cmp/table.txt`, view the stills if PSNR is
   under 40 dB, and write the verdict. Then `ttp checks`, slop, and the hand-off (no `ttp push`).
