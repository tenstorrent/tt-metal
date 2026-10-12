# t446 — LTX-2.3 YUV export A/B on PR 60209 head (blx01)

Tree: PR 60209 head 2981ef5d2a9 (has LTX_YUV_EXPORT as opt-in, default 0), fresh lean build on blx01 at
/var/tmp/fasth3/t446/pr (t428 deleted its pr tree), JIT cache /var/tmp/fasth3/t446/jit-pr.
Test: unmodified test_pipeline_ltx_distilled.py::test_pipeline_distilled -k 4x8sp1tp0nl2_ring_is_fsdp0, 8+3, 1088x1920, 145 f.
Arms: off = LTX_YUV_EXPORT=0 (float path), on = LTX_YUV_EXPORT=1 (device yuv420p). One arm per job (5-seed arm ~340-380 s,
a pair does not fit 600 s). Timed jobs: SEED=0 RUN_VBENCH=1 VBENCH_EXPORT_DIR -> gen #2 (seed 0) + seeds 1-4 (_1001.._1004).
Warm table = gen #2 (third PERFORMANCE box).
Quality: hook/sitecustomize.py (T446_LOSSLESS=1, timed jobs only) sets X264_OPTIONS to ultrafast qp 0 at import, so each mp4
decodes to the exact pre-encode yuv420p (checked locally: round trip exact, profile High 4:4:4 Predictive). The test and the
tree stay unmodified; export is not in the timing table. cmp446.py: per-seed PSNR (all/Y/U/V), max LSB diff per plane,
share > 1 LSB, worst-frame Y PSNR; stills seed 0 frame 72 (off, on, Y diff x16).
Chain: chain446.sh setup fill off on cmp (log chain.log, job logs logs/, cmp + stills out/).

## Run 1654 (2026-10-12 04:28 PDT)
- Chain detached: `ttp detach t446-chain` (run folder 1654: t446-chain.log/.rc); build started on blx01 11:28 UTC.
- Next on wake: read t446/chain.log (T446_CHAIN_DONE rc). If 0: quote gen #2 tables (third PERFORMANCE box) from
  logs/off_job*.log and logs/on_job*.log verbatim, read out/cmp.txt, view out/seed0_f72_{off,on,ydiff_x16}.png, verdict.
  If non-zero: last 20 lines + first error line of the failing log before diagnosing. Then clean /var/tmp/fasth3/t446/{pr,jit-pr,tmp}
  and the pr worktree entry in /var/tmp/fasth3/t48 (keep out_off/out_on/stills until verdict is written).

## Run 1657 (2026-10-12 04:50 PDT)
- g15blx02 rebooted 11:44 UTC and killed the chain. Fill job 943 had already failed: pytest timeout 540 s on a cold JIT
  (0/3028 hits; reached stage-2 of the warmup gen). Not a drop. JIT cache now 4.5 GB, partly filled.
- Chain restarted: `ttp detach t446-chain` (run folder 1657) with steps fill off on cmp; fill retry = blx01 job 945.
- Next on wake: same as run 1654.

## Run 1659 (2026-10-12 05:05 PDT)
- Fill job 945 (blx01) failed for real, not a drop or timeout: first error
  `RuntimeError: TT_FATAL @ .../rgb_to_yuv_device_op.cpp:59: !attrs.wide_rows || shape[3] <= 32` /
  `wide_rows needs T <= 32 (one T tile per unit), got T=145`, from models/tt_dit/utils/yuv_d2h.py:474
  (vae_ltx.py:1009 forward, output_type yuv). Main's MiniMax-H3 commit ad2792e70b0 (#56922) made yuv_d2h call
  rgb_to_yuv(wide_rows=True); t48's op has no wide_rows. So LTX_YUV_EXPORT=1 crashes on PR 60209 head for 145 frames:
  porting c13ec5ab231 into the PR needs a fix (wide_rows=False or chunk T to <= 32).
- wide_rows only changes the writer's row buffering (program factory: rowbuf CB + writer ct args; compute kernel
  unchanged), so pixels are the same. Harness shim T446_YUV_NARROW=1 (hook/sitecustomize.py, on arm only) sends
  T > 32 calls with wide_rows=False. Tree and test stay unmodified. On-arm timing therefore = narrow writer path.
- Chain restarted: `ttp detach t446-chain` (run folder 1659), steps fill off on cmp. blx01 had t421 job 947 running;
  blx01-submit.sh waits for it.
- Next on wake: same as run 1654. Check fill log for '[t446] rgb_to_yuv: T=145 > 32, wide_rows=False'.

## Run 1660 (2026-10-12 05:30 PDT) — results, verdict
- Chain done rc 0: fill job 948 ok (shim line `[t446] rgb_to_yuv: T=145 > 32, wide_rows=False` seen), off job 950
  (349 s, 1 passed), on job 951 (334 s, 1 passed). No drops. Both arms AICLK clamped at 900 MHz: relative only.
- Gen #2 warm table: off VAE decode 0.94 s, total 7.88 s; on VAE decode 0.70 s, total 7.59 s (-0.24 s VAE, -0.29 s total).
  Stage 1 2.88 vs 2.82 s is run-to-run noise.
- Quality (lossless clips, yuv420p planes, 145 frames each): PSNR all 53.4-55.0 dB, worst-frame Y PSNR >= 52.5 dB,
  share of samples off by > 1 LSB <= 0.14 %; max |diff| Y 6-29, U 2-14, V 1-12 LSB (isolated pixels). Stills
  out/seed0_f72_{off,on}.png look identical; Y diff x16 is near black. Verdict: quality-neutral, passes (>= 45 dB).
- Blocker for the PR: on PR 60209 head LTX_YUV_EXPORT=1 crashes at T=145 (wide_rows TT_FATAL); it needs wide_rows=False
  for T > 32 (or chunking) before the default can go in. On-arm timing here = narrow writer path.
- Cleaned blx01: pr worktree, jit-pr (6.1 G), out_* clips. Kept /var/tmp/fasth3/t446/keep/seed0_{off,on}.mp4 (lossless,
  ~200 MB) and stills.
