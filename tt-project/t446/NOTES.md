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
