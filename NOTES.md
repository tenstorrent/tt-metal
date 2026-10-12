# t447 notes (resume here)
Code done on branch ttp/t447-pr-60209-on-device-yuv-export-default-wi (base PR 60209 head 2981ef5d2a9):
- 84538e83ee6 yuv_d2h: wide_rows=T<=32 (+ device test models/tt_dit/tests/models/ltx/test_yuv_export_ltx.py)
- aa26f9e6e14 pipeline_ltx_distilled: LTX_YUV_EXPORT defaults to 1
NOT pushed (review publishes). result.json needs no_push.

Running: detached chain `tt-project/t447/chain447.sh setup unit e2e cmp` (ttp detach name t447-chain2, run 1662),
log tt-project/t447/chain.log (last line T447_CHAIN_DONE <rc>), job logs tt-project/t447/logs/{unit,e2e}_job<ID>.log,
compare tt-project/t447/out/cmp.txt + out/vs_{off,on}/*.png.
- unit: YUVEXPORT line = whole (wide_rows off for T=145) vs 32-frame chunks ms; asserts 0 bytes differ.
- e2e: on arm only (env unset = new default), SEED=0, x264 qp 0. Off arm = t446 job 950 (same off-path code, same box/clamp):
  gen #2 off VAE 0.94 s, total 7.88 s. Pair does not fit 600 s cap (warm arm ~300 s) -> judgment call, say so.
- cmp: new _2 vs /var/tmp/fasth3/t446/keep/seed0_off.mp4 (need PSNR >= 45 dB) and vs seed0_on.mp4 (narrow shim; expect 99 = identical).
On wake: quote the third PERFORMANCE table of e2e log verbatim + job 950's (tt-project/t446/logs/off_job950.log), ttp checks,
clean blx01 /var/tmp/fasth3/t447/{pr,jit-pr,tmp,out_*,ref_*,stills_*} + `git -C /var/tmp/fasth3/t48 worktree prune`, write result.json.

## 2026-10-12 05:55 PDT: g15blx02 rebooted; chain died while blx01 e2e job 961 kept running.
- unit job 960 PASSED: YUVEXPORT (1088,1920,145) whole 85.6 ms vs 32-frame chunks 146.2 ms, byte-identical -> keep wide_rows=(T<=32).
- Resume driver tt-project/t447/resume447.sh (ttp detach t447-resume, run 1665): waits job 961, copies log to
  tt-project/t447/logs/e2e_job961.log, runs chain447.sh cmp. Marker tt-project/t447/resume.done (rc).

## 2026-10-12 05:56 PDT: first resume driver (run 1665) died at once (rc 127: relative script path). Restarted as
ttp detach t447-resume2 (run 1667) with absolute path; job 961 still running (cold JIT compile at 12:54 UTC).
Marker: tt-project/t447/resume.done; rc file state/runs/1667/t447-resume2.rc.

## 2026-10-12 06:02 PDT: job 961 timed out (pytest-timeout 550 s, T447_EXIT=124) in gen #1 audio decode.
Cause: cold JIT cache (8/3096 hits, new tree path jit-pr) on top of uncached weight conversion (~235 s). Not a drop.
Log tail: "Failed: Timeout (>550.0s) from pytest-timeout" after "audio decode (mel-VAE + vocoder): done in 71s".
Retry (JIT now partly warm, 4.6 G): ttp detach t447-e2e3 (run 1669) = chain447.sh e2e cmp -> blx01 job 963.
Chain retries once more on timeout. Marker: chain.log last line T447_CHAIN_DONE <rc>; rc file state/runs/1669/t447-e2e3.rc.

## 2026-10-12 06:20 PDT: DONE. blx01 job 963 passed (exit 0, 499 s). Gen #2 (warm): VAE decode 0.72 s on vs 0.94 s off
(job 950), total 7.91 vs 7.88 s (encoder 0.54 vs 0.26 s noise). Seed 0 on vs off: PSNR 54.81 dB (Y 54.66, worst frame 54.52);
on vs t446 on: identical (99). Stills tt-project/t447/out/vs_{off,on}/. ttp checks passed on fc0a937ef6b.
blx01 cleaned (jit-pr, pr worktree, outputs); kept /var/tmp/fasth3/t447/keep/seed0_on_t447.mp4.
