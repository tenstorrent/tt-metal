# t408: FastH3 Turbo v1.0 baseline at 10 s and 6 s (blx01)

## State (2026-10-11 22:40 PDT)
- Code: bff7d82040c adds a 6 s duration and the opt-in MINIMAX_H3_TURBO_SAVE_DIR (VAE input latents + decoded video, saved after the timed calls).
- blx01 worktree /var/tmp/fasth3/t408/b at bff7d82040c (build hardlinked from t284/b). v1.0 adapter re-copied (md5 8055a4c2...).
- Chain chain408.sh runs detached on g15blx02 (run 1555, pid 3858397): jit10 -> t10 (save on) -> jit6 -> t6 (2 replays),
  one blx01 broker job at a time; timed job -t = JIT wall x1.5 (<=600). Log: tt-project/state/t408/chain.log, ends with T408_DONE <rc>.
- Per-job logs on blx01: /var/tmp/fasth3/t408/out_<tag>/run.log; 10 s latents/video .pt in out_t10.

## Next step
When T408_DONE is in chain.log: pull the perf tables (verbatim) from out_t10/out_t6 run.log, mp4s and stills
(ffmpeg) into tt-project/t408/, confirm the .pt files in out_t10, write results here, log any drops.
