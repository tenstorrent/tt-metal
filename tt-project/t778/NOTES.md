# t778: exabox as a second device box for the H3 speed work

State at 22:10 PST 2026-11-26 (06:10 UTC 11-27). Exabox and host clocks are UTC.

## Done
- Node table read 21:37-21:40 PST: partition bh_wan_machines (our account may submit; whole-node jobs).
  Idle 2 h+: bh-glx-120-a08u02 (candidate 1), a07u02 (2), a07u08 (3); also a06u08, a06u02, a09u02; a09u08 has
  too little free memory. Allocated: b04u02, b05u08. Drain: a08u08, b02u02, b03u02, b03u08. Down: b02u08, b04u08,
  b05u02. Two held pending jobs of another user (232344, 231709): not ours, never touch.
- Weights: /data/smarton/fasth3/models (111 G, 46 files), straight from Hugging Face on the login node
  (MiniMaxAI/MiniMax-H3, TenStrip/10Eros-Max; public), each file's sha256 equal to blx04's copy
  (tt-project/t778/weights.sha256). WEIGHTS_RC=0 at 22:00 PST. Script: stage_weights.sh.
- Toolkit written: tt-project/exabox/submit.sh (local), remote/fh-*.sh + fh-job.sbatch (go to
  /data/smarton/fasth3/bin), jobs/h3-764.sh (the smoke job script), jobs_md.py (JOBS.md).

## Running
- src778 on the login node (detached): tree /data/smarton/fasth3/trees/t764tip at f5a3c0431f34, python env
  /data/smarton/fasth3/python_env (uv, blx04's package list), cmake configure. End marker
  /data/smarton/fasth3/t778/src.done (SRC_RC=<rc>); log /data/smarton/fasth3/t778/detach/src778.log. Resumable:
  rerun `bash /data/smarton/fasth3/t778/stage_src.sh` detached.

## Next
1. SRC_RC=0, then write trees/.t764tip.want (fh-sync.sh t764tip f5a3c0431f34d25d940accc7888c3b645238a984 - -).
2. `tt-project/exabox/submit.sh tt-project/worktrees/t764tip --build-only --node bh-glx-120-a08u02 --prewarm`
   (CPU-only build job, up to 40 min), read node-*.txt (cores, memory, chips, clock as found, internet).
3. Smoke: `tt-project/exabox/submit.sh tt-project/worktrees/t764tip tt-project/exabox/jobs/h3-764.sh
   --with tt-project/t764/test_t764_drive.py --node <same node>`; the first device jobs fill the converted-weight
   cache (cold; each at most 10 min; a job that ends at its limit keeps what it wrote: submit again).
4. Record ms/step, gen wall, clip md5 next to blx04 (dense 6 s: 1042/1049 ms/step, 9.66/9.70 s gen wall, md5
   a38d0b828c08289b1323836d82cedb4c); write EXABOX.md; JOBS.md; hand off.

No Slurm job submitted yet.
