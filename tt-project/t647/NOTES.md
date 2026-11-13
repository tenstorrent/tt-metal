# t647 notes (H3 traced audio decode after release_traces, ltx-rt)
- Fix: worktree t647 commit c06bef22682 on origin/ltx-rt 151ed6936f7 (vocoder_ltx.py forward_device_BTC eager prep pass; manager.py ping_pong_frees).
- Driver: tt-project/t647/drive647.sh (submodules, build, collect, chain647.sh: blx04 jobs repro then e2e, compare647.py).
- Launched as `ttp detach drive647 --cores 32 -- bash tt-project/t647/drive647.sh` (run 2519); done marker t647/drive647.done.
- Next: read t647/chain647.results + compare647.txt, view data/t647/out_e2e/home/h3_turbo_artifacts/*_t3s.png, hand off.
## Run 2525 (2026-11-13 11:00 PST)
- Build rc 0; ttp checks 4/4 passed on c06bef22682 (state/runs/2519/checks.log).
- Chain submits were refused by device-lint (no du footprint check in run647.sh); fixed in afc602795a9, lint passes; chain retries every 5 min (40 tries).
