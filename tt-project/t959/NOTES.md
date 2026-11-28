# t959: land the 50-step H3 step cache on ltx-rt (order o174)

Head to land: `cb00863424b7a4c8096649d026cc51dd165be3e5` on `ttp/t959-land-the-50-step-h3-step-cache-on-ltx-rt`
(task 919's reviewed bea188210d1 rebased onto origin/ltx-rt 5cb1f0c2f2e, plus one comment rename). Worktree
`tt-project/worktrees/t959`.

Done (run 3415, 2026-11-28):
- Rebase: 2 conflicts resolved (Sol import kept; `H3Carry` keeps `self._sol_dense_step` in its trace key).
- Host tests `models/tt_dit/tests/unit/test_minimax_h3_step_cache.py`: 3 passed.
- `ttp checks --target origin/ltx-rt`: passed on cb00863424b7 (state/runs/3415/checks.log).
- Every commit ran with `SKIP=check-models-do-not-import-tests`: that hook fails on origin/ltx-rt itself
  (models/tt_dit/tools/diffvae_bench.py:756, an LTX tool; LTX work is stopped).

Device check (blx04 broker only, preemptable, 600 s a job, one model load a job):
- `prep959.sh <commit>`: tree snapshot `/home/smarton/fasth3/data/t959/tree-cb00863424b7`, kernel cache `jit`
  (a copy of #889's). Binaries: `worktrees/t889` (build 637749d9365e, ttnn/tt_metal equal to the head's).
- `chain959.sh main.plan` (detached as `chain959`): lines `ab`, `eros`, `c`, in that order:
  - `ab` -> out_ab: base H3, 50 steps, 6 s, seed 0, arms `unset` then `1e-12` (cells e2e-unset, bitequal-1e-12).
  - `eros` -> out_eros: #889's landing batch unchanged (10Eros-Max, 10 s, 3 default + 2 Sol clips; cell e2e-unset
    on the served model). Baseline: `/home/smarton/fasth3/data/t889/out_58578fbdb7b/summary.json`. That head is
    older than the ltx-rt tip (no Sol preset commits): only the default arm compares with it; the Sol arm is a
    functional check.
  - `c` -> out_c: arms `0.08807`, `0.13306`, `0.08807@b`, `unset@b` (cells reuse-0.08807, reuse-0.13306, the
    steady clip with the switch unset).
- Chain files here: `main.results` (one line a job), `main.log`, `main.state`, `main.done` (0 ok, 1 a line
  failed, 99 safety stop), `main.safety_stop`.
- Cells: `python sum959.py --write` (python_env) -> `cells.json`.
- Ledger: blx04 change #6546 (the data folder; undo `rm -rf /home/smarton/fasth3/data/t959`).

Next step on the wake (when `main.done` exists):
1. `cat main.results main.done`; `python sum959.py --write`; a failed job: last 20 lines of
   `/var/log/tt-device-broker/*_<id>.log` and its first error line before any cause.
2. (a) e2e-unset and (b) bitequal-1e-12 pass: ponytail lane (opus subagent, spec + `git diff origin/ltx-rt..HEAD`)
   -> `$TTP_RUN_DIR/ponytail.json`; `ttp push --detach` (`why this size:` line from the spec if asked).
3. Landed: `ttp note "landed: <sha> ..."`, `ttp task FastH3 superseded 919 <sha>`,
   `ttp obligation progress o174 "<sha>"`, the receipt. No note to sulphur.
4. result.json: sha, cells table, `reconcile:`, `gap:`, `verdict:`, `conclusion:` lines; follow-up: task 927's
   default-on change.
