# t959: land the 50-step H3 step cache on ltx-rt (order o174)

Head to land: `89376324b0107e022575db2226e01e23bfa45ea3` on `ttp/t959-land-the-50-step-h3-step-cache-on-ltx-rt`
(task 919's reviewed bea188210d1 rebased onto origin/ltx-rt 239fde60b34, plus one comment rename). Worktree
`tt-project/worktrees/t959`.

Done (run 3415, 2026-11-28):
- Three rebases, because ltx-rt moved twice during the run: onto 5cb1f0c2f2e (head cb00863424b7, tag
  `t959-pre-rebase2`; 2 conflicts: Sol import kept, `H3Carry` keeps `self._sol_dense_step` in its trace key), onto
  eba884821d5 (head 306a67739972, tag `t959-pre-rebase3`; 1 conflict: `set_sol_request`'s docstring takes
  `block_stack` and task 954's `pooled`), onto 239fde60b34 (head 89376324b010; clean, `git range-diff` all equal).
- Host tests `models/tt_dit/tests/unit/test_minimax_h3_step_cache.py`: 3 passed on each head.
- `ttp checks --target origin/ltx-rt`: passed on cb00863424b7 and 306a67739972; on 89376324b010 it runs detached
  as `checks959c` (state/runs/3415/checks959c.rc, .log).
- Every commit ran with `SKIP=check-models-do-not-import-tests`: that hook fails on origin/ltx-rt itself
  (models/tt_dit/tools/diffvae_bench.py:756, an LTX tool; LTX work is stopped).

Device check (blx04 broker only, preemptable, 600 s a job, one model load a job):
- `prep959.sh <commit>`: tree snapshot `/home/smarton/fasth3/data/t959/tree-89376324b010`, kernel cache `jit`
  (a copy of #889's). Binaries: `worktrees/t889` (build 637749d9365e, ttnn/tt_metal equal to the head's).
- Job 052 (03:27 PST) ran `main.plan`'s `ab` line on the OLD head cb00863424b7 into `out_ab` (the chain was
  stopped right after its submit, when ltx-rt moved). Supporting evidence only: `sum959.py --set ""` reads it.
- `chain959.sh r2.plan` (detached as `chain959b`): lines `ab2`, `eros2`, `c2`, in that order, on tree 89376324b010:
  - `ab2` -> out_ab2: base H3, 50 steps, 6 s, seed 0, arms `unset` then `1e-12` (cells e2e-unset, bitequal-1e-12).
  - `eros2` -> out_eros2: #889's landing batch unchanged (10Eros-Max, 10 s, 3 default + 2 Sol clips; cell
    e2e-unset on the served model). Baseline: `/home/smarton/fasth3/data/t889/out_58578fbdb7b/summary.json`. That
    head is older than the ltx-rt tip (no Sol preset commits): only the default arm compares with it; the Sol arm
    is a functional check.
  - `c2` -> out_c2: arms `0.08807`, `0.13306`, `0.08807@b`, `unset@b` (cells reuse-0.08807, reuse-0.13306, the
    steady clip with the switch unset).
- Chain files here: `r2.results` (one line a job), `r2.log`, `r2.state`, `r2.done` (0 ok, 1 a line failed,
  99 safety stop), `r2.safety_stop`.
- Cells: `python sum959.py --write` (python_env) -> `cells2.json`.
- Ledger: blx04 change #6546 (the data folder; undo `rm -rf /home/smarton/fasth3/data/t959`).
- Lane verdict for the head: `ponytail-89376324b010.json` here (copy it to the wake's `$TTP_RUN_DIR/ponytail.json`
  while the head is unchanged).

Next step on the wake (when `r2.done` exists):
1. `cat r2.results r2.done`; `python sum959.py --write`; a failed job: last 20 lines of
   `/var/log/tt-device-broker/*_<id>.log` and its first error line before any cause.
2. (a) e2e-unset and (b) bitequal-1e-12 pass: `ttp push --detach` (`why this size:` line from the spec if asked;
   `--land` if it refuses the spec). The push rebases onto the tip: name the commits it rebased over.
3. Landed: `ttp note "landed: <sha> ..."`, `ttp task FastH3 superseded 919 <sha>`,
   `ttp obligation progress o174 "<sha>"`, the receipt. No note to sulphur.
4. result.json: sha, cells table, `reconcile:`, `gap:`, `verdict:`, `conclusion:` lines; follow-up: task 927's
   default-on change.

## Run 3431 (04:20-04:30 PST 11-28): cells read, push started
- Chain959b ended clean (`r2.done` 0; jobs 053, 054, 055 exit 0 on 89376324b010). `cells2.json`: e2e-unset pass,
  bitequal-1e-12 pass, 30 of 49 reused at 0.08807 (25.32 s), 36 of 49 at 0.13306 (18.30 s), unset 60.36 s.
- origin/ltx-rt was 372c0cd84cd (one commit past the base 239fde60b34, none of the change's four files), so the
  passed units stand and no hand rebase was made.
- `ttp push --detach` started 04:23 PST with the lane verdict of 89376324b010 in run 3431's `ponytail.json`.
  Marker path: first line of `/home/smarton/fasth3/data/t959/land/marker`.
- Next step (model-free): `landed.sh` here, as `on_pass_cmd` once `ttp push --result <marker>` passes. It sends
  the landed note, marks 919 superseded, records o174 and writes the done hand-off from `result-done.json`.
  Exit 4: the push did not land (read the log beside the marker). Push exit 5 or 75: copy
  `ponytail-89376324b010.json` to the new run's `ponytail.json`, `ttp push --detach` again in worktrees/t959 and
  write the new marker path to the `marker` file. Push exit 3 or 4: a standard-tier wake.
