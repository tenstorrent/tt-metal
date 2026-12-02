# Task #1165 notes

- Device job (part 1): chain `tt-project/t1165/chain1165.sh`, launched 12:10 PST 12-02 with `ttp detach chain1165`
  (run 4246: `tt-project/state/runs/4246/chain1165.{log,rc}`); state `tt-project/t1165/r.state`, log `r.log`,
  end marker `r.done` (the chain's exit code). One job: `spec-r.txt` = `run1165.sh 570 ex2-f8-s42 ex2-f4-s42`
  (v1t ref2va, 1344x768, 10 s, no switch set, tree 4e1ea29b1714, build worktrees/t1140-land).
  FastH3's blx04 submits are held until about 14:00 PST 12-02 (exit 75, the chain retries every 300 s, 40 tries).
- Results: `/home/smarton/fasth3/data/t1165/out/` (`setup.jsonl` block 0's settings, `v1t-ex2-f8-s42.json` and the
  optional `v1t-ex2-f4-s42.json`: pattern_ran, step_s; `run.log`). Machine change #6985 (data folder, ends 12-09).
- Finding before the run: `SOL_DEFAULT_ON_REF[EROS_MAX_V1_TURBO]` has only `("reference", 4)`, so the 8-forward
  reference job runs dense by the table; the optional 4-forward clip shows the entry's sparse forwards.
- Next: read the results (job id from r.state), then the sulphur note and result.json.
