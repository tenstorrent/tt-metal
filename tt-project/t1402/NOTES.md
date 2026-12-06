# task 1402 notes (03:17 PST 12-06)

What is done: everything but the VBench rows of scene A. Both verdicts are final (MISSES), see STATE.md.

What runs: `vb1402` detached from run 5043 (log and rc in tt-project/state/runs/5043/vb1402.{log,rc}).
Check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/5043/vb1402.rc` (exit 0 once it ended).

Exact next step, once that check passes:
1. `python_env/bin/python -I -B tt-project/t1402/final1402.py done`
   writes $TTP_RUN_DIR/result.json (status done) with the VBench rows and the exabox job rows, and posts the job note.
   Exit 3 means fewer than 12 scores: run `ttp detach vb1402 --idle-ok "waits on exabox Slurm jobs" -- bash tt-project/t1402/vb1402.sh`
   once more (scored clips are skipped) and hand off waiting again; after a second miss rerun with `--partial`.
2. `tail -c 1500 $TTP_RUN_DIR/result.json`, add the done line to STATE.md, tp-commit it, `tp-commit --check`.

Do not: render another arm, or send a note to sulphur (end condition of RULE-SCENE2.txt).
