# Task 819: fasth3-score's exabox route (user msg 1108, order o135)

DONE 08:40 PST 11-27: proof passed (`proof/RESULT.md`): Slurm job 241554 on bh-glx-120-a07u02, CPU-only,
08:32:05-08:34:59 PST, 6 clips in 172 s, every score equal to its blx04 row (3 fast dimensions). The off file is
removed, so `fasth3-score --list` sends more than 4 clips to exabox by itself. `ttp note` "exabox scoring
ready" written; squeue and the login node's process list show nothing of this task left. Not compared against
blx04 yet: `motion_smoothness` and `dynamic_degree` (same route, own processes). Nothing below is left to do.

State at 08:12 PST 11-27 (history):
- Committed: harness a5f54b4b and cc4f0fd5 (`bin/fasth3-score` routes, `bin/fasth3-score-exabox` driver, 11 tests,
  worker note); tt-metal 0672d79602cc (cpu mode in `exabox/remote/fh-submit.sh` and `fh-job.sbatch`,
  `remote/fh-score-run.py`, staging: `exabox/score-stage.sh`, `remote/fh-score-env.sh`,
  `remote/score-requirements.txt`, EXABOX.md section "Scoring on the nodes' CPUs").
  `ttp checks --purpose harness` passed on cc4f0fd599bc.
- Staged on exabox: `vbench_cache` (file sizes equal to blx04's). `vbench_env` is being rebuilt on the login
  node (started 07:59 PST; the first build failed on `libGL.so.1`, so the list now takes
  `opencv-python-headless`). Ledger: exabox change #6426.
- `tt-project/state/fasth3-score/exabox-off` exists: it keeps every other task's `--list` on blx04 until the
  proof passes. `t819/proof.sh` removes it on a pass.
- Running detached: `t819-proof` (`t819/proof.sh`; log and rc in `state/runs/3131/`). It waits for the env
  (one status read a minute, up to 45 min), runs `fasth3-score --exabox --list t819/proof/proof.list` (6 t807
  clips already scored on blx04, rows in `proof/blx04-rows.txt`), writes `proof/RESULT.md` (both rows per
  clip, largest difference, Slurm job and node, node-side part times) and on a pass removes the off file and
  writes the `ttp note` with the command and limits for tasks 807 and 790.

Next step once `t819-proof.rc` exists:
- rc 0 (`PROOF_OK`): read `proof/RESULT.md`; `ttp note` the Slurm record (cluster exabox, job id, node, start,
  end from `exabox/JOBS.md`, purpose); `tp-commit "tt-project: t819 proof" tt-project/t819`; check
  `tp-commit --check` (JOBS.md is committed by `submit.sh jobs`); `ttp obligation receipt o135 "<evidence>"`;
  write result.json (`message`: commit ids, the two commands, the proof clip's two rows, node and job id).
- rc 3 (env build failed): `fasth3-exabox-conn ssh 'tail -30 /data/smarton/fasth3/score/env.log'`, fix
  `remote/score-requirements.txt` (and `score-stage.sh req`), `score-stage.sh env`, start `proof.sh` again.
- rc 4: the env build was still running after 45 min: check it, start `proof.sh` again.
- rc 5: read `proof/driver.out` and the batch folder under `state/fasth3-score/exabox/<run>/b1/`
  (`job-<id>.out`, `logs/`); fix; start `proof.sh` again (clips with a row are skipped).
- Deviation from the spec to report: Slurm refuses `--cpus-per-task` and `--mem` on these nodes (`CPUTot=1
  RealMemory=1`): a cpu job is `-N 1 --exclusive --time=<min>` and limits itself.
