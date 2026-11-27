# Task 815: shared scoring command (user msg 1108)

## Live on blx04 since 06:40 PST 11-27 (run 3096)
- `tt-project/harness/bin/fasth3-score` (harness commit beb85d30): one clip, `--list FILE`, `--py <script>`;
  4 places (flock on `state/fasth3-score/slot.1..4`), 2 threads, nice 19, CPUs 24-31.
  Test: `python3 -m pytest -q bin/tests/test_fasth3_score.py` in the harness (4 tests; the fifth call waits).
- Guard: `/home/smarton/fasth3/data/t707/vbench_env/bin/python` is a stub (`fasth3-score --guard`); the
  interpreter is `python.fasth3-score` beside it. Drivers that ran before it went in are listed in
  `state/fasth3-score/grace` (pid, start time): their starts take a place. Ledger: blx04 change #6420.
- Backstop: `fasth3-vbcap` (harness dd57b19a), schedule `vbcap`, loop pid in `state/fasth3-score/vbcap.pid`.
  The coordinator's first loop (pid 822572, run 3087's detach) still runs; this task may not stop it.
- `tt-project/harness/bin/fasth3-cpu`: every other CPU batch (one at a time per task, 4 threads, CPUs 16-23).
- Drivers moved (fasth3-opt fafd24e6d317, c9af196b109b): t772 vb772.sh finish772.sh, t807 vb807.sh,
  t790 post790.sh, t789 post789.sh, t769 vb769.sh, t731 vb731.sh, t707 vb707.sh, t444 vb444.py (threads
  from OMP_NUM_THREADS). t808 post808.sh was moved by its own task. Not moved: t707/vbenv707.sh (it
  builds the environment; name `python.fasth3-score` there if it is ever rerun) and the LTX-era
  scoring scripts (LTX work is stopped; they use ltx_eval in python_env, not the VBench venv).
- Worker note: `harness/prompts/worker.md`, last section of the local block.

## Left: the exabox route (not built; handed to a `continue:` task by run 3106, 06:55 PST 11-27)
The exabox login node refused new ssh connections on 11-27 ("Exceeded MaxStartups", user msg 1120); the
Mac tunnel was fine. The shared connection was up at 06:52 PST.
Rules: never call ssh, scp or rsync on `exabox-login` directly. Every call goes through
`tt-project/harness/bin/fasth3-exabox-conn ssh '<remote commands>'` (scp: `scp $(fasth3-exabox-conn opts) ...`;
rsync: `-e "ssh $(fasth3-exabox-conn opts)"`), inside `ttp lock exabox --`. rc 255 means not yet: no
retry loop, no other route; wait on `fasth3-exabox-conn up`. One call per step (about 10 sessions per
connection), a poll at most once a minute.
1. Read `tt-project/exabox/EXABOX.md`, `remote/fh-submit.sh`, `fh-lib.sh`, `fh-job.sbatch`.
2. Stage once under `/data/smarton/fasth3/`: the VBench venv (it is a uv venv: the uv python under
   `~/.local/share/uv/python/cpython-3.10-linux-x86_64-gnu` must come along, or rebuild it there from
   `uv pip freeze`) and the model cache `/home/smarton/fasth3/data/t707/vbench_cache`; plus
   `fasth3-score-clip.py`.
3. `fasth3-score --exabox` (and `--exabox --list FILE`): rsync the clips, one CPU-only sbatch per batch of
   clips (no device, no hugepages, `--cpus-per-task` and `--mem` explicit, `--exclusive` so it never
   runs beside a timed device job, `--time` at most 30 minutes and never 20, nodes
   bh-glx-120-a07u08 / a07u02, at most 4 nodes counting device jobs), fetch the `VB` logs, a row per
   job in `tt-project/exabox/JOBS.md`. No 1200 setting of any kind.
4. Proof: one clip already scored on blx04 (a `VB` log under `/home/smarton/fasth3/data/t807/vb/` or
   `t772/vb/`), same scores within run-to-run noise; report both rows and the Slurm job ids.
5. Make exabox the default of `--list` when more than about 4 clips are left (`--local` forces blx04;
   fall back to blx04 while `fasth3-exabox-conn up` fails), update the header, the worker note and a
   test; `ttp checks --purpose harness`; `ttp obligation receipt o135`.
