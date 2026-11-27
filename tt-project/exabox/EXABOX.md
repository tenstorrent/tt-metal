# Exabox as FastH3's second device box (H3 speed work)

Set up by task #778 on 2026-11-26 (user msg #993: "you can use exabox if really needed!"). Exabox is a shared
Slurm cluster; blx04 stays the first box. Use exabox when blx04's queue is the bottleneck.

## Rules (the wrapper enforces the ones it can)

- Only through `tt-project/exabox/submit.sh`: every job is one self-ending `sbatch` job on one whole node.
  No `salloc`, no interactive `srun`, nothing device-related on the login node.
- At most 2 FastH3 jobs on exabox at any time, counted for the whole account (the wrapper refuses a third).
- Only nodes in plain `IDLE` state that were idle 2 h, or that ran only our own jobs in the last 2 h. Never a
  node that is allocated, drained, down or reserved; never `scontrol update`, a reservation flag or another
  user's job. Partition `bh_wan_machines` only; never `bh_sc36_2`. The cluster's own CI health jobs
  (`fabric-health-<node>`, user `ci-provisioner`, about 7 min) count as another user's job: after a CI sweep
  a node is ours to take 2 h later. A node whose last CI health job did not pass is skipped.
- The cluster runs a health check when a job starts on a node (Slurm prolog). If it fails, the cluster drains
  the node and requeues the job. The wrapper then cancels our job, logs the node in
  `/data/smarton/fasth3/bad-nodes.log` and tries one more candidate. We never resume a drained node: only the
  cluster's admins do.
- A device job gets at most 10 min (default 10), a build job (no device use) at most 45 min; never 20 min.
  A run that needs more is split into jobs (one arm or one length per job).
- Our job is cancelled by the wrapper if it is still pending after 60 s: we never queue for a node in Slurm.
  `--wait-node MIN` waits outside Slurm instead (read-only checks from the login node).
- A device job must close the device before its time ends: a job killed mid-run can leave chips hung, and the
  next job's health check then drains the node. `jobs/h3-764.sh` shows the margins (pytest's own timeout fires
  60 s before `FH_DEADLINE`, the hard stop 25 s before).
- Our files live only under `/data/smarton/fasth3/` (NFS, shared by the login node and the nodes). Everything
  else on exabox is read-only for us. Keep our folder under 300 G.
- Code moves by `git bundle` and patch inside the wrapper, never by push. Tokens are never printed or copied.
- **Both arms of any A/B run on the same node in the same job** (`--tree2` gives the job a second tree; one
  arm per process). Nodes differ (chip clock as found, memory, neighbours), and exabox against blx04 differs
  too: never compare an exabox number with a blx04 number as an A/B.
- Wrap calls in the project's lock when you call from a worker: the wrapper does it itself when `TTP_RUN_DIR`
  is set (`ttp lock exabox`).

## How to call it

```
# 6 s dense smoke on the staged branch (the run this task did):
tt-project/exabox/submit.sh tt-project/worktrees/t764tip tt-project/exabox/jobs/h3-764.sh \
    --with tt-project/t764/test_t764_drive.py --env T764_FRAMES=158 --env T764_ARMS=dense --purpose "t778 smoke"
# it prints:  run=<name>   remote=exabox-login:/data/smarton/fasth3/runs/<name>   retry_when: .../submit.sh status <name>
tt-project/exabox/submit.sh status <name>     # exit 0 ended, 1 running, 255 alias down: use it as retry_when
tt-project/exabox/submit.sh fetch <name>      # copies the run folder to /home/smarton/fasth3/data/exabox/<name>
tt-project/exabox/submit.sh nodes             # read-only: which candidate nodes could be taken now
tt-project/exabox/submit.sh jobs              # rewrites JOBS.md from the cluster's records
```

`submit.sh <local worktree> <job script> [--time MIN] [--node N] [--tree2 <worktree>] [--with FILE]...
[--env K=V]... [--name S] [--purpose TEXT] [--build-time MIN] [--prewarm] [--wait-node MIN] [--repeat N]`

- `--node N[,N]`: candidates in order; default `auto` = the list `FH_NODES` in `remote/fh-lib.sh`.
- `--wait-node MIN` (default 0, at most 600): when no candidate may be taken now, the run's driver waits up to
  MIN minutes for one. Without it the run ends at once with `RUN_RC=11` (refused).
- `--repeat N` (default 1, at most 12): run the device job again while the job script exits 75, which means
  "out of time, progress kept". Use it for the first runs of a new tree or clip length: they fill the
  converted-weight cache and the kernel cache, which does not fit one 10 min job.

What it does:
1. Sends the worktree's `HEAD` (a `git bundle` of only the commits exabox lacks) and its uncommitted and
   untracked files (a patch) to `/data/smarton/fasth3/trees/<worktree folder name>`. One folder per worktree
   name: it keeps its build, so later runs build incrementally. A tree in use by a queued or running job of
   ours is not changed (the call fails: use another worktree name or wait).
2. If the tree's compiled sources changed since its last build, it first runs a CPU-only build job on the node
   (up to `--build-time` min, default 40, shared ccache), then the device job on the same node. Python-only
   changes need no build job.
3. The device job runs your job script on the node as `bash job.sh` in the run folder, with these variables:
   `FH_OUT` (the run folder, write results here), `FH_TREE_DIR`, `FH_TREE2_DIR`, `FH_DEADLINE` (epoch second
   by which the script must have ended), `FH_BIN`. `. $FH_BIN/fh-h3-env.sh; fh_h3_env $FH_TREE_DIR` sets the
   same environment as blx04's `run764.sh` (10Eros-Max, comfy_pruned, traced, LoFi, converted-weight cache).
   `--with` files and `--env` settings land in the run folder (`job.env` is sourced before the script).
   Exit codes of a job script: 0 passed, 75 out of time with progress kept (see `--repeat`), anything else
   failed. It must end by `FH_DEADLINE`.
4. The run's driver lives on the login node (`fh-run.sh`): the alias may drop, the run still ends by itself.
   `status` and `fetch` work whenever the alias is back. If the login node lost the driver: `submit.sh resume`.
   The run ends with `run.rc`: `RUN_RC=0` passed, 1 a job failed, 4 no usable node within `--wait-node`,
   11 submit refused.

In the run folder afterwards: `run.log` (driver), `slurm-<job>.out`, `job-<job>.out` (your script's output),
`job-<job>.rc`, `node-<node>.txt` (node facts and the chip clock as found), `aiclk-<job>.txt` (chip clock every
20 s), `stamp-<tree>` (commit, patch md5, build key, md5 of the built library), `build-<tree>.log`.

`--build-only [--prewarm]` syncs and builds without a device job; `--prewarm` also reads the weights and the
converted caches into that node's page cache, which helps the next device job on the same node.

## What is staged on exabox (`/data/smarton/fasth3/`)

| What | Where |
|---|---|
| Weights (111 G, sha256 equal to blx04's) | `models/minimax-h3`, `models/10eros-max` |
| Base tree, `t764-sol-10eros-tip` at f5a3c0431f34 | `trees/t764tip` (git worktree of `t48`) |
| Python env (uv, python 3.10, blx04's package list) | `python_env` |
| Converted-weight cache for 10Eros-Max | `dit_cache/eros` |
| Kernel (JIT) cache per tree | `jit/<tree>` |
| Toolkit (copied from `tt-project/exabox/remote/` at each submit) | `bin/` |
| Run folders | `runs/<run>` |
| Every submit, start and end | `alloc.log` (source of `tt-project/exabox/JOBS.md`) |

## Nodes (partition `bh_wan_machines`, read 22:33 PST 2026-11-26)

`tt-project/exabox/submit.sh nodes` prints the current state of the candidates. All 16 are Blackhole galaxies.

| Node | State | Usable for H3 |
|---|---|---|
| bh-glx-120-a07u02, a07u08, a06u02, a06u08, a09u02 | idle; passed the CI health sweep of 22:22-22:30 PST | candidates, in this order (`FH_NODES`); free under the 2 h rule from about 00:30 PST 11-27 |
| bh-glx-120-a09u08 | idle; passed the same sweep | not a candidate: only about 6 G of free memory when read at 21:40 PST |
| bh-glx-120-a08u02 | drained by the cluster: its health check `smi_snapshot` failed when our build job 239740 started (22:19 PST) | no, until an admin fixes and resumes it. Four jobs of others had failed or been cancelled on it earlier that day, the last at 12:38 PST |
| bh-glx-120-a08u08 | drained ("erisc tests") | no |
| bh-glx-120-b02u02, b03u02 | drained by the cluster's health check (`dev_count_check`: chips missing) | no |
| bh-glx-120-b03u08 | drained (held by a person) | no |
| bh-glx-120-b02u08, b04u08, b05u02 | down | no |
| bh-glx-120-b04u02, b05u08 | allocated to other users | no |

Other partitions had no idle Blackhole galaxy at 21:40 PST (`bh_sc36_2` is not ours to use).

## Exabox against blx04 (dense, 10Eros-Max, 1344x768, 9 steps = 8 forwards, seed 0, LoFi)

| Clip | blx04 (broker job 688) | exabox |
|---|---|---|
| 6 s (158 frames) | 1042 and 1049 ms/step; gen wall 9.66 and 9.70 s; clip md5 a38d0b828c08289b1323836d82cedb4c | not measured yet (run `smoke6s-1127T063450`, see `tt-project/t778/NOTES.md`) |
| 10 s (243 frames) | 1877 and 1889 ms/step | not measured |

Use these only to place a node, never as an A/B: both arms of an A/B run on the same node in the same job.
