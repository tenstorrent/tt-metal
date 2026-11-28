# Task 910: exabox node pre-checks, then more of FastH3's inodes freed on /data

Continues #878. Times are PST on 2026-11-27 (the exabox logs and removed.txt print UTC: PST = UTC - 8 h).

## State when it started (18:38-18:49 PST)

- /data (NFS 10.32.13.1:/data, 400,602,352 inodes, shared by all tenants, 100% used): 529,566 free at 18:07,
  378,549 at 18:44, 319,577 at 18:49 (about 12,000 a minute at the end; about 50,000 of the fall is #871's new tree).
- No Slurm reservation. Our jobs: 242370 (t871 build, pending), 242353 and 242372 (scoring, pending).
- No free FastH3 device node: bh-glx-120-a07u02 has a .bad file (8 chips read 0xffffffff), a07u08 is keep-off,
  a06u08 is in other tenants' jobs.

## Node pre-checks (first)

Idle Blackhole galaxy nodes at 18:44 PST, by what may be done with them:

- 25 were pre-checked by #878 between 16:33 and 18:35 PST and none passed (0 of 1412 hugepages free, or too little
  host memory): not repeated, only root changes that setup. Verdicts: `tt-project/t878/stage-*.verdict`.
- 9 are idle but drained by admins (`scontrol show node`: IDLE+DRAIN): never targeted. bh-glx-120-b03u08
  (system-lid-closing-hritwik), b08u02 (prolog dev_count_check), b10u02 (jj-lee-diim-630-broken-eth),
  bh-glx-110-a09u02 (prolog dev_count_check), a09u14 (prolog smi_snapshot), a02u02 and a03u02 (customer demo),
  a04u08 and a05u08 (tyler-bus-bar-testing).
- 3 are plain idle and were in other users' jobs during #878's rounds: bh-glx-120-b04u08 (bh_wan_machines, the
  user's partition, so first), bh-glx-110-a08u14 (bh_110a_sc16), bh-glx-110-c04u02 (bh_sc36_5). All three are in
  fh-lib.sh's FH_STAGED already. `stage.sh` pre-checks them one at a time (`stage-<node>.verdict`).
- Never ours: bh-glx-120-a06u02 and a08u08 (held for others), a08u02, b02u02, b02u08, b03u02, a07u08 (keep-off),
  every bh_sc36_2 node (bh-glx-120-c*).

## Inode clean-up (second), `rm910.sh`, record in `removed.txt`

| target | what it is | why it can go |
| --- | --- | --- |
| trees/t772b (about 57,500 inodes) | a tree (worktree of t48, a77fcfd4b6f) | only failed task #772's chain names it; no job, no process |
| t417/src, t482/src, t496/src (about 49,000 each) | source and build trees of October tasks #417 (done), #482 (blocked), #496 (cancelled) | `git status`: no untracked file; commits 1d8e15320e3, d99262ed7f6, 762cb541151 are in the repository on blx04; the scripts, logs, results and bundles beside `src` stay |
| jit/t769b, t789, t789b, t791, t793, t794, t806, t772b (about 60,000) | kernel caches named after trees that are gone | fh-h3-env.sh names a cache after its tree; a new tree gets a new one |

Kept: trees t764tip, t767, t769, t772, t847, t871; jit/key-bb82109aee38.* (the build key of t764tip, t772 and
t847), jit/t764tip, jit/t769, jit/t772, jit/t767_base_*, jit/t767_s2f_*, jit/t767_s2nc_* (tt-project/t767/exa767.sh
line 54; #900's rep900.sh uses tree t767); t48 (all trees are its worktrees), cpm-cache, uv-cache, python_env,
vbench_env, models, nodes, and everything in t417, t482, t496 except `src`.

## How it runs

`ttp detach run910 -- tt-project/t910/run910.sh` (run 3298): the pre-checks, the clean-up starting 45 s after the
first pre-check's submit (the reason is in run910.sh), then the cold-start step and stage job of a node that passed
its pre-check. Every writing ssh call takes the project's exabox lock and goes over the shared connection.
A relaunch resumes. `finish.sh` is the wait's on_pass_cmd: it commits the state files and writes the hand-off with
`final910.py`; it leaves that to a model run when a node passed or a target is not removed.

Machine ledger: #6495 (tree t772b and the kernel caches), #6496 (the three src trees); `ledger.log`.
