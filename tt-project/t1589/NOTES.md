# Task 1589: shared build of the ltx-rt tip on exabox

## State (run 6018, 2026-12-09 00:37 EST): waiting, nothing submitted

- No bh_wan_machines node can take a build. Read of 00:34 EST (`exabox-read1.txt`, made with `read1.remote.sh`) and
  the probe's read of 00:37 EST:
  - b02u02, b02u08, b03u02: on the keep-off list (DIIM-913, DIIM-963, DIIM-912), all three drained.
  - b03u08: drained, not responding. b05u02: drained (diim-1207-smarton-bus-bar).
  - b04u02: allocated, job 261394 `cg_glx_hold` of cglagovich, 5 days 9 h left. b04u08: allocated; its `.bad` of
    12-07 20:21 EST says 8 of 33 chips read 0xffffffff.
  - b05u08: idle, but its `.bad` of 00:21 EST says the device open failed in job 266835 (Quad note 46d491fb151d248e).
  - None of the five staged nodes has a `.ok` or `.fit` in `/data/smarton/fasth3/nodes/`: the pre-check and staging
    batch that write them belong to task 1557 (`tt-project/t1516/wait1516.sh`).
- No tree has the tip's build key. ltx-rt tip after a fetch: ba296b215de653fbed0076d0a75e3e1915e176db, exabox build
  key 8dbf2bb0fb0881e50c0a3ea60dee997cb89d4640. Stamps under `/data/smarton/fasth3/trees`: t1451 4fdc728bdeb9,
  t764tip bb82109aee38, t767 94edc1c0f93e, t769 a99e1d624c86, t772 bb82109aee38, t847 bb82109aee38, t871 f8599578004a.
- `/data` has 8155 G free.
- This task has submitted no Slurm job and no device job and has changed nothing on exabox (two read-only ssh calls
  over the shared connection). No ledger entry is open for it.
- `tt-project/exabox/submit.sh nodes` prints no node rows while no node has a `.ok` (its `auto` list is the staged
  nodes that have one). For the reason per node use
  `fh-submit.sh --check --mode build --node <the eight nodes>` as `read1.remote.sh` and `probe.sh` do.

## The wait

`tt-project/t1589/probe.sh` (read-only, one ssh at most every 10 minutes, detail in `tmp/t1589/probe.last`) exits 0
when fh-submit.sh's check says a node is `usable now` for a build, or when a `.built` stamp holds the build key of
the ltx-rt this checkout fetched last.

## Next steps once the probe passes (from the project root)

0. `cat tmp/t1589/probe.last`. `ttp machines change list exabox` (run no user-ordered undo). `git fetch origin ltx-rt`
   and take the tip T of that moment. Compute its build key as `probe.sh` does (throw-away index, `fh_build_key`'s
   pipeline). If a `.built` stamp under `/data/smarton/fasth3/trees` has that key: skip steps 2-4, add that tree's
   row to `tt-project/exabox/STAGED.md` as the tip's build, commit, hand off done.
1. Pick the node the probe named. Check once more, read-only, that it is idle and nobody else's job is on it or
   pending for it (`fh-submit.sh --check --mode build --node <node>`, `squeue -w <node>`); stop if not.
2. `mkdir -p /home/smarton/fasth3/data/t1589 && git worktree add --detach /home/smarton/fasth3/data/t1589/ltxrt-tip-<sha7> <T>`
3. `ttp detach build1589 --idle-ok "waits on the exabox broker" -- tt-project/exabox/submit.sh /home/smarton/fasth3/data/t1589/ltxrt-tip-<sha7> --build-only --node <node> --name build-ltxrt-tip --purpose "shared build of the ltx-rt tip"`
   (the default build time stands: at most 30 minutes, never 20). Record cluster, job id, node, start, end and
   purpose with `ttp note`. Hand off waiting, light tier, on the `retry_when` it prints.
4. `ttp machines change add exabox "tree /data/smarton/fasth3/trees/ltxrt-tip-<sha7>: shared build of ltx-rt tip <sha12>" --undo "<rm -rf of that folder over fasth3-exabox-conn ssh>" --expires <ISO time, e.g. 2026-12-13T10:00-05:00>`
5. When the job has ended rc 0 and `.ltxrt-tip-<sha7>.built` holds the key: add the tree's row to the "Built trees"
   table of `tt-project/exabox/STAGED.md` and replace its "Not built yet" paragraph, commit with
   `tt-project/harness/bin/tp-commit`, `git worktree remove /home/smarton/fasth3/data/t1589/ltxrt-tip-<sha7>`.
   A failed job: quote its last 20 log lines and its first error line before naming a cause.

Rules: every ssh over `fasth3-exabox-conn`, plain self-ending sbatch through `submit.sh` only, only partition
bh_wan_machines, never preempt, never a drained or held node, no node reset, no device job on blx04, no speed
measurement.
