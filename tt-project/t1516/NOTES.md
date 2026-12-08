# t1516: exabox only through bh_wan_machines

Run 5636 (12-08, from 09:25 EST). State after the 3rd compaction (about 09:36 EST).

## Done
- Step 1 (record): `ttp said` searched; note "EXABOX RULE: ..." sent. The user's recorded words (all relayed by
  the chat agent):
  - ttproject msg 5742, 12-07 14:25 EST: "Exabox: only our DiT nodes, never other partitions or other teams' idle
    nodes. That is bh-glx-120-{b02,b03,b04,b05}u{02,08} via -p bh_wan_machines plus the A67/A89 hosts
    bh-glx-120-a0{6,7,8,9}u{02,08}. Self-ending sbatch only, enqueue right away, never hold a node. Skip nodes
    drained for repair."
  - trays msg 202, 10-13: "submit every sbatch job with -p bh_wan_machines".
  - trays msg 26, 10-05: only the user's list of 16 nodes bh-glx-120-a0{6-9}u{02,08}, b0{2-5}u{02,08}.
  - FastH3 msg 993, 11-27 00:14 EST (chat agent): "... queue on idle BH galaxies in other partitions too" (source of
    the charter's other-partitions wording; msg 5742 is newer and ends it).
  - No record names bh-glx-110-a09u20 or bh_110a_sc16 as allowed.

## Guard design (step 3), not yet written at this point
- `remote/fh-lib.sh`: `fh_wan_nodes` (sinfo node list of bh_wan_machines), `fh_guard <part> [<node>]` (one line,
  return 75); `fh_part` always bh_wan_machines; FH_FALLBACK, FH_NAMED, FH_STAGED_PART empty; FH_STAGED and
  FH_SCORE_OK only nodes of the partition.
- `remote/fh-submit.sh`: guard after option parsing, in `usable()`, new `--guard` mode, and directly before sbatch.
- `remote/fh-move.sh`: guard before `scontrol update`.
- `submit.sh`: `--part` other than bh_wan_machines refused (exit 75) before any ssh; a named `--node` checked on
  the login node before any tree sync.
- `harness/bin/fasth3-score-exabox` + `fasth3-score-nodes.txt`: a line with another partition is refused.
- `EXABOX.md` rules; new test `tt-project/exabox/test_guard_part.sh`.

## Open
- Step 2: cluster state (sinfo, squeue, sacct for 263449, 263726, 263168), cancel ours outside the partition.
- Step 3 cluster proof: refused submit to bh_110a_sc16, `sbatch --test-only -p bh_wan_machines`; remove
  `/data/smarton/fasth3/nodes/bh-glx-110-a09u20.ok` (ledger 8179), close 8078.
- Step 4: match on an idle bh_wan_machines node with t1451's tree and weights (ledger 7943).
- The shared connection was down 09:17-09:3x EST; `fasth3-exabox-conn up` passed at about 09:36 EST.

## Next step
Step 2 in one locked ssh call, then write the guard.
