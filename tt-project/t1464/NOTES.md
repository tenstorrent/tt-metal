# Task 1464: Flash port, VBench rows of arms S and O (order o569)

State at 17:35 PST 12-07 (run 5370): no S or O row is in yet; both scoring jobs wait in Slurm's queue on exabox.

- `score1445c` (run 5345, task 1445's `list-port.txt`, 7 rows): exabox Slurm job 262934 on bh-glx-110-a08u14,
  pending behind another user's job 262447 (its limit ends about 19:33 PST) and our older jobs 262544 and 262746.
  rc file: `tt-project/state/runs/5345/score1445c.rc`.
- `score1464b` (run 5370, mine, `/home/smarton/fasth3/data/t1445/post/vb/list-port2.txt`, 3 rows): the clips
  task 1445 rendered but never listed: S stream request seeds 42 and 43, O tracking shot seed 44.
  exabox Slurm job 263077 on the same node. rc file: `tt-project/state/runs/5370/score1464b.rc`.
- Nothing of ours scores on blx04 (no `--blx04`; the driver's "blx04's places score its clips" line applies only
  under that switch, `fasth3-score-exabox` line 405).
- Likely end: score1445c about 20:30 PST, score1464b about 20:45 PST; conservative 21:15 PST. Order due 23:30 PST.

## The rule (fixed before any S or O row was in)
Same scene and seed only; a mean only beside a mean over the same seeds. "Like" = within 0.004 either way.
S is not worse than dense when S minus O is at least -0.004 on each of the three dimensions on each scene
where O has a row (seed 44). O on seeds 42 and 43 was never rendered: not known.

## Files
- `rows1464.py`: reads the VB lines (last 1,500 bytes of each log), writes the table
  `/home/smarton/fasth3/data/t1445/post/vb/ROWS-flash-vbench-port.txt`, prints the two note parts.
  `--post` posts them once (marker `ROWS-flash-vbench-port.posted`); `--finish` also writes the done hand-off.
- `probe1464.sh first|second`: the two waits. `finish1464.sh`: the on_pass_cmd of the second wait.

## Next step on a wake (the finish did not end the task)
1. `python3 tt-project/t1464/rows1464.py` and read what is missing or what failed the rule.
2. score1445c ended with empty logs: start the list again (spec step 3):
   `ttp detach score1464c --idle-ok "waits on the scoring host" -- tt-project/harness/bin/fasth3-score --list /home/smarton/fasth3/data/t1445/post/vb/list-port.txt`
   and wait on its rc the same way. Never `--blx04`, never scancel, no ssh of our own.
3. All rows in but S worse than dense, or S and O like neither reference: judge by hand, then post the ONE note
   `ROWS flash vbench port` (`rows1464.py --post` posts the two parts as they are) and hand off done with the
   answer in `message`.
4. A part of 1,100 characters or more (exit 3): shorten the wording in `build()` and run again.
