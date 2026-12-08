# Task 1464: Flash port, VBench rows of arms S and O (order o569)

State at 18:42 PST 12-07 (run 5393, after the coordinator's update of 18:20 PST: the Beanfield scoring route is open):

- Both exabox Slurm jobs (262934 and 263077) were still PENDING at 18:33 PST (squeue over the shared connection;
  the node ran another user's job 262447). Their drivers `score1445c` and `score1464b` held the locks on the logs,
  so I stopped both with `ttp detach --stop ... --why` at 18:35 PST. The scoring route has no withdraw control
  (`exabox/submit.sh cancel` is for submit.sh runs only), so the two Slurm jobs run to their own end (CPU-only,
  limits 21 and 14 min) and nothing is read from them. No scancel by hand.
- All 10 rows (7 of `list-port.txt` + 3 of `list-port2.txt`, the quick rows first) are in
  `/home/smarton/fasth3/data/t1445/post/vb/list-port-all.txt`, sent with `fasth3-score --list` and no route option:
  detached job `score1464c` of run 5393, route Beanfield, host yyz2-d26u02
  (`/mnt/raid/smarton/fasth3-score/runs/1796696766-1769648`). rc file: `tt-project/state/runs/5393/score1464c.rc`.
- The wait: `probe1464.sh` (passes once score1464c has ended), then `finish1464.sh` posts the note and writes the
  done hand-off. Likely end about 19:05 PST, conservative 19:30 PST.
- On a wake: step 1 of "Next step" below; a list that ended with rows missing is started again as
  `ttp detach score1464d --idle-ok "waits on the scoring host" -- tt-project/harness/bin/fasth3-score --list /home/smarton/fasth3/data/t1445/post/vb/list-port-all.txt`.

## Earlier state (run 5370, superseded by the block above)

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

## Run 5401 (18:45 PST 12-07): rows in, note posted, done
- score1464c (Beanfield host yyz2-d26u02) ended rc 0: 10 scored, 0 failed. All 8 S and O rows are in.
- The finish did not write the hand-off because the fixed rule fired: tracking shot seed 44, S minus O on
  background consistency is -0.0131 (limit -0.004). Judged by hand: reported as a first-pass miss, the rule is
  not rewritten. It is one seed; S's own three seeds on that scene span 0.8974 to 0.9282 on that dimension, so
  one pair cannot tell the speed defaults from seed noise. Imaging quality goes the other way (+0.0258).
- Note `ROWS flash vbench port` posted in 2 parts with `rows1464.py --post` (marker
  `/home/smarton/fasth3/data/t1445/post/vb/ROWS-flash-vbench-port.posted`).
- exabox Slurm jobs 262934 and 263077 (ours, CPU-only scoring, node bh-glx-110-a08u14) were still PENDING at
  18:45 PST, never started; their drivers are stopped, nothing is read from them, no scancel by hand.
- Follow-up named in the hand-off: arm O on the tracking shot at seeds 42 and 43 from S's noise, scored, and the
  background-stability row S against O.
