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

## Step 2 results (cluster read 09:35-09:40 EST 12-08; raw: tmp/t1516/step2.out, step2b.out, local scratch)
- Coordinator update 09:36 EST: the guard admits only the eight b-row nodes bh-glx-120-b0{2,3,4,5}u{02,08}
  (own list AND the partition's sinfo list) until the coordinator adds the a-hosts.
- `sinfo -p bh_wan_machines -N`: exactly those eight. b02u02, b02u08, b03u02, b03u08, b05u02 drained;
  b04u02 allocated (cglagovich 261394 cg_glx_hold), b04u08 allocated (264541 ttp-bench-optb), b05u08 allocated.
  No node idle -> step 4 does not submit.
- a-hosts bh-glx-120-a0{6,7,8,9}u{02,08}: all in bh_rev_c_sp4_A2A9, drained ("dc-team-assignment-keep-drained").
  The toolkit still names a07u02/a07u08 (FH_NODES, FH_RECHECK, FH_CPU_ONLY, FH_KEEP_OFF) and a06u08
  (FH_STAGED, fasth3-score-nodes.txt).
- FastH3 jobs pending or running: none anywhere -> nothing cancelled.
- Jobs since 12-07 outside the partition (all ended, all bh_110a_sc16):
  a09u20: 262870 pre-check FAILED 7 s; 263168 pre-check OK 6 s; 263225 build OK 10:16 (23:39-23:49 EST 12-07);
  263449 stage, limit 30 min, ran 29:07 (00:25:30-00:54:37 EST 12-08), FAILED 75:0 on its own clock (cold first
  job: kernels compiled, caches written, no clip; "[t1451x] phase render out of time (rc 75)");
  263726 stage, limit 30 min, ran 20:25 (02:24:27-02:44:52 EST), COMPLETED ("1 passed ... in 1166.75s").
  Neither carried a 20-minute limit.
  a08u14: 260611 pre-check and CPU-only scoring jobs 260694 261090 261097 262544 262746 262934 263077
  (limits 21 or 14 min, 3-13 min each; last ended 23:05 EST 12-07).
- Nobody cancelled or preempted; next jobs of others started 4-25 s after ours ended; chips 32x800 at end.
  Our jobs held a09u20 about 60 min and a08u14 about 60 min while others queued.
- Unread chips on our own partition (t1451 pre-checks): b05u08 job 263043 (19:50 EST 12-07) and b04u08 job
  263087 (20:21 EST 12-07): "8 of 33 chips read 0xffffffff". Check whether 1451 told Quad; else tell Quad.
- Cluster: .ok/.fit exist only for bh-glx-110-a09u20 and bh-glx-120-a06u08 (both outside -> remove, ledger).

## Next step (exact)
1. Write the guard: remote/fh-lib.sh (FH_OURS, fh_wan_nodes, fh_guard; fh_part -> $FH_PART; lists cleaned),
   remote/fh-submit.sh (guard after options, --guard mode, in usable(), before sbatch), remote/fh-move.sh,
   submit.sh (--part and named node refused exit 75 before ssh), harness/bin/fasth3-score-exabox +
   fasth3-score-nodes.txt, EXABOX.md, new test_guard_part.sh. Run tests with ttp clip. tp-commit.
2. Cluster: sync toolkit, refused submit proof, sbatch --test-only -p bh_wan_machines, rm the two .ok/.fit,
   ledger entries, close #8179/#8078 as fits.
3. Quad note. 4. probe-idle.sh, result.json (waiting on the idle-node probe).

## Run 5636 after the 5th compaction (09:46 EST)
- Coordinator update 09:43 EST: the charter line was NOT changed; the rule is the coordinator's own decision
  (only bh_wan_machines, nodes sinfo lists for it, checked against the eight b-row names). Hand-off must say
  for each record whose words it is (user's own or a relayer's) and the a-hosts' partition (bh_rev_c_sp4_A2A9).
  All step-1 records are relayed by chat agents; only Quad msg 11662 and the 1200 ban are quoted as the user's words.
- DONE: remote/fh-lib.sh rewritten (FH_OURS, fh_wan_nodes, fh_guard rc 75, lists emptied, fh_part constant).
- TODO in order: fh-submit.sh (GUARD=0, --guard, guard block after options replacing the bh_sc36_2 line,
  usable() check, check before sbatch), fh-move.sh (guard before scontrol update), submit.sh (--part / named
  node refused rc 75 before ssh; remote --guard after toolkit sync), fasth3-score-exabox + score-nodes.txt,
  EXABOX.md, test_guard_part.sh, test_fh_yield.py stub (sinfo -p branch). Then tests, tp-commit, cluster part.

## Run 5636 after the 7th compaction (10:03 EST 12-08): steps 1-3 done

Whose words each record is (for the hand-off; the coordinator writes the charter line from it):
- The user's own words: Quad msg 11662 (11-26 22:08 EST) "wtf? on wan partition we do outrank. if you have important
  work it's fine to kick others. if your work is not important, don't do it!"; the ban on 1200 (FastH3 msg 945).
- A relayer's or the chat agent's: ttproject msg 5742 (12-07 14:25 EST, only our DiT nodes, b-row via -p bh_wan_machines
  plus the A67/A89 hosts), FastH3 msg 1373, FastH3 msg 993 (source of the old other-partitions wording), trays msg 202,
  trays msg 26, Quad msg 13398, FastH3 msg 1388. None allows bh-glx-110-a09u20 or bh_110a_sc16.
- Hosts bh-glx-120-a0{6,7,8,9}u{02,08}: all in partition bh_rev_c_sp4_A2A9, drained
  ("dc-team-assignment-keep-drained"), all but a06u08 not responding. The guard admits only the eight b-row nodes.

Guard (step 3), done:
- Commits on fasth3-opt: 87d9572c5187 (fh-lib.sh: FH_OURS, fh_guard), b5f7d81cf1b6 (fh-submit.sh, fh-move.sh, submit.sh,
  test_guard_part.sh), c8549ef91f3e (EXABOX.md, jobs_md.py). Harness repo: 4c2b9158 (score node list emptied,
  fasth3-score-exabox skips other partitions' lines, test stubs).
- Tests: test_guard_part.sh 17 ok; test_submit_time.sh, test_automove_time.sh, test_allones.sh, test_refrender_time.sh
  rc 0; pytest test_fh_yield.py test_exabox_submit.py test_fasth3_score.py pass (5 skip by their own conditions).
- Cluster proof 09:57 EST (tmp/t1516/step3.out): fh-submit.sh with --part bh_110a_sc16 (node a09u20 and auto), and
  with --node bh-glx-110-a09u20 and --node bh-glx-120-a07u02: rc 75, one "[fh-guard] refused" line each, alloc.log
  1004 lines before and after (nothing submitted). `fh-submit.sh --guard` rc 0. `sbatch --test-only -p bh_wan_machines
  -N 1 --exclusive --time=10 bin/fh-job.sbatch` rc 0 ("to start at 13:20 EST on bh-glx-120-b05u08 ... Preempts:
  263967"): the partition cancels a running job for a new one, so we submit only with -w on an idle node.
- Clean-up: nodes/bh-glx-110-a09u20.ok|.fit and nodes/bh-glx-120-a06u08.ok|.fit removed. Ledger: #8195 (toolkit
  sync), #8196 (files removed), #8179 closed. #8078 (two old run folders of the a09u20 lane) left open, not ours to
  judge here; #7943 and #8180 (tree and weights of t1451, 119 G) kept for step 4.
- No FastH3 job pending or running; nothing was cancelled.

Step 4, not started: at 09:57 EST no bh_wan_machines node was idle (b02u02, b02u08, b03u02, b03u08, b05u02 drained;
b04u02, b04u08, b05u08 run other users' jobs). `sinfo -t idle` also lists drained nodes: the probe compares the state
column to exactly "idle".

Left, in order:
1. Quad note (facts): our jobs held a09u20 and a08u14 about 60 min each while others queued, nobody cancelled; 8 of
   33 chips read 0xffffffff on b05u08 (job 263043) and b04u08 (job 263087) on 12-07.
2. tt-project/t1516/probe-idle.sh (read-only, exits 0 and names the node when one of the eight is exactly idle).
3. Hand off `waiting` on that probe. On the wake: `submit.sh <worktree> tt-project/exabox/jobs/node-check.sh --node
   <node> --time 2 --name stage-check-<node>`, then the two smoke clips with task 1451's scripts (tt-project/t1451/
   exa-smoke1451.sh, match1451.py, drive_t1451.py; tree and weights under /data/smarton/fasth3/t1451), each job at
   most 30 min and never 20, device-lint first, sha256 against blx04's twins
   (/home/smarton/fasth3/data/t1451/match/match.md is task 1451's table for the withdrawn node).

## Hand-off of run 5636 (10:08 EST 12-08): waiting on tt-project/t1516/probe-idle.sh

- Quad note sent (d3878ac78a7c1721): the facts of our jobs on bh-glx-110-a09u20 and bh-glx-110-a08u14. Task 1451 had
  already told Quad of the unread chips on b05u08 and b04u08 (notes 3bdf4a8d5691948c, 135e1a693e59f887).
- Queue of bh_wan_machines at 10:03 EST: b04u02 runs job 261394 (cglagovich, cg_glx_hold, 7-day limit, 6 days left);
  b04u08 and b05u08 run other jobs; nine jobs pend (eight of sosborne, 2.5-3.75 h each, and gsplat-chat1 of another
  project of the user's); five nodes drained. An idle node is unlikely today.
- A plain submit there is not harmless: `sbatch --test-only` answered "Preempts: 263967" with a start at 13:20 EST,
  although fh-submit.sh's header says "we never preempt". Step 4 therefore submits only with --node on a node the
  probe names idle. Whether fh-submit.sh should refuse a submit that --test-only says preempts is a follow-up.
- probe-idle.sh (commit 5f50c20b47ce): exit 0 and the node's name when one of FH_OURS, not on FH_KEEP_OFF or FH_HELD,
  shows state exactly "idle"; detail of the last read in tmp/t1516/probe-idle.last.
- On the wake: read the probe's line, `ttp machines change list exabox`, `ttp lock exabox -- tt-project/exabox/
  submit.sh ...` as in "Left, in order" item 3 above; one ledger entry per new run folder; table under
  tt-project/t1516/match.md; then result.json with cells match-1pass4 and match-fast.

## Run 5668 (12-08, woken by the urgent update: never preempt) — state after its 3rd compaction (10:33 EST)
Order of the update: the submit path and the move script first ask Slurm with `sbatch --test-only` for the same
request and refuse, exit 75 with one line naming the job ids, when the answer says it preempts; no option overrides
it; the move script never takes a pending job to a node whose state is not exactly idle. CPU test of the answer
parser; on the cluster only `--test-only` calls, no job submitted. Then the note 'AUTOMOVE: safe to switch on: yes|no'.
Done and committed:
- root commit 412575b009d4 (fasth3-opt): `fh_preempts` (answer parser: `ok` | `preempts <ids>` | `error <text>`) and
  `fh_no_preempt <what> <sbatch request>` in remote/fh-lib.sh (fails closed: no start time in the answer = refused);
  called in remote/fh-submit.sh directly before the only real `sbatch --parsable`, and in remote/fh-move.sh before
  `scontrol update ... ReqNodeList` with the job's own time limit (`squeue -o %l`); fh-move.sh takes candidate nodes
  only in sinfo state exactly `idle` and reads the state again right before the move; new CPU test
  tt-project/exabox/test_no_preempt.sh (17 ok).
- harness repo commit e017051f: bin/tests/test_fh_yield.py stubs answer `--test-only`; 5 new tests (submit refused on
  a preempting answer and on an answer with no start time, no option or variable overrides, move refused in manual,
  --auto and --dry, move only to exactly idle among 9 other states). 24 passed, 5 skipped (old skips).
- All toolkit tests rerun green: test_guard_part.sh, test_submit_time.sh, test_automove_time.sh, test_allones.sh,
  test_refrender_time.sh, pytest test_exabox_* / test_fasth3_score / test_fasth3_exabox_conn (49 passed).
Residual limit (to go in EXABOX.md and the hand-off, not closed): Slurm's answer is of the moment. A job of ours that
is queued and waits (behind a same-tier job, or a scoring job that waits on our own device job) could still preempt a
lower-tier job that starts on its node later. No idle-only rule was added to submits: the user's rule (msg 1027) is
to queue at once with no idle condition. Moves go only to exactly idle nodes after an ok answer, so they start at once.
Left in this run, in order:
1. cluster proof, `--test-only` calls only: sync the toolkit (rsync as submit.sh does), then ONE ssh call with
   tmp/t1516/step5.sh: alloc.log lines and our queue rows before/after (must not change), `fh_no_preempt` for the
   plain request and per b-row node with -w, the raw answer with `--dependency=afterany:<id>` (does test-only take
   it?), `scontrol show partition bh_wan_machines`, preempt lines of `scontrol show config`, `fh-move.sh --auto --dry`.
2. `ttp machines change add exabox` for the toolkit sync; EXABOX.md lines ~219-228; tp-commit.
3. `ttp note "AUTOMOVE: safe to switch on: yes|no, <why>"`; NOTES.md; `tp-commit --check`; result.json: waiting on
   tt-project/t1516/probe-idle.sh (step 4, the byte match, still waits for an exactly idle bh_wan_machines node).

## Run 5668, after its 4th compaction (10:41 EST): cluster proof done, what is left
Cluster proof of the never-preempt check (toolkit synced; only `--test-only` and read-only calls; results in
tmp/t1516/step5.out and step5b.out, scratch):
- Nothing was submitted: alloc.log 1004 lines before and after; the account's queue rows and the whole queue unchanged
  over each call (10:35 and 10:38 EST). FastH3 jobs in the queue: 0.
- Node states at 10:35 EST: b02u02, b02u08, b03u02, b03u08, b05u02 drained; b04u02 allocated (261394 cglagovich,
  bh_wan_machines), b04u08 allocated (264738, another project of the shared account), b05u08 allocated (263967 asaigal,
  from partition bh_sc5_B2B9_D12). None idle.
- Plain one-node request: Slurm answered "Job ... to start at ... on nodes bh-glx-120-b05u08 ... / Preempts: 263967";
  the guard printed "[fh-guard] refused: plain one-node request would preempt job(s) 263967 ..." and returned 75.
- With `-w <node>` and the full request shape: b05u08 -> `preempts 263967`, refused 75; the other seven (drained, or
  busy with a job of the same tier) -> "allocation failure: Requested node configuration is not available" -> no start
  time -> refused 75. `--dependency=afterany:<id>` is taken by test-only and does not change the answer.
- `fh-move.sh --auto --dry`: no pending job of ours; 3 nodes on the keep-off list, 5 not cleared (no .ok); rc 0.
- The toolkit on the cluster calls sbatch in two places only: fh-lib.sh:110 (test-only) and fh-submit.sh:190 (real).
Cluster facts: SelectType select/graph, PreemptType preempt/partition_prio, PreemptMode CANCEL, no exempt time.
bh_wan_machines has PriorityTier 2; its eight nodes are also in bh_sc5_B2B9_D12 (tier 1), whose jobs ours would cancel.
Design decision (corrects "Residual limit" above): the check fails closed, and on this cluster Slurm names a start
time only when the job can start now. So a FastH3 submit passes only on a node that can take the job now without
preempting (a free node); it no longer waits in Slurm's queue, not even behind our own running job. A refused driver
waits on our side with an idle-node probe (probe-idle.sh). This narrows "queue at once, no idle condition" (msg 1027)
in practice: say so to the coordinator. Not built (the coordinator can order it): allow queueing when every job
running on the named node is in bh_wan_machines (same tier). Left open: the seconds between Slurm's answer and the
job's start. Not seen on the cluster: an "ok" answer (no idle node); another format would be refused (safe side).
Update of 10:38 EST (task 1514 folded here): ledger entries 7943, 8078, 8180 now end 2026-12-13 10:00 EST (step 4
uses the t1451 tree and weights). Toolkit edits were committed (412575b009d4).
Left, in order: (a) `ttp machines change add exabox` for the synced toolkit with the never-preempt check;
(b) EXABOX.md lines ~219-228, tp-commit; (c) `ttp note "AUTOMOVE: safe to switch on: yes, ..."` and the step note;
(d) `tp-commit --check`; result.json: waiting on tt-project/t1516/probe-idle.sh, wake_tier standard; the wake does
step 4 (pre-check batch on the idle node, then the two smoke clips, sha256 against blx04's twins).

## Run 5668, end (10:44 EST): guard step closed, hand-off `waiting` on probe-idle.sh
Done since the section above: ledger entry #8212 (toolkit on the cluster synced with the never-preempt check; ends
12-09 10:00 EST, self-closing); EXABOX.md has the rule and what it means on this cluster (bfa5762b8d99); the note
"AUTOMOVE: safe to switch on: yes, ..." is sent (limits named: no real move seen yet with the check, the seconds
between Slurm's answer and the start stay open). probe-idle.sh at 10:42 EST: no idle node.
Next run (woken when probe-idle.sh names an idle node N): step 4 as in "Step 4 plan" above. With the new check the
submit itself refuses (exit 75) if N cannot take the job at once: then submit nothing and wait on the probe again.
Each job of step 4 (pre-check, then the two smoke clips) needs N free at its own submit: submit the next one only
after the one before it has ended.

## Run 5699 (12-08, from 11:10 EST): step 4 made mechanical

- 11:11 EST b05u08 read idle; by 11:18 EST it was allocated to job 264780 (amorrison, bh_sc5_B2B9_D12,
  3 h limit) before a model wake could submit. Lesson: the submits are done by a detached driver.
- 11:15 EST coordinator update (schedule exabox-automove stays off until one real submit with the
  never-preempt check is seen clean; is there a submit option or QoS under which our job cannot preempt?).
  Answer sent as note "NO-PREEMPT OPTION: none.": Slurm 25.05.4, preempt/partition_prio, PreemptMode CANCEL;
  bh_wan_machines is PriorityTier 2, bh_sc5_B2B9_D12 PriorityTier 1 over the same eight nodes; only QoS
  `normal`; sbatch has no such option. Residual: the 1-2 s between the `--test-only` answer and the real
  sbatch. So every submit also needs the node exactly idle with an empty queue (call1516.sh checks it).
  Read-only evidence: tmp/t1516/readB.txt.
- `call1516.sh <node> check|stage`: one guarded submit (node in FH_OURS, worktree t1451 at 9ef37adb150f
  and clean, remote tree twin, node exactly `idle`, queue empty). Exit 75 = nothing submitted; 7 = outcome
  not known (resolve with `submit.sh jobs`, never guess). Run names in tmp/t1516/chk.run, stage.run.
- `wait1516.sh`: the detached driver. Launched 11:28:52 EST as
  `ttp detach wait1516 --idle-ok "..." --resumable -- bash tt-project/t1516/wait1516.sh` (pid 414861),
  time cap 12-09 03:28 EST. Log `tt-project/state/runs/5699/wait1516.log`, rc `.../wait1516.rc`.
  State in tt-project/t1516/state/ (end, check.pending, stage.pending, chk.<node>.run, fit.<node>,
  bad.<node>, stage.run, stage.<n>.done, stage.matched).
  Exit: 0 match table written, every sum equal; 3/4 the match's own (input missing / a sum differs);
  6 no idle node before the cap; 8 stage runs used up or a run/fetch that failed; 9 pre-check failed on a
  node; 10 a set-up check failed; 14 a submit whose outcome is not known.
  It writes ledger entries itself (`ttp machines change add exabox`, 5 d), the sacct evidence for the
  AUTOMOVE-FIRST line to tmp/t1516/submit-sacct.txt, the match to /home/smarton/fasth3/data/t1516/match and
  tt-project/t1516/match.md, and tp-commits tt-project/exabox/JOBS.md after a fetch.
- 11:30:33 EST the driver read b05u08 idle and started the pre-check submit (check.pending).

### Next step (judging wake, after `ttp detach --check .../runs/5699/wait1516.rc` passes)
1. Read the tail of wait1516.log and the rc.
2. rc 0: read tt-project/t1516/match.md (frames, sha256 per clip against blx04's twins), fix any wording
   left from task 1451 (node name), tp-commit it. Note each Slurm job (job id, node, start, end, purpose;
   from tt-project/exabox/JOBS.md). Judge tmp/t1516/submit-sacct.txt: no other user's job on the node
   PREEMPTED or CANCELLED at our submit or start time -> `AUTOMOVE-FIRST: clean`. Check the ledger entries.
3. rc 9: read the pre-check log (fetched run under /home/smarton/fasth3/data/exabox/), tell Quad of a chip
   that does not read, never reset; relaunch the driver (it skips bad.<node>).
4. rc 14: `tt-project/exabox/submit.sh jobs`, settle the pending submit by hand, remove the .pending file,
   relaunch. rc 6: the lane is stated as not available on bh_wan_machines, with the reason.
5. Hand-off per the spec's step 5; `tp-commit --check` lists none of ours.

## Run 5733 (12:10-12:35 EST 12-08): what RUN_RC=11 was, loop removed, byte match cannot be made now
Coordinator update: the driver of run 5699 submitted a pre-check about every 6 minutes, each ending RUN_RC=11.
- Driver stopped 12:16 EST by its process group (414861); no `*.pending` in state/, nothing of ours in squeue (12:17 EST).
- What RUN_RC=11 was (cluster read tmp/t1516/step6.out, 12:17 EST): not a refusal on 4 of 5 tries. Each pre-check
  batch really ran on bh-glx-120-b05u08 (bh_wan_machines, 2 min limit) and FAILED exit 30 in 0-1 s: Slurm jobs
  265152 (11:31:35 EST), 265162 (11:38:11), 265198 (11:45:41), 265230 (11:59:41). nodes/bh-glx-120-b05u08.bad:
  "8 of 33 chips read 0xffffffff (clock, id or firmware; clocks as found: 24x800 8x4294967295 ): the board needs a
  reset by the cluster's admins" (as task 1451's job 263043, 12-07 19:50 EST). fh-run.sh then had no usable node
  ("submit refused: no usable node now") and ended RUN_RC=11; wait1516.sh read that as "refused, never ran" and
  tried again. The 11:55:20 EST try (run stage-check-b05u08-1208T165159) was a true refusal, nothing submitted:
  "[fh-guard] refused: ... would preempt job(s) 265200 (the answer of sbatch --test-only): FastH3 never preempts".
- AUTOMOVE-FIRST evidence: four real guarded submits started on an exactly idle node; no other user's job on the node
  shows PREEMPTED. 265200 (t9730bf16, another project's on the shared smarton account, partition bh_sc5_B2B9_D12) ran
  11:52:41-11:55:41 EST and shows "CANCELLED by 4316" (4316 = smarton): FastH3 had no job pending or running then
  (ours of 11:55:20 was refused, no job id) and the same job name restarted as 265236 at 12:02:41 EST: cancelled by
  its own project. No fh-move.sh move ran: the line covers submits only.
- Fixed: wait1516.sh is one shot (no idle node: exit 6; a refused submit or a pre-check that ends RUN_RC=11/75:
  node marked state/bad.<node>, exit 11; never a second try). probe-idle.sh reads the cluster at most once per
  10 minutes (tmp/t1516/probe-idle.stamp) and skips nodes with state/bad.<node>.
  state/bad.bh-glx-120-b05u08 is set; remove it only after Quad says the board was reset (note to Quad queued,
  1a42ec40a6a89af5).
- Cluster at 12:22 EST: b02u02, b02u08, b03u02, b03u08, b05u02 drained; b04u02, b04u08, b05u08 in use by others.
- Ledger: 7943, 8078, 8180 already end 2026-12-13 10:00 EST (extended by an earlier run; the lane uses tree t1451
  and its weights). Run folders of the five pre-check runs: entries 8226, 8228-8231 (end 12-13).
- tt-project/exabox/JOBS.md rewritten with the four jobs (commit 2e6a66f47582).

### Next step (on the wake: probe-idle.sh passed, a node other than b05u08 reads exactly idle, or its mark is gone)
1. `ttp detach wait1516 --idle-ok "waits on its own exabox run" -- bash tt-project/t1516/wait1516.sh` ONCE (remove
   state/end first if the cap in it is over). It submits one pre-check and, on a pass, the stage run, then waits on
   that run only. Exit 6 or 11: hand back `waiting` on the probe; never launch it a second time in a wake.
2. rc 0: tt-project/t1516/match.md (frames, sha256 per clip against blx04's twins); the old steps 2-5 above apply.

## Run 5904 (19:58-20:2x EST 12-08): no usable node all day; handed off done, the byte match is the one step left
- Woken with the probe still at "not yet". Cluster read 19:58 EST (one call, shared connection): b02u02, b02u08,
  b03u02, b05u02 drained (bus-bar and reset-soak reasons), b03u08 drained and not responding, b04u02 and b04u08
  allocated to others, b05u08 exactly idle but carrying our bad mark.
- b05u08 since our four failed pre-checks (sacct on the node, 11:00-18:40 EST): no reboot (BootTime 12-07 05:04 EST),
  no job that looks like a board reset. Of the 14 later jobs of others on it 9 ended FAILED (8 within 2-7 minutes,
  one after 35), 2 were preempted (one after 3 h 27 min), 1 was cancelled by its owner and 1 completed (a venv
  build by its name). Nothing shows the 8 unread chips are back, so no pre-check was submitted in this run. No Slurm job of FastH3's was submitted, pending or running in this run.
- AUTOMOVE-FIRST evidence re-read in the same sacct: the jobs PREEMPTED on b05u08 on 12-08 ended 11:04, 12:48 and
  16:24 EST, each as another wan job of another user or project started (264805 t9687blkb of another project on the
  shared account, 265371, 266106). None is at a FastH3 submit or start (11:31:35, 11:38:11, 11:45:41, 11:59:41 EST).
- Changed: a bad mark (state/bad.<node>) now counts for 24 h from its time in probe-idle.sh and wait1516.sh (the
  charter: a failed node is left out "until a later pre-check passes"); wait1516.sh touches it again on each failed
  pre-check, so a broken node gets at most one seconds-long pre-check a day. b05u08's mark is of 12:21 EST 12-08.
- Hand-off: done, cells record, cancel, guard finished; match-1pass4 and match-fast not run (no usable node), the
  lane stated as not available on bh_wan_machines; follow-up `continue:` waits on probe-idle.sh and launches the
  one-shot driver once ("Next step" of run 5733 above still applies; remove state/end first: its cap, 03:28 EST
  12-09, will be over).
- Ledger entries the follow-up owns: 7943, 8078, 8180 (tree, weights, old run folders; end 12-13 10:00 EST) and
  8226, 8228-8231 (the five pre-check run folders of b05u08; end 12-13).

## Run 5909 (task 1557, the continue of 1516; 20:06-20:15 EST 12-08): probe still "not yet", handed off waiting on it
- Probe run once at 20:09:44 EST (under `ttp lock exabox`, one sinfo over the shared connection), exit 1:
  b02u02, b02u08, b03u02, b05u02 drained; b03u08 drained and not responding; b04u02, b04u08 allocated to others;
  b05u08 idle but carrying our bad mark of 12:21 EST 12-08 (it counts until 12:21 EST 12-09). Same picture as
  19:58 EST. Nothing submitted, no Slurm job of FastH3's pending or running, no driver alive (process list read).
- state/end removed (its cap was 03:28 EST 12-09; no driver was alive): the next launch writes a new 16 h cap, so
  the wake's step is the one detach command, with no "if the cap is over" before it.
- Ledger read: 7943, 8078, 8180, 8226, 8228-8231 all open, end 2026-12-13 10:00 EST; the lane still needs the tree
  and weights, nothing extended or closed.
- No note to Quad in this run: the 8 unread chips of b05u08 were told in note 1a42ec40a6a89af5 (run 5733).

### Next step (light wake, once tt-project/t1516/probe-idle.sh exits 0)
1. Once, never a second time in a wake:
   `ttp detach wait1516 --idle-ok "waits on its own exabox run" -- bash tt-project/t1516/wait1516.sh`
2. Hand off `waiting`, wake_tier standard, retry_when the `ttp detach --check ...` line it prints.
3. The judging wake reads wait1516.rc: 0 -> tt-project/t1516/match.md, tp-commit, a `ttp note` per Slurm job,
   the AUTOMOVE-FIRST line from tmp/t1516/submit-sacct.txt; 6 -> waiting on the probe again; 9 or 11 -> the node
   is marked for 24 h, tell Quad of chips that do not read, waiting on the probe; 14 -> `tt-project/exabox/submit.sh
   jobs`, settle by hand before any submit; 8 -> quote the job log's last 20 lines and first error line.

## Run 5938 (task 1557; 21:08-21:2x EST 12-08): probe passed, the one-shot driver launched once
- Probe of 21:07 EST: bh-glx-120-b04u08 reads idle (b05u08 still carries our bad mark of 12:21 EST 12-08).
- Read before the launch (21:09 EST): no driver alive (process list), no `*.pending` in state/, state/end absent,
  shared connection up, `ttp lock --probe exabox` free, worktree t1451 at 9ef37adb150f and clean, blx04's twins
  present (/home/smarton/fasth3/data/t1422/out/srv/srv-ex4fl-10-{f4-eu,f3r1-2e}-s44.yuv, 376233984 bytes each).
- 21:10 EST launched ONCE: `ttp detach wait1516 --idle-ok "waits on its own exabox run" -- bash
  tt-project/t1516/wait1516.sh` (pid 2402599). Log tt-project/state/runs/5938/wait1516.log, rc .../wait1516.rc.
  Never launch it a second time for this wake.

### Next step (judging wake, standard tier, once
`tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/5938/wait1516.rc` passes)
1. Read the tail of runs/5938/wait1516.log and wait1516.rc.
2. rc 0: check tt-project/t1516/match.md (frames, sha256 per clip, both equal to blx04's twins; fix a node name left
   from task 1451; no speed number from exabox goes in the answer), tp-commit it, a `ttp note` per Slurm job
   (cluster, job id, node, start, end, purpose; from tt-project/exabox/JOBS.md), the AUTOMOVE-FIRST line from
   tmp/t1516/submit-sacct.txt, ledger entries (7943, 8078, 8180, 8226, 8228-8231 and the driver's new ones).
3. rc 6: waiting on probe-idle.sh again. rc 9 or 11: node marked 24 h (state/bad.<node>); read the fetched
   pre-check log, tell Quad of chips that do not read (never reset), waiting on the probe.
   rc 14: `tt-project/exabox/submit.sh jobs`, settle by hand before any submit. rc 8: quote the job log's last 20
   lines and first error line. rc 3/4: the match's own (input missing / a sum differs): read
   /home/smarton/fasth3/data/t1516/match/match.log.

## Run 5941 (task 1557; 21:14-21:3x EST 12-08): the driver's rc 11 judged, the probe now applies the fabric health rule

- rc 11 of the launch of run 5938 (log tt-project/state/runs/5938/wait1516.log): the probe named bh-glx-120-b04u08 idle at
  21:07 EST; the driver's pre-check submit (run stage-check-b04u08-1209T020909) was REFUSED by our own guard three times
  (21:09:19, 21:11:20, 21:13:20 EST; tmp/t1516/call-check.log, remote run.log):
  `[fh-submit] bh-glx-120-b04u08: the cluster's last fabric health check of it did not pass
  (263787|fabric-health-bh-glx-120-b04u08|PREEMPTED)`, then RUN_RC=11 "device job none none".
  No Slurm job of FastH3's was submitted, queued or run. No chip was read. Nothing was reset. Nobody was displaced.
- Why the guard said so (one read-only cluster read, 21:15 EST, tmp/t1516/step7.sh, .out, .err): the cluster's fabric
  health job 263787 on b04u08 started 10:00:17 EST 12-08 and was cancelled at 10:02:47 "DUE TO PREEMPTION", 2.5 min into
  its test suite: it gave no verdict. The one before, 260550 (01:31-01:38 EST 12-07), COMPLETED. fh-submit.sh (lines
  98-99) takes the last one of 3 days that is not PENDING and wants COMPLETED. The rule stays as it is: our own pre-check
  job 263087 of 20:21 EST 12-07 (later than 260550) read 8 of 33 chips as 0xffffffff on b04u08
  (/data/smarton/fasth3/nodes/bh-glx-120-b04u08.bad), so a missing fresh verdict is no reason to loosen it.
  b04u08 passes that rule again when a new fabric-health job COMPLETEs there, or when 263787 leaves the 3-day window
  (about 10:00 EST 12-11).
- Quad was NOT sent a new note: no chip was read in this run (the earlier unread chips of b04u08 and b05u08 are in notes
  3bdf4a8d5691948c, 135e1a693e59f887, 1a42ec40a6a89af5; Quad's own check job 266603 ran on b04u08 19:36-20:39 EST 12-08).
- AUTOMOVE-FIRST: clean. tmp/t1516/submit-sacct.txt, block `pre-check stage-check-b04u08-1209T020909 RUN_RC=11`: no job of
  ours; the only job on b04u08 since our submit time is losullivan's 266699 (RUNNING from 21:12:51 EST), no other
  user's job PREEMPTED or CANCELLED. Schedule exabox-automove untouched (off).
- probe-idle.sh changed (this run): its one ssh call now also reads the last fabric-health job of each of the eight
  nodes (sacct, 3 days) and the "N chip(s) on the bus, N bound" line of that job's log, and an idle node passes only
  under the same rule as fh-submit.sh (COMPLETED or none; 32/32 or no such line). Else the probe passed on a node the
  submit then refuses: a launch and a standard wake for nothing (this run). Same wait line as before; detail in
  tmp/t1516/probe-idle.last. Tested against a stub connection (10 cases) and once for real (21:20 EST, under
  `ttp lock exabox`): not yet.
- State of the eight at 21:20 EST 12-08 (probe-idle.last): b02u02, b02u08, b03u02, b05u02 drained; b03u08 drained and
  not responding; b04u02, b04u08, b05u08 allocated to others. Last fabric health: b04u02 260531 COMPLETED 32/32,
  b05u08 257867 COMPLETED 32/32, b04u08 263787 PREEMPTED, b03u02 259385 PREEMPTED.
  Marks here: state/bad.bh-glx-120-b05u08 (until 12:21 EST 12-09), state/bad.bh-glx-120-b04u08 (until 21:13 EST 12-09).
  Realistic candidate: b04u02, when its holder leaves it exactly idle.
- Ledger: the driver added #8410 (run folder stage-check-b04u08-1209T020909, ends 12-13 21:09 EST). 7943, 8078, 8180
  (tree and weights, 119 G) end 12-13 10:00 EST; 8226, 8228-8231 end 12-13 11:31-11:59 EST. Left open: the lane still
  needs the tree and weights. Extend them before 12-13 if the match is still open then.

### Next step (light wake, once `/home/smarton/fasth3/tt-metal/tt-project/t1516/probe-idle.sh` exits 0)
1. `rm -f tt-project/t1516/state/end` if its cap (12-09 13:09 EST, epoch 1796839744) is over.
2. Once, never a second time in a wake:
   `ttp detach wait1516 --idle-ok "waits on its own exabox run" -- bash tt-project/t1516/wait1516.sh`
   and hand off waiting on the retry_when it prints (the judging wake is standard tier; its steps are in the section
   of run 5938 above).

## Run 6010 (task 1557, 12-09 00:03-00:30 EST): mark on b05u08 lifted, driver ran once: rc 8, its chips do not answer
- Woken by the coordinator: after user msg #4346 FastH3's device jobs leave blx04 for bh_wan_machines nodes and this
  byte match goes first tonight.
- One read of the cluster at 00:06 EST (tmp/t1516/step8.out): b02u02, b02u08, b03u02, b03u08, b05u02 drained; b04u02
  held by another user's 7-day job; b04u08 running another user's 6 h job (and its last fabric health job 263787 is
  PREEMPTED); b05u08 exactly idle since 23:56:56 EST 12-08. No FastH3 job pending or running. The pending wan jobs
  of others ask for other nodes or are held; none waits for b05u08.
- b05u08 after our four failed pre-checks of 11:31-11:59 EST 12-08: jobs of others failed through the afternoon, then
  five jobs of one user COMPLETED 21:29-23:56 EST 12-08 (266719, 266726, 266768, 266769, and 266772 of 37 min 55 s).
  No fabric health job since 257867 (12-07, 32 of 32). No proof the 8 chips read again; the pre-check is the proof.
- Decision: our own 24 h mark on b05u08 (of 12:21 EST 12-08, run 5904's setting) lifted 12 h early, by rename to
  state/lifted-1209T0010.bad.bh-glx-120-b05u08. Why: the only idle node; the charter's rule is "left out until a later
  pre-check passes"; the toolkit's own skip after an unfit record is 12 h and was over at 23:59 EST; the evidence
  above. A failed pre-check marks the node again (the driver does it), Quad is told, no reset.
- 00:10:21 EST probe-idle.sh exit 0 (b05u08). state/end not over (cap 12-09 13:09 EST), kept.
- 00:10:27 EST launched once: `ttp detach wait1516 ...`, pid 2686786, log and rc in tt-project/state/runs/6010/
  (wait1516.log, wait1516.rc). Pre-check run stage-check-b05u08-1209T051030 submitted (rc 0).
- 00:10:57-00:10:59 EST pre-check job 266829 on b05u08 COMPLETED and wrote a pass. THE PASS WAS FALSE: the node file
  of that job reads `chips=33 aiclk_as_found=` (empty) and `fw=` (empty): no chip answered a clock or firmware read.
  The check only counted chips that read all ones (fh_allones), and an empty read is not all ones. (My 00:14 EST
  note "every chip read" was wrong; corrected by note at 00:27 EST.) Task 1573's pre-check 266833 passed the same way.
- 00:12:26-00:13:53 EST staging job 266835 on b05u08 FAILED, exit 77, after 87 s; the driver ended rc 8 at 00:16:04 EST
  (tt-project/state/runs/6010/wait1516.log, wait1516.rc). Log: /home/smarton/fasth3/data/exabox/stage-b05u08-1209T051212/
  job-266835.out. First error line (line 67):
  `E       RuntimeError: Query mappings failed on device 0 (0000:01:00.0): No such device`
  Last lines: `1 error in 3.15s`, `T1451X_PYTEST_FAIL rc=1`, `[t1451x] phase render failed rc=6: one more try`,
  `[t1451x] job 266835 ran out of time and added no clip, forward, leaf or kernel (clips, forwards, files: 0 0 28707):
  exit 77, no repeat`, `T1451X_EXIT=77`. Cause by these lines and the node file: the chips of b05u08 do not answer.
  No clip, no match. No reset by us.
- Fix of the hole, commit 6230cbd28059 (fasth3-opt): fh_reads in exabox/remote/fh-lib.sh counts the chips whose clock
  file reads as a positive number that is not all ones; fh-job.sbatch and jobs/node-check.sh fail a node (exit 30,
  unfit record) with under 32; cases in exabox/test_allones.sh (29 lines ok, PASS; the other exabox tests 0 FAIL).
  Synced to /data/smarton/fasth3/bin at 00:20 EST (md5 equal both sides; ledger 8455).
- Remote at 00:22 EST (tmp/t1516/step10.out): nodes/bh-glx-120-b05u08.fit removed (it was written by task 1573's job
  266833; its ledger entry 8443 names it), a record of the failure appended to nodes/bh-glx-120-b05u08.bad (ledger
  8454; fh-submit.sh skips the node for 12 h, until about 12:22 EST 12-09, for all but pre-check and repair jobs).
  Ledger 8441 (the .fit of our job) closed. Run folders: ledger 8440, 8442.
- Local marks (state/): bad.bh-glx-120-b05u08 set again 00:19 EST 12-09 (holds to 00:19 EST 12-10), fit.b05u08 removed;
  bad.bh-glx-120-b04u08 of 21:13 EST 12-08 kept (holds to 21:13 EST 12-09); stage.1.done (the driver stops after 3
  stage runs with no clip pair); end = cap 12-09 13:09 EST.
- Quad told (note 46d491fb151d248e). Slurm jobs noted (266829, 266835). AUTOMOVE-FIRST: clean (tmp/t1516/
  submit-sacct.txt: on b05u08 only 266829, 266833, 266835, all the FastH3 toolkit's; nobody PREEMPTED).
- The coordinator's 00:13 EST order (queue the pre-check and staging batch behind others as a pending sbatch): NOT
  done, nothing queued. Reads at 00:23-00:27 EST (tmp/t1516/step11.out, step13.out): the one node left, b04u08, runs
  job 266786 of another user in partition bh_sc5_B2B9_D12 (started 23:57:46 EST 12-08, 6 h limit, so until 05:58 EST
  at the latest). A bh_wan_machines job on such a node does not pend behind it: Slurm's --test-only answered "would
  preempt job(s) 265200" in the same case on 12-08 11:55 EST, and the guard refuses that. Its last fabric health
  check (263787, 12-08 10:00 EST) still reads PREEMPTED, which fh-submit.sh refuses for every job. The other six
  nodes: five drained, b04u02 held by job 261394 of another user (7-day limit). probe-idle.sh exit 1 at 00:26 EST.

### Next step (light wake on `/home/smarton/fasth3/tt-metal/tt-project/t1516/probe-idle.sh`)
- Probe exit 0 names an exactly idle node without a local mark. Then once per wake:
  `ttp detach wait1516 --idle-ok "waits on its own exabox run" -- bash tt-project/t1516/wait1516.sh`
  (first `rm -f tt-project/t1516/state/end` if the cap of 12-09 13:09 EST is over), and judge wait1516.rc as in the
  section of run 5938 above. rc 8 again: quote the job log's last 20 lines and first error line.
- b05u08 comes back only after the cluster's admins repaired it: the pre-check now fails it while its chips are
  silent. b04u08 comes back when it is idle AND a newer fabric health check of it passed (`sacct -a -X -n -P --name
  fabric-health-bh-glx-120-b04u08 -S now-4days -o jobid,state,start,end`); its local mark then may be lifted by
  rename, as was done for b05u08, with the reason written here.
- Never submit on a node that runs a job of the other partition (bh_sc5_B2B9_D12): that is a preempt, not a queue.

## Run 6042 (task 1557, 12-09 01:13-01:30 EST): Quad repairs b05u08; re-test rule added; nothing submitted

- Coordinator update of 00:45 EST 12-09 (Quad note f66c232a4706b8dc): Quad sends its own self-ending job to
  bh-glx-120-b05u08 (reset with rescan, then a chip recount) and will tell FastH3 the count. Never run beside that job,
  never reset the node. Once Quad reports 32 chips, or the node is idle again after their job, a new pre-check and
  staging batch of ours may re-test it.
- One cluster read at 01:14 EST 12-09 (tmp/t1516/step14.out): b02u02, b02u08, b03u02, b03u08, b05u02 drained; b04u02
  held by job 261394 (7-day); b04u08 runs job 266786 of the other partition (bh_sc5_B2B9_D12, since 23:57:46 EST 12-08,
  6 h limit; a submit of ours there would preempt it); b05u08 runs job 266878 `quad-t15453-cleanbox` (Quad's, shared
  account, since 00:58:06 EST, limit 1:10:00, so it ends by 02:08:06 EST at the latest). No job of our toolkit is
  pending or running. The pending bh_wan_machines jobs of others ask for drained nodes or b04u02, none for b05u08.
  Remote mark /data/smarton/fasth3/nodes/bh-glx-120-b05u08.bad of 00:21:59 EST stands; no .fit.
- Nothing submitted in this run: no node was idle, and b05u08 held Quad's job.
- Change: our local 24 h mark state/bad.bh-glx-120-b05u08 (00:19 EST 12-09) would have kept the node out until 00:19
  EST 12-10, against the update. probe-idle.sh and wait1516.sh now skip a mark when `state/retest.<node>` is newer
  than `state/bad.<node>` (the local twin of the toolkit's `.fit -nt .bad`). state/retest.bh-glx-120-b05u08 written
  at 01:19 EST with the reason. A failed pre-check touches the mark again, so the node is left out again. The remote
  toolkit lets a `stage-check*` job through its own .bad skip, and only a pre-check with 32 chips answering writes the
  .fit that opens the node for the staging job. Tested on a scratch folder (mark only: out; retest newer: in; mark
  touched again: out).
- Not done on purpose: no pending sbatch behind Quad's job (the spec's "exactly idle" and call1516.sh's refusal of a
  node that is not idle stay).

### Next step (light wake on `/home/smarton/fasth3/tt-metal/tt-project/t1516/probe-idle.sh`)
- Probe exit 0 names an exactly idle node (b05u08 after Quad's job, most likely). Then once per wake:
  `ttp detach wait1516 --idle-ok "waits on its own exabox run" -- bash tt-project/t1516/wait1516.sh`
  (first `rm -f tt-project/t1516/state/end` if the cap of 12-09 13:09 EST is over), hand off waiting on the
  retry_when it prints, and judge wait1516.rc as in the section of run 5938 above.
- rc 9 or 11 on b05u08 after the repair: the chips still do not open. Tell Quad (`ttp note --to Quad`, ending
  `[Authored by AI]`) with the pre-check's chip count; no reset by us; back to the probe (the mark is touched again;
  a later repair needs a new `touch state/retest.<node>` with the reason written here).
- rc 0: check tt-project/t1516/match.md, commit it, `ttp note` each Slurm job (cluster, job id, node, start, end,
  purpose), post `ROWS` with the two byte pairs at once, AUTOMOVE-FIRST from tmp/t1516/submit-sacct.txt.
- The points of run 6010's next step on b04u08 and on the other partition still hold.

## Run 6066 (task 1557, 12-09 01:50-01:56 EST): spec update only; nothing submitted

- Woken by a spec change: the Flash text rung follow-up (seeds 42 and 43 of four shapes) that the daemon folded in at
  01:36 EST is task 1603's. Nothing done for it here (acked by `ttp note`).
- No new cluster read by this run (exabox is a bonus now, message id 4379: one read a wake). The model-free probe's own
  read of 01:43:24 EST (tmp/t1516/probe-idle.last): no node idle. bh-glx-120-b05u08 now reads `drained` (after Quad's
  job 266878); b02u02, b02u08, b03u02, b03u08, b05u02 drained; b04u02 and b04u08 allocated to others. probe-idle.sh
  exit 1 at 01:51 EST.
- Tracked files: `tp-commit --check` lists none of this task (probe-idle.sh and wait1516.sh were committed in
  0b2b06ff8993).
- Next step unchanged: the light wake on probe-idle.sh, then the one detach of wait1516.sh (section of run 6042).
  A drained b05u08 is never targeted; it comes back only when Slurm shows it idle and not drained.

## Run 6536 (task 1557, 12-10 03:53-04:0x EST): probe passed on bh-glx-120-b03u08, driver launched once

- Woken by probe-idle.sh exit 0 at 03:53:28 EST 12-10: `idle: bh-glx-120-b03u08` (drained until 12-09; now exactly idle,
  no local mark, fabric health rule passed in the probe's own read).
- Read-only checks before the launch: no wait1516/call1516 process alive, no `*.pending` in state/, worktree t1451 at
  9ef37adb150f and clean, `ttp occupancy exabox --step test` free, shared connection up. The exabox ledger shows
  ttproject's own holds on its own pending jobs 267330 and 266813 (entry 8737, its eth-freeze stop): not ours, untouched.
- The cap in state/end (12-09 13:09 EST) was over: removed. Launched once at 03:54:37 EST:
  `ttp detach wait1516 --idle-ok "waits on its own exabox run" -- bash tt-project/t1516/wait1516.sh`
  (pid 2032609; log and rc in tt-project/state/runs/6536/wait1516.{log,rc}; new cap 12-10 19:54 EST).
- Pre-check: run stage-check-b03u08-1210T085439, Slurm job 269549 on bh-glx-120-b03u08, submitted 03:54:51 EST,
  passed by 03:56:03 EST (every chip read, host memory fine; state/fit.bh-glx-120-b03u08 written).
- Staging batch with the two smoke clips: run stage-b03u08-1210T085607, first Slurm job 269553, submitted 03:56:19 EST
  to the same node (--time 30, --repeat 4).

### Next step (judging wake, standard tier, once
`tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/6536/wait1516.rc` passes)
- rc 0: check tt-project/t1516/match.md (frames and sha256 per clip, both equal to blx04's twins), commit it with
  tp-commit, `ttp note` each Slurm job (cluster, job id, node, start, end, purpose; rows in tt-project/exabox/JOBS.md),
  post `ROWS` with the two byte pairs, AUTOMOVE-FIRST from tmp/t1516/submit-sacct.txt, then the ledger (spec step 4).
- rc 8: quote the stage job log's last 20 lines and first error line (fetched under
  /home/smarton/fasth3/data/exabox/stage-b03u08-1210T085607) before naming a cause. rc 4: a sum differs: read
  /home/smarton/fasth3/data/t1516/match/match.md. rc 14: `tt-project/exabox/submit.sh jobs`, resolve by hand, never
  submit again before that. rc 9/11: node marked; chips that do not read go to Quad by note; back to the probe.

## Run 6542 (task 1557, 12-10 04:21-04:30 EST): driver rc 0 judged, byte match recorded, task done

- wait1516.rc of run 6536 is 0. Match table tt-project/t1516/match.md (commit 9c55e27175e7 and the one after):
  both smoke clips from bh-glx-120-b03u08 (bh_wan_machines) equal blx04's twins: 243 frames each, every frame byte
  for byte, crc32, latent, noise and request sums equal. Checked by hand at 04:22 EST: sha256 of the decoded frames,
  exabox (parts/clips.sha256 of run stage-b03u08-1210T085607) against `fasth3-cpu sha256sum` of
  /home/smarton/fasth3/data/t1422/out/srv/<clip>.yuv: match-1pass4 (srv-ex4fl-10-f4-eu-s44) 01dc79d6...4fa988,
  match-fast (srv-ex4fl-10-f3r1-2e-s44) 6dc2bc1f...cd788c, equal on both boxes.
- Slurm jobs (cluster exabox, node bh-glx-120-b03u08, partition bh_wan_machines; rows in tt-project/exabox/JOBS.md):
  269549 pre-check 03:54:51-03:55:06 EST 12-10 COMPLETED; 269553 staging batch with both clips 03:56:19-04:12:47 EST
  COMPLETED (limit 30 min; the run stopped after job 1 of at most 4).
- Nothing of ours left on the cluster: one read at 04:22 EST under `ttp lock exabox` (squeue of the shared account:
  only ttproject's held jobs 267330 and 266813; our run's driver pid 1198150 gone; b03u08 now allocated to another
  user's job 269556).
- AUTOMOVE-FIRST: clean. tmp/t1516/submit-sacct.txt (read 04:14:29 EST, jobs of the last 21 min on b03u08): ours
  269549 and 269553 COMPLETED, nwoodall's 269556 RUNNING from 04:13:10 EST (after ours ended at 04:12:47 EST); no job
  of another user ended PREEMPTED or CANCELLED there.
- Notes posted: ROWS, one per Slurm job, AUTOMOVE-FIRST. No ttp notify, no note to Quad (nothing failed).
- Ledger (exabox): the coordinator has not said whether the lane keeps or drops its tree, so nothing was undone;
  entries 7943, 8078, 8180, 8226, 8228-8231, 8410, 8440, 8442, 8866, 8867, 8868 and 8875 now end together at
  2026-12-17 10:00 EST. Keep: 7943 + 8180 (tree, weights, caches, 119 G), 8867 + 8875 (b03u08's .fit and .ok marks:
  with them the toolkit takes the node without a new staging batch). Drop: the run folders (all fetched under
  /home/smarton/fasth3/data/exabox/) with each entry's own undo, then `ttp machines change close <id>`.
- Local marks left as they are: tt-project/t1516/state/bad.bh-glx-120-b04u08 and bad.bh-glx-120-b05u08 (b05u08 is
  Quad's to repair; a passing pre-check of ours clears its mark).

## Run 7972 (task 1697, 12-16 09:07-09:20 PST): ledger settled after the coordinator's keep decision

- Decision (04:35 EST 12-10): the exabox lane keeps its tree. Renewed with `ttp machines change edit <id> --expires 7d`:
  7943, 8180 (tree, t1451 folder, 119 G) and 8867 (b03u08's .fit); each now ends 2026-12-23 09:13 PST.
- Run folders: six had no fetched copy, against the line above ("all fetched"): the five b05u08 pre-check runs of 12-08
  (8226, 8228-8231) and stage-check-b04u08-1209T020909 (8410). Fetched first with `submit.sh fetch` (9-12 files each).
  Then every file of the 12 run folders on exabox was set beside its local copy (name and size): equal, except per
  stage run a build cache under home/ (54 KB, left out by fetch) and, in stage-a09u20-1208T015537 and
  stage-b03u08-1210T085607, the two raw clips srv/*.yuv (376,233,984 B each, over fetch's 300 MB limit). Their sha256
  (parts/clips.sha256, fetched) equals blx04's twins /home/smarton/fasth3/data/t1422/out/srv/<clip>.yuv (match.md).
- Undo: 8078's own undo (two `submit.sh cancel`: nothing to stop, both runs RUN_RC=0, jobs ended), then one call under
  `ttp lock exabox` removed the 12 run folders (each checked: plain folder, owner smarton, driver dead, run.rc there),
  3.0 G in all. 8078's undo does not remove its two a09u20 folders; removed with the rest, as the decision drops the
  run folders. After it: t1451, trees/t1451, jit/t1451 and nodes/bh-glx-120-b03u08.fit exist. Closed: 8078, 8226,
  8228, 8229, 8230, 8231, 8410, 8440, 8442, 8866, 8868.
- 8875 (b03u08's .ok): the file is not on exabox (nodes/ has only bh-glx-120-b03u08.fit and .txt) and was never
  written: wait1516.sh line 86 adds the ledger entry on RUN_RC=0 but writes no mark, and the lane's stage job does not
  either (only tt-project/t800/stage.sh writes .ok; task 1451 wrote a09u20's by hand). Closed 8875 with that reason
  instead of renewing it; no mark written (not part of this task). So `auto` does not take b03u08 yet: fh-submit.sh
  answers "staged: not cleared yet". To clear it, on the evidence of job 269553 (rc 0) and match.md:
  `echo '<UTC stamp> cleared by t1516 run stage-b03u08-1210T085607 (job 269553): rc 0, both smoke clips byte-equal to blx04' > /data/smarton/fasth3/nodes/bh-glx-120-b03u08.ok`
  plus its line in alloc.log and a ledger entry (undo: rm -f of the mark).
- Seen, not changed: `submit.sh nodes` at 09:14 PST counted 6 pending jobs of the shared account (other projects') as
  "our jobs ... on 6 node(s) (limit 4 nodes)". Nothing of FastH3's is queued or running on exabox.
