# Task 1862 (runs 7267-7345): Flash floor for sheet jobs of 4 forwards

## State at 03:55 PST 12-14 (run 7345: landed, serve line moved, task finished)

- Landed: cfce12888e58c3c4ad3cd104fcbef91d12ac13e3 is the tip of origin/ltx-rt since 03:32 PST 12-14 (this task's own `ttp push` from the land branch, not rebased, parent bd5ff4ccf50e; 62 added lines). Landed note written 03:49 PST.
- Serve line: `/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt` line 1 moved bd5ff4ccf50e -> cfce12888e58 at 03:49 PST (only line 1 changed; backup `LTX-RT-SERVE.txt.bak-1214-t1862`).
- sulphur: told by the coordinator (note 38e69be8050ed552; its answer c9e2e7a1bf99326a: it takes cfce12888e58 with its next tree move). From this task one line that the serve line moved: note 705e67fc45b8d049.
- ltx-rt-mac (order 5689): the landed sha went as note 0eb0373f4c8bacff on thread a63c65cbf6b9ebc4.
- `tt-project/t1862/after1862.sh` was NOT run: its sulphur step sends a full warm-up note, which the spec's last update rules out. Its steps were done by hand and its state file `/home/smarton/fasth3/data/flash-ref-overhead/jobs/t1862-after.state` holds `landed`, `serve` and `sulphur`, so a run of it now does nothing.
- Rows: `/home/smarton/fasth3/data/flash-ref-overhead/ROWS-floor.md`, section "Task 1862", has the landed line. No seconds row is posted as clean (message id 5737).
- Change ledger of yyz2-d30u08: #10275 (staged tree of the superseded head 6e3fe3d26dc7) undone and closed at 03:53 PST (no process used it, broker empty). Left open to their recorded expiries (2026-12-16): #10283 (staged tree tree-cfce12888e58, now the ltx-rt tip) and #10313 (job files and clips in the lane folder t1842). #10288 closes itself.
- Nothing is left for this task.


## State at 03:28 PST 12-14 (run 7329: the spec has its landing line; `ttp push --detach` is running)

- The spec's latest update ("Land on ltx-rt with `ttp push`.") is read by the push tool: `tt-project/t1862/landline1862.py` exits 0.
- `bash tt-project/t1862/land1862.sh` ran at 03:24 PST, rc 0. Land head cfce12888e58c3c4ad3cd104fcbef91d12ac13e3, origin/ltx-rt at bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae (unchanged, no rebase).
- Push: started 03:24:00 PST (pid 2321288), marker `/home/smarton/fasth3/tt-metal/tt-project/state/pushes/t1862-20261214-112358-2305193.json`, log beside it (`.log`). At 03:26 PST it was running its checks (unit suite: 213 passed, 2 skipped).
- ltx-rt-mac: the script's own line was NOT sent (ttp note's repeat guard: same notes named as 848d1eaf201caa6a within 24 h; it exits 0, so the script went on). The real line with the push time went about a minute after the push start: note 44b5a072be85b28d ("I will tell you the landed sha, or that it did not land").
- Nothing has landed yet. Serve line not moved (still bd5ff4ccf50e). sulphur not told.

Exact next step:
1. `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp push --result /home/smarton/fasth3/tt-metal/tt-project/state/pushes/t1862-20261214-112358-2305193.json`
2. `pushed <sha>`: `bash tt-project/t1862/after1862.sh` from this worktree (landed note with the 40-character sha, serve line, sulphur note). Read its RESULT line and the text `ttp note` printed (a "not sent" text also exits 0). Then one line to ltx-rt-mac with the landed sha: `ttp note --reply a63c65cbf6b9ebc4 "..."`, naming 44b5a072be85b28d. Hand off `done`, outcome landed, no_push naming the landed commit.
3. The script exits 3 (landed as another sha after a rebase): serve line held; judge that head first (CPU test, review lane, device check through a broker).
4. `not pushed`: by exit code (4: `failed` with the output; 2 or 6: `blocked` with its message; 5 or 75: `waiting`; "ended without writing an outcome": rerun `ttp push --detach` once). Tell ltx-rt-mac it did not land.

## State at 03:15 PST 12-14 (run 7324: check job passed; `ttp push` refused; waiting on a landing line it reads)

- Check job before the landing: PASS. Job t1862-jf, broker job 136 on yyz2-d30u08, 02:44-02:50 PST, exact head
  cfce12888e58. One job, two processes (Flash holds one task a process): ref2va (sheet 4, sheet 6, voice 4, three
  rounds each) then t2va (plain 4, three rounds). 12 of 12 clips byte-equal with the earlier clip of the same request
  (sheet 4 fd9e9fa5782f, sheet 6 81bd86a32796, voice 4 709c9583bf87, plain 4 a81072738dfc); both processes ended 0
  with no error line. Read by `tt-project/t1862/judge1862.py`. Rows in ROWS-floor.md (Task 1862 section).
- CORRECTION of these notes: on a 4x8 mesh the denoise runs untraced (`pipeline_minimax_h3.py` 635-646:
  `trace_denoise` is quad only). So the change adds no trace there: the first sheet job of 4 forwards in a process
  only compiles one more set of programs (first sheet-4 denoise 13.6 s, 10.5 s after). "Decision 2" below and every
  line marked [WRONG on 4x8] are wrong on that point; the "trace region's room" question does not arise on 4x8.
  The quad mesh has no Flash floor table and was not run. ROWS-floor.md is corrected.
- Push: NOT started. 03:05 PST I told ltx-rt-mac the push time (note 848d1eaf201caa6a), then `ttp push --detach`
  refused ("task #1862's spec does not ask it to land on origin/ltx-rt") and `ttp push --land --detach` refused
  ("`--land` needs a passed review of this exact commit"). Cause, read in the harness: `settinghold.lands` reads the
  coordinator's 02:15 landing line as negated (its sentence says "no landing line" before "land on ltx-rt with
  `ttp push`"), and "on origin/ltx-rt" in the next sentence does not count because `delivery.push_branch` is
  "ltx-rt". 03:09 PST: `ttp note "missing-entry: task #1862 spec (landing line that ttp push reads) | ... | order #5689"`.
  03:10 PST: correction to ltx-rt-mac, note ee0792d5f061b3cb (the push did not start; one line again before the real one).
- origin/ltx-rt is still bd5ff4ccf50e. Serve line not moved, sulphur not told.
- EXACT NEXT STEP: `python3 tt-project/t1862/landline1862.py` (exit 0 once the spec has a landing line `ttp push`
  reads). Then `bash tt-project/t1862/land1862.sh` from a worker run (checks head and tip, one line to ltx-rt-mac,
  `ttp push --detach` in the land worktree; exit 3 = the tip moved: rebase, CPU test, review lane, device check first).
  Hand off waiting on the push's `retry_when`. After the landing: `bash tt-project/t1862/after1862.sh` (landed note,
  serve line forward with a backup, sulphur note, line in ROWS-floor.md; it holds if the landed sha is not cfce12888e58).
  Do NOT run `tt-project/t1862/push1862.sh` (older: it sends the long note again).

## State at 02:36 PST 12-14 (run 7307: the coordinator's landing step; one more broker job before the push)

02:47 PST: the job is sent: detached sender `t1862-jf` (log and rc in run 7307's folder), broker job 136 on yyz2-d30u08,
queued behind jobs 132 (task 1868) and 133 (another project's); change ledger #10313 covers its files on the box.
`ttp note` with the plan sent. The picker named yyz2-d35u02; the job goes to yyz2-d30u08 by the coordinator's order
(the clips to compare, the tree, build, weights and kit sit only there). origin/ltx-rt is still bd5ff4ccf50e (02:42 PST).
EXACT NEXT STEP at the wake: `python3 tt-project/t1862/judge1862.py` (one line a clip, verdict PASS / NO PASS; exit 0 on pass).
PASS: add the rows to ROWS-floor.md (Task 1862 section), `git fetch origin ltx-rt` (tip moved: rebase the land branch,
CPU test, review lane and device check again), `ttp note --reply a63c65cbf6b9ebc4 "<one line with the real push time> [Authored by AI]"`,
then in the land worktree `ttp push --detach` and hand off waiting with its retry_when. NO PASS: no push; hand off with
the first error line, the last 20 log lines and the sizes. Only the plain clip differs: send
`sendmx1862.sh send t1862-jg tree-bd5ff4ccf50e plain` as the control on the base.

02:41 PST: the kit is written and committed: `tt-project/t1862/job1862.sh` (box side, parts `ref` and `plain`,
outputs under `out/<tree>/mx-ref` and `mx-plain`), `brk1862.sh` (the broker's command), `sendmx1862.sh` (sender).
Next: `ttp detach t1862-jf --idle-ok "waits on the yyz2-d30u08 broker" -- bash tt-project/t1862/sendmx1862.sh send t1862-jf tree-cfce12888e58`,
then read `/home/smarton/fasth3/data/flash-ref-overhead/out/tree-cfce12888e58/mx-{ref,plain}/results.jsonl` (every row `same: true`,
files `done`, no `failed`) and `jobs/t1862-jf.log`; pass: the landing steps below; no pass: no push, hand off with the error text.

- Coordinator's update of 02:15 PST: this task lands cfce12888e58c3c4ad3cd104fcbef91d12ac13e3 itself with `ttp push`.
  Before the push one more broker job on the exact head on yyz2-d30u08: a 4-forward sheet job, a 6-forward sheet
  job, a 4-forward voice job, a plain 4-forward job (10 s 1344x768, start + last, seed 42). Pass = no trace-region
  or allocation error and each clip byte-equal with the earlier clip of the same request. No pass: no push.
- Decision 1 (mine): ONE broker job, TWO processes. A Flash pipeline holds one task (ref2va or t2va) and nothing
  switches it in a process: serving respawns its worker for it (`/home/smarton/chat-run/t9579/ltx_server/hotswap.py`
  431-438 `_h3_swappable`; `worker.py` 1015-1017 "one task per worker"). Process 1 (ref2va): the reference requests.
  Process 2 (t2va): the plain request. Say so in rows, hand-off and `context_gaps`.
- Decision 2 (mine): three rounds. A kind's first request runs untraced and releases the denoise traces, its
  second captures its trace, its third runs from it (`pipeline_minimax_h3.py` 5178-5181, 5535-5538; trace key in
  `transformer_minimax_h3.py` 716-723 includes `_balanced_rows_pins`, so a sheet-4 job has its own trace at rung
  79872 beside voice-4 and the 6-forward one). Process 1: `s4 s6 v4` three times; process 2: `p4 p4 p4`. The
  third round has every trace alive: that is the trace-region point. [WRONG on 4x8: the denoise is untraced there, see the 03:15 PST section]
- Earlier clips to compare (on the box, `/mnt/raid/smarton/fasth3-d30u08/t1842/out/`): s4 `tree-cfce12888e58/cs4`,
  s6 `tree-cfce12888e58/cs`, v4 `tree-cfce12888e58/c4`, p4 `tree-721c4cfd08d2/as4`. Env as those arms: reference
  process with `MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0`, plain process without.
- Kit (task branch, `tt-project/t1862/`): `drive1862.py` (written), `job1862.sh`, `brk1862.sh`, `sendmx1862.sh`
  (to write). Outputs on the box: `t1842/out/tree-cfce12888e58/mx-ref` and `mx-plain`. Job name `t1862-jf`.
- Next: write the three scripts, `ttp killscan`, commit, `ttp note` the plan, picker + change list + occupancy,
  send under `ttp detach t1862-jf`. Then judge: pass -> fetch, one line to ltx-rt-mac
  (`ttp note --reply a63c65cbf6b9ebc4`), `ttp push --detach` from the land worktree, `landed:` note, serve line
  (`/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt`), note to sulphur. Do NOT run `push1862.sh` (it would
  send the long ltx-rt-mac note again).

## State at 01:57 PST 12-14 (hand-off of run 7298: blocked, the push tool refuses the landing)

- Land head: cfce12888e58c3c4ad3cd104fcbef91d12ac13e3, branch `ttp/t1862-continue-flash-floor-for-sheet-jobs-of-4-land`,
  worktree `tt-project/worktrees/t1862-land`, one code commit on origin/ltx-rt bd5ff4ccf50e (unchanged at 01:55 PST).
  Nothing is pushed.
- Done on that exact head: ponytail lane pass (run 7298's `ponytail.json`), device check (jobs 075 and 081 on
  yyz2-d30u08, all four arms byte-equal, rows in ROWS-floor.md "Task 1862"), `ttp checks --target origin/ltx-rt`
  at 01:51 PST: "4 check(s) passed on cfce12888e58" (ran on yyz2-c21u08).
- Note to ltx-rt-mac (order 5689): 5d94a17c313b7657 at about 01:44 PST. It named a push at about 01:46 PST that
  did not happen. Correction sent at 01:53 PST: 61461fc64fcbcd5b (push time withdrawn, the real time follows before
  the push).
- Refusal 1, `ttp push --detach` (rc 2): "task #1862's spec does not ask it to land on origin/ltx-rt, and a plain
  `ttp push` from its own branch ... would. ... only if the spec does ask to land on the push branch, say so with
  `ttp push --land --detach`". Cause: the spec's "Before the ttp push:" matches neither landing-step pattern of
  `settinghold.py` (a line that orders `ttp push`, or "land ... on ltx-rt").
- Refusal 2, `ttp push --land --detach` (rc 2): "`--land` needs a passed review of this exact commit (cfce12888e)
  ... and no passed review covers it. Commit, run `ttp checks` and hand off; the review lands the change". Review
  markers come only from the daemon's review flow; `ponytail.json` is a separate gate.
- What unblocks the landing (either one, neither is a worker's to do):
  1. a line in the spec of task 1862 that the tool reads, e.g. "Land it on origin/ltx-rt with `ttp push`"; then a
     plain `ttp push --detach` from the land worktree goes (checks and ponytail are recorded for this head);
  2. a passed independent review whose marker names exactly cfce12888e58; then `ttp push --land --detach` goes.
     A daemon review of task 1862 as recorded covers this notes branch, not the land head.
- Steps after the go-ahead, in order:
  1. `git -C <root> fetch origin ltx-rt`; if the tip moved, rebase the land branch, run the CPU tests
     (`/tmp/t1862-pt.sh` or the same command by hand), and the device check again on the new head.
  2. Short note to ltx-rt-mac with the real push time: `ttp note --reply a63c65cbf6b9ebc4 "..."` (do NOT run
     `tt-project/t1862/push1862.sh`: it sends the long note a second time).
  3. From the land worktree: `ttp push --detach`; hand off `waiting` with its `retry_when`.
  4. After the push: `ttp note "landed: <sha> ..."`; device check of the landed head only if its sha differs from
     cfce12888e58 (`tt-project/t1862/send1862.sh`, picker and reason line first); move the serve line with a backup
     (pattern: t1842 worktree `scratch/after-je.sh`); one note to sulphur (sheet jobs of 4 forwards read the table
     without the floor, about 0.7 s a clip slower, sound at the floor-off level, the first such job captures one
     more trace at rung 79872). [WRONG on 4x8: the denoise is untraced there, see the 03:15 PST section]
- `tt-project/t1862/probe1862.sh` is retired (its wait is over).
- Not checked: the trace region's room for the second trace at 79872; a sheet job of 4 forwards followed by one [WRONG on 4x8: the denoise is untraced there, see the 03:15 PST section]
  of 6 forwards in one process.

## State at 01:15 PST 12-14 (hand-off of run 7267: waiting for a host for the push's checks)

Done: code head cfce12888e58 on the land branch (on origin/ltx-rt bd5ff4ccf50e), review passed on it
(`ponytail.json` of run 7267), device check on that exact head complete (four arms byte-equal, jobs j2 and j3),
rows in ROWS-floor.md. Not done: checks on cfce12888e58, the note to ltx-rt-mac, the push, the serve line, the
note to sulphur.

- No host takes checks now: blx04 has a live realtime stream and a load of 84-123; yyz2-c31u02 is paused for Quad;
  the stages on yyz2-d30u08 and yyz2-c21u08 are older than `harness/checks`.
- My separate checks run (pid 1604499) waited 27 min at blx04's gate; stopped at 01:12 PST (rule #1476). The push
  runs the same checks.
- Stage refreshes, detached from run 7267 (`ttp detach`, they outlive the run), both waiting at ttp detach's
  occupancy gate for blx04 at 01:14 PST:
  - `t1862-stage-d30` (20 retries on rc 75, 60 s apart): the box guard refused at a load of 49.2 against 48.
  - `t1862-stage-c21b` (15 retries on rc 1 or 75, 180 s apart): Quad task 15894 held the box's lock at 01:07 PST
    (`t1862-stage-c21` ended rc 1 after 120 s on it, nothing copied).
  - rc files and logs: /home/smarton/fasth3/tt-metal/tt-project/state/runs/7267/t1862-stage-{d30,c21b}.{rc,log}.
  - Ledger: #10288 (yyz2-d30u08) and #10289 (yyz2-c21u08), self-closing.
- The wait: `bash tt-project/worktrees/t1862/tt-project/t1862/probe1862.sh` (from the project root; exit 0 once a
  spill host takes checks, once both refreshes ended without a fresh stage, or after 03:45 PST).
- Next step when it passes:
  1. `bash /home/smarton/fasth3/tt-metal/tt-project/worktrees/t1862/tt-project/t1862/push1862.sh`.
     It sends the note to ltx-rt-mac (keep its id from
     /home/smarton/fasth3/data/flash-ref-overhead/jobs/t1862-note-mac.out), then `ttp push --detach` from the land
     worktree (output in t1862-push.out beside it; `--land` if it is refused for no landing step).
     Exit 75: no spill host yet, nothing sent: start the refreshes again (commands above, from the project root,
     new names) and hand off `waiting` on the probe again.
  2. Hand off `waiting` with the push's printed `retry_when`, `wake_tier` standard, `next_step` "report the push".
     Every hand-off of this task sets `no_push`: the task branch holds notes, drivers and task 1842's inherited
     commits (on ltx-rt already); the code lands only from the land branch through `ttp push`.
  3. After the landing: `ttp note "landed: <sha> ..."`; if the landed sha is not cfce12888e58 (ltx-rt moved), a
     device check of the landed head through the yyz2-d30u08 broker (`tt-project/t1862/send1862.sh`, picker read
     and reason line first); then the serve line (`/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt`, backup
     beside it; pattern in the t1842 worktree's `scratch/after-je.sh`) and one note to sulphur: sheet jobs of 4
     forwards read the table without the floor (about 0.7 s a clip slower, sound back at the floor-off level), and
     the first such job captures one more trace at rung 79872. [WRONG on 4x8: the denoise is untraced there, see the 03:15 PST section]
- Not checked: the trace region's room for that second trace at 79872; a 4-forward sheet job followed by a [WRONG on 4x8: the denoise is untraced there, see the 03:15 PST section]
  6-forward sheet job in one process.

## State at 01:08 PST 12-14

- Job t1862-j3 (broker job 081): rc 0 after 184 s, load 55.03. Arm c byte-equal with c of tree-dc803793a692
  (16.08 / 16.07 / 16.14 s). The device check on the exact head is complete: all four arms byte-equal.
  Rows are in /home/smarton/fasth3/data/flash-ref-overhead/ROWS-floor.md ("Task 1862" section).
- Checks route: `fasth3-checks-stage yyz2-d30u08 --checks` sent nothing (rc 75): the box guard refuses while the
  1-minute load of yyz2-d30u08 is at or over 48 (it was 49.2; other owners' device jobs). yyz2-c21u08's box guard
  passes; its stage refresh runs detached as t1862-stage-c21 ($TTP_RUN_DIR/t1862-stage-c21.rc, log beside it).
- Landing step, once `fasth3-checks-spill-pre <host>` passes for yyz2-d30u08 or yyz2-c21u08:
  `bash tt-project/t1862/push1862.sh` (note to ltx-rt-mac with the push time, then `ttp push --detach` from the
  land worktree; outputs in /home/smarton/fasth3/data/flash-ref-overhead/jobs/t1862-{note-mac,push}.out).
  Before it: stop my separate checks run by its pid ($TTP_RUN_DIR/checks.pid, json field pid) if it still waits.
- A preliminary result.json (status waiting) is in the run folder since 01:07 PST.

## State at 01:03 PST 12-14 (after the 6th compaction)

- Job t1862-j2 (broker job 075, tree-cfce12888e58): rc 7 after 478 s, load 51.31. Arms cs4, c4, cs done:
  cs4 byte-equal with cs4o of tree-721c4cfd08d2 (12.22 / 12.07 / 12.32 s a clip; sound -25.69 / -20.18 / -17.52 dB,
  the floor-off level), c4 byte-equal with c4 of 721c (11.30 / 11.34 / 11.35 s), cs byte-equal with cs of
  tree-dc803793a692 (16.34 / 16.35 / 16.33 s). Table: `python3 scratch/cmp1862.py tree-cfce12888e58`.
- Job t1862-j3 (broker job 081, same tree, arm c left) sent 00:57:21 PST; result in $TTP_RUN_DIR/t1862-j3.rc.
  If rc 7 with arm c not done: read the picker, send t1862-j4 with the same arms.
- Checks: the detached `ttp checks` (pid in $TTP_RUN_DIR/checks.pid) waits at blx04's load gate since 00:42 PST.
  No spill host took it: yyz2-c31u02 paused for Quad, yyz2-c21u08 has a device job, yyz2-d30u08's stage is older
  than harness/checks. Plan: once job j3 is off the box, `ttp detach t1862-stage --idle-ok "copies to the spill
  host" -- tt-project/harness/bin/fasth3-checks-stage yyz2-d30u08 --checks` (ledger entry, self-closing), then the
  push's own checks spill there; stop my separate checks run by its pid at push time (rule #1476).
- The ltx-rt-mac note is drafted in scratch/note-mac.txt (PUSHTIME placeholder); send with
  `ttp note --reply a63c65cbf6b9ebc4` right before `ttp push --detach` from the land worktree.
- Still left after that: rows into ROWS-floor.md ("Task 1862" section), hand-off `waiting` on the push; after
  the landing: `ttp note "landed: ..."`, serve line (backup) + sulphur note, result.json.

State at 00:56 PST 12-14 (after the 5th compaction).

- Land worktree: tt-project/worktrees/t1862-land, branch ttp/t1862-continue-flash-floor-for-sheet-jobs-of-4-land,
  rebased onto origin/ltx-rt bd5ff4ccf50e. Head cfce12888e58c3c4ad3cd104fcbef91d12ac13e3 (one code commit: fix +
  test + tidy 20784; 62 added lines). Message kept in /tmp/t1862-msg.txt.
- Change: `_sheet_job` set in Flash `__call__` (`reference.kind == "image" and not reference.anchor`);
  `_balanced_pins_at` returns False at a one-canvas rung for a sheet job of FLASH_DENSE_FORWARDS forwards, so the
  request keeps rung 79872 and the base sets `set_balanced_rows_pins(False)`: table read without the floor.
- CPU: /tmp/t1862-pt.sh <Flash test file> <prompt-reuse test file> -> 115 passed (build
  /home/smarton/fasth3/data/builds/7521c0d87053). On the base (tidy + test, no fix): 1 failed, 4 passed
  (`-k "sheet_job_of_4_forwards or reference_job_reads_the_floor"`; the case [4-references0-79700-False]).
- ttp slop --diff origin/ltx-rt..HEAD: clean.
- Review lane (opus): round 1 on 6e3fe3d26dc7 failed with one block (a video reference also counted as a sheet)
  and one note (commit message); both fixed. Round 2 on cfce12888e58: pass, one note (the rule is said in three
  comments; left as is). $TTP_RUN_DIR/ponytail.json names cfce12888e58 with verdict pass.
- Checks: `ttp checks --target origin/ltx-rt --detach` running on cfce12888e58 since about 00:42 PST; read with
  `ttp checks --result /home/smarton/fasth3/tt-metal/tt-project/state/runs/7267`.
- Device (yyz2-d30u08, through its broker; kit tt-project/t1862/send1862.sh):
  - job t1862-j1 (broker job 072) on the superseded tree-6e3fe3d26dc7: arms cs4 c4 cs done, rc 7 at the budget.
  - job t1862-j2 (broker job 075) on tree-cfce12888e58, arms cs4 c4 cs c, sent 00:44 PST. If rc 7: send t1862-j3
    with the same arms (done arms are skipped).
  - Ledger on yyz2-d30u08: 10275 (tree-6e3fe3d26dc7) and 10283 (tree-cfce12888e58) open, 10281 closed.
- Left, in order: read j2 (and j3); compare clip hashes: cs4 == cs4o of tree-721c4cfd08d2, c4 == c4 of 721c,
  cs/c == tree-dc803793a692 (bd5ff4ccf50e is under the head: if cs/c differ, compare with j1's tree-6e3fe3d26dc7);
  rows into /home/smarton/fasth3/data/flash-ref-overhead/ROWS-floor.md; fasth3-box-hours rows; note to ltx-rt-mac
  (`ttp note --reply a63c65cbf6b9ebc4`) before `ttp push --detach` from the land worktree; after the landing:
  `ttp note "landed: ..."`, serve line (backup) + sulphur note (pattern: scratch/after-je.sh); result.json.

# Task 1842 notes (Flash reference overhead, next exact pieces)

## State at 21:22 PST 12-13 (run 7193)
- Step 0 done: sulphur note 1d3e5b4cb75abce1 (tip 721c4cfd08d2 = fd342a5f7f68 + a3d221d5324c + a tidy; serve line stays).
- Box: yyz2-d30u08 first (coordinator 21:10 PST). tt-buddy installs its broker there (about 30 min from 21:20 PST):
  NO direct job, nothing queued on the lock; once `ssh yyz2-d30u08 command -v tt-device-mcp` answers, submit through it
  (`tt-device-mcp run-bg ... -t 600 --preemptable`, form: tt-project/t1831/send1831.sh). send1842.sh exits 9 when a broker
  answers: its broker path is still to write.
- Staged on the box: /mnt/raid/smarton/fasth3-d30u08/tree-721c4cfd08d2 (sha256 checked; ledger entry 10200, undo removes
  the tree and /mnt/raid/smarton/fasth3-d30u08/t1842). Local copy: /home/smarton/fasth3/data/flash-ref-overhead/stage.
- Kit: tt-project/t1842/{drive1842.py,job1842.sh,send1842.sh} (tp-commit 5c0831aebeca). Build on the box:
  build-a29b7b89691c (same build 1809's check used; the tip's key 7521c0d87053 differs by a profiler-only kernel line).
- No device job has run yet. Job t1842-j1 (arms c cs a on tree-721c4cfd08d2 = the tip check) was withdrawn from the lock queue.

## Next steps
1. Tip check: `send1842.sh send t1842-j1 tree-721c4cfd08d2 c cs a` (through the broker when it answers); the 9 clip hashes
   must equal /home/smarton/fasth3/data/flash-ref-overhead/out/tree-4065f4f71152/{c,cs,a}/results.jsonl (rows "sha");
   seconds beside 16.01 / 16.28 / 14.64 s. Then the serve line (backup, ancestor check), notes.
2. Piece (a) rows: jobs `c4 c4o a4`, `cs4 cs4o as4`, `cp cpf ap` (short prompt, voice pads to 77824; cpf = floor line at 77824).
3. Piece (b): set-up rows (pipeline_minimax_h3.py:527, 5090-5118; transformer_minimax_h3.py:53, 512, 528-537).
4. Piece (c): code read of a sheet forward against a voice forward.
5. Fold follow-up 20784 into the next commit on the Flash file pair (test tidy + one comment line or a narrowing of reads_floor).

## State at 21:35 PST 12-13 (run 7193, after the 4th compaction)

- Broker: tt-buddy's device broker takes jobs on yyz2-d30u08 since 21:22 PST (coordinator update 21:27 PST): every
  device job goes through it, never a direct run. Kit (tp-commit 88f0860eb6bc on fasth3-opt): `send1842.sh send
  <job name> <tree folder> <arm>...` submits `brk1842.sh` with `tt-device-mcp run-bg -t 600 --preemptable`, polls the
  rc file, copies log and out/ back, writes `jobs/<job name>.res` (`rc secs load brokerjob`).
- Tip check sent 21:34 PST: `ttp detach t1842-tip` -> job t1842-j1 = arms c cs a on tree-721c4cfd08d2. Its rows:
  /home/smarton/fasth3/data/flash-ref-overhead/out/tree-721c4cfd08d2/{c,cs,a}/results.jsonl; the 9 timed `sha`
  values must equal out/tree-4065f4f71152/{c,cs,a}. Then: serve line (backup, ancestor check), `SERVE line:` note,
  sulphur note.
- Next jobs (pair arm first in each): `c4 c4o a4`, `cs4 cs4o as4`, `cp cpf ap`, then `co cso` if 6-forward off rows
  are wanted from the tip (1809 has them from tree 13e7d49f9579).

## Piece (b), set-up rows: what was read (no code yet)

- Source table: `[prompt (cap) | condition video (cap) | condition audio (cap) | audio | video]`. ref2va caps:
  prompt 61440, condition video 149632, condition audio 2432. Real rows: twin 2016 keyframe rows (cap 2112), voice
  2016 video + 515 audio, sheet about 4040 video. So a ref2va job uploads and projects 149632 rows of which
  2016-4040 are real (pipeline_minimax_h3.py:5163-5198; transformer `prepare_static_sources` 485-545).
- The padded condition rows are never read: `_assembly_indices` (pipeline 2362-2393) points pad rows at source row
  0 and indexes only the real condition rows. So projecting only real rows changes no read row, if proj_in gives the
  same per-row values at a smaller row count (the device sha256 check decides).
- What a smaller shape must respect: (1) `_tt_cond_video` is one StateTensor bound at cap size before traces;
  under traced serving `update` copies into that buffer (utils/tracing.py:56-81), so a smaller tensor needs a second
  StateTensor bound before capture; (2) `prepare_static_sources` advances `row` by the tensor's own row count, so the
  offsets need the caps passed in; (3) proj_in / to_layout / slice_write at the small shape must be compiled before
  trace capture (precedent `_warm_prompt_pad`, pipeline 4175-4197; `_capture_traces` 3846); (4) a CPU test that
  fails without the change.
- Design if built: two shapes only for ref2va's condition video: a small rung (8192 rows: keyframes + a sheet)
  when the real rows fit, else the cap. It touches the core H3 pipeline shared by every ref2va model, for 0.10 s.

## State at 21:42 PST 12-13 (run 7193, after the 5th compaction)

- Coordinator updates 21:33 and 21:38 PST: broker jobs on yyz2-d30u08 go without the box lock; Quad's reliability
  run can cap the chip clock at 1200 MHz: read `/sys/class/tenstorrent/*/tt_aiclk` inside each job, write it beside
  the seconds rows (`aiclk` = [lowest, highest, chips] in results.jsonl; `clock <min> <max>` in the job log, kit
  commit 6c554df2fa2f on fasth3-opt), leave out any seconds row taken capped. Hashes and picture rows are not
  touched by the clock. Nothing on yyz2-c21u08 (chip fault 21:33 PST).
- Job t1842-j1 (tip check, broker job 005, arms c cs a) was sent before the clock rule: its rows have no `aiclk`.
  A sample from outside at 21:37 PST read 1075-1200 MHz on 32 chips (cap on): its seconds are left out, its hashes
  stand. A row counts as uncapped only when its `aiclk` highest value is clearly above 1200.
- Piece (c), code read (Explore subagent; a read, not a measurement): nothing exact is removable on the device for
  sheet over voice. The ring SDPA already skips key chunks past the real length and trims padded tiles
  (attention_minimax_h3.py:905-932; ring_joint_kv_pad_derivation.hpp:129-143); the sheet has ceil(79700/32)=2491
  real key tiles against the voice's 2439 = +52 key tiles (+2.1 %) for all 312 query tiles on every device: real
  work. Pad query rows are computed, but the sheet has only 172 of them (under one 256-row Q chunk). Host gap
  0.05-0.07 s (pipeline 3162-3213, once a request): most likely the prompt encode at 3134 (the sheet picture adds
  vision tokens; reading back costs about 0.05 s, comment at 2029-2031), not proven; the `reference encode` log
  line at 3185 would confirm or rule out the VAE path. Exact host candidates: piece (b) itself; caching the picture
  key (references.py:231) and the prompt-reuse key (pipeline:287) by object, 2-10 ms. Not built.
- Piece (b) decision: see below once taken. Option A (a small condition-video rung beside the cap) changes the core
  H3 pipeline and transformer shared by every ref2va model for about 0.10 s a clip.

Next: read t1842-j1 (`jobs/t1842-j1.res`, `out/tree-721c4cfd08d2/{c,cs,a}/results.jsonl` against
`out/tree-4065f4f71152`), move the serve line on equality, then send `c4 c4o a4`, `cs4 cs4o as4`, `cp cpf ap`.

## State at 21:50 PST 12-13 (run 7193, after the 6th compaction)

Done:
- Tip check PASSED: job t1842-j1 on yyz2-d30u08 (broker job 005, rc 0, 408 s, tree 721c4cfd08d2 over
  build-a29b7b89691c, the build 1809's check ran over): twin, voice, sheet at 6 forwards, seeds 42-44: all 9 clips
  byte-equal to 1809's clips, sound equal (cos 1.0). Its seconds were taken under the 1200 MHz clock cap: not counted
  (twin 14.71 / 14.67 / 14.63, voice 16.06 / 16.03 / 16.00, sheet 16.32 / 16.26 / 16.29; 1809: 14.64 / 16.01 / 16.28).
- Serve line moved 21:41 PST: fd342a5f7f68 -> 721c4cfd08d2 (backup LTX-RT-SERVE.txt.bak-1213-t1842). `SERVE line:`
  note sent; sulphur note b741dc2b190eb259.
- d35u02 disk update (21:46 PST): /mnt/raid/smarton/fasth3-flashref does not exist there; noted.

Running:
- Chain `t1842-a` (runs/7193/chain1842.sh; log runs/7193/t1842-a.log, rc runs/7193/t1842-a.rc): j2 `c4 c4o a4`
  (broker job 007), j3 `cs4 cs4o as4`, j4 `cp cpf ap`. Check: `ttp detach --check
  /home/smarton/fasth3/tt-metal/tt-project/state/runs/7193/t1842-a.rc`; results in
  /home/smarton/fasth3/data/flash-ref-overhead/jobs/t1842-j{2,3,4}.res (`rc secs load brokerjob`) and
  out/tree-721c4cfd08d2/<arm>/results.jsonl (rows: kind "timed", seed, sha, wall_s, against.pair_<arm>, aiclk).
  rc 7 of a job = stopped at an arm boundary: send the arms left under a new job name.
  Seconds count only from rows whose aiclk highest value is 1350.

Not committed (worktree): test tidy of follow-up 20784 in test_flash_minimax_h3.py (literal `rows` column in the
floor parametrize; `_one_canvas_rows() == {9984}`); 27 floor tests pass. It goes into the piece (a) commit with the
`reads_floor` comment line or narrowing (pipeline_minimax_h3_flash.py:355).

Set-up split from j1 (seed 43; capped clock, for the split only): twin steady 2.160 s a forward, set-up 0.090 s;
voice 2.374 / 0.183; sheet 2.406 / 0.190. Voice over twin 1.36 s = 6 x 0.214 + set-up 0.093 + encoder 0.018 +
vae_encode 0.008. The log's `denoise breakdown: preamble 0.2s` puts the set-up in the preamble (prepare + static
sources), not the first forward. Ceiling of piece (b): 0.09-0.10 s a clip.

Piece (b) more findings: `prompt_refine_rows` keeps a traced request's prompt at its cap on purpose (61440 rows
on ref2va, against t2va's smaller cap), so part of the 0.09 s may be the prompt refiner at the cap, which the
design keeps so captured programs do not depend on prompt length. Condition rows: pipeline 5163-5179 pads the
real rows (voice 2016, sheet about 4040) to the cap 149632 and uploads; transformer prepare_static_sources runs
proj_in over the cap and to_layout + slice_write. Padded rows are never read (_assembly_indices). Option A
(short condition shape, a second StateTensor bound before capture, `row` advancing by the cap, a warm step before
capture) touches the core pipeline and transformer of every ref2va model for at most 0.09 s, with no profiler
allowed to split it. No code yet.

Next steps:
1. Read j2-j4 rows; piece (a) commit (test tidy + reads_floor comment or narrowing; a ref2va 77824 floor line only
   if cpf's rows pass); `ttp checks --target origin/ltx-rt`; land branch; ponytail lane; `ttp push --detach`;
   `landed:` note; serve line; sulphur note.
2. ROWS-floor.md rows + `ROWS flash ref pieces:` note.
3. Piece (b): decide build or hand on (design above).

## State at 21:58 PST (7th compaction): piece (b) design decided, no code yet

Facts since the 21:50 block:
- Only `block_stack` is traced (transformer 805, 731-733); `prologue` and `prepare_static_sources` run eagerly on every
  forward, so the trace never reads `_tt_cond_video`, the segments or the source table.
- Real condition rows: voice 2016 (2 keyframes x 1008), sheet 3024 (start + last + one sheet picture). Today each ref2va
  request pads them on the host to 149632 rows, uploads, copies on the device, then `proj_in` + `to_layout` +
  `slice_write` over 149632 rows. The t2va twin does it at 2112 rows.
- Warm-up compiles both shapes before `_capture_traces` (pipeline 3725): main ref2va warm request = one picture
  (1008 rows, short shape), other rungs = 9 pictures / 10 s video (cap shape).
- Advancing the next segment's table row by the cap keeps `total_rows`, so the source table is not reallocated;
  `_assembly_source_offsets` already uses the caps; rows from the stream's end to the cap are never read.

Design (Option A, Flash only; smallest change):
- core pipeline: class attribute `condition_video_short_rows: int | None = None`; `self._tt_cond_video_short =
  StateTensor()` beside 1107; in `_denoise` (5163) pick `(buffer, rows)`: short when the attribute is set,
  `num_cond <= short < caps.condition_video_rows`, and (not traced or the short buffer is already bound), else the cap;
  pass `condition_video_cap=caps.condition_video_rows` to `prepare_static_sources`.
- transformer `prepare_static_sources`: keyword `condition_video_cap=None`; `row += condition_video_cap or shape[2]`.
- Flash: `condition_video_short_rows = 8192`.
- CPU tests in test_flash_minimax_h3.py: (1) the choice (untraced short; traced + unbound -> cap; traced + bound ->
  short; 8193 rows -> cap; t2va cap 2112 -> cap; core default None -> cap); (2) the transformer row advance on a
  SimpleNamespace fake (segment starts [0, cap, cap + 149632]).
- Device check (a later run): stage a tree on yyz2-d30u08 (`--link-dest` against tree-721c4cfd08d2, own ledger entry),
  one job `send1842.sh send t1842-jb <tree> a c cs`; rows compare by sha256 against 1809's clips (`against.t1809`);
  seconds beside 16.01 / 16.28 s only with `aiclk` highest 1350.
- Option B (smaller ref2va cap in a Flash preset) rejected: Flash would refuse video-clip references.

Order o917 (21:56 PST update; two-thirds first forward for Flash 4-step text jobs): another task's lever, no piece of
mine changes for it.

Next: (1) chain t1842-a (`ttp detach --check .../runs/7193/t1842-a.rc`; j2 = broker job 007 was still queued at
21:56 PST); (2) piece (b) code + tests as its own commit; (3) piece (a) commit once rows are in.

## State at 22:05 PST (8th compaction: hand-off)

- Piece (b) CODE is commit 56e843dbbcb0 (three code files + two CPU tests, both fail without the change); the Flash,
  trace-release, lowres-steps, prompt-reuse and AdaLN CPU suites: 326 passed. NOT device-checked, NOT landed.
- Order o918 (21:57 PST; every device job on c21u08, d30u08, d35u02 through the broker): my jobs go through the broker
  since 21:27 PST (send1842.sh, run-bg -t 600); nothing to move.
- Job t1842-j2 (broker job 007 on yyz2-d30u08, rc 0, 328 s; every row at chip clock 1350 highest; load1 7.5-14.2 in
  rows), voice at 4 forwards, seeds 42-44:
  - a4 twin: 10.27 / 10.38 / 10.41 s (mean 10.35); forward 2.16 s.
  - c4 voice, floor on (as on the tip): 11.14 / 11.22 / 11.26 s (mean 11.21); forward 2.35-2.37 s.
  - c4o voice, floor off: 11.89 / 12.00 / 11.97 s (mean 11.95); forward 2.54 s.
  - pair c4 against c4o: PSNR-Y 26.33 / 27.12 / 27.92 dB (1809's 6-forward pair: 26.07-28.60 dB, rule rows passed).
  - Read: the floor saves 0.74 s a 4-forward voice clip; voice over twin = 0.86 s with the floor (1.60 s without).
  - The spec's "4-forward voice 11.26 s" equals arm c4: `reads_floor` already covered 4-forward ref2va jobs, so
    that number was with the floor. No such number found in 1809's record by grep: do not call it a contradiction.
- Chain t1842-a: j3 (cs4 cs4o as4) = broker job 016, queued 21:57 PST; j4 (cp cpf ap) after it.
- No RULE-1809 judge rows yet for the 4-forward pairs (tt-project/t1809/judge1809.py takes one argument; read its
  head first). VBench only through fasth3-score.

Next run, in order:
1. `ttp detach --check .../runs/7193/t1842-a.rc`; read `jobs/t1842-j{3,4}.res` and `out/tree-721c4cfd08d2/<arm>/results.jsonl`
   (rows with `"sha" in x and x.get("seed") in (42, 43, 44)`; seconds count only with `aiclk` highest 1350; rc 7:
   send the arms left under a new job name).
2. Piece (a) commit on the Flash pair: the uncommitted tidy in test_flash_minimax_h3.py + one comment line at
   `reads_floor` saying what was measured (6 and 4 forwards, voice and sheet, start + last) or the narrowing;
   a ref2va 77824 floor line only if arm cpf passes its rows.
3. Piece (b) device check (see the 21:58 block), then checks, ponytail lane, land branch (code-only commits),
   `ttp push --detach`, `landed:` note, serve line, sulphur note.
4. ROWS-floor.md rows (twin / voice / sheet at 6 and 4 forwards, overhead left against 0.5 s, the luma sentence) and
   the `ROWS flash ref pieces:` note.

## 22:07 PST: piece (b) device check sent

- Tree of 56e843dbbcb0 staged on yyz2-d30u08: /mnt/raid/smarton/fasth3-d30u08/tree-56e843dbbcb0 (hard links against
  tree-721c4cfd08d2; the 5 changed files + COMMIT checked by sha256 there, 14915 files); ledger entry 10228 (48 h).
  Local copy: /home/smarton/fasth3/data/flash-ref-overhead/stage/tree-56e843dbbcb0.
- Chain t1842-b: `send1842.sh send t1842-jb tree-56e843dbbcb0 a c cs` = broker job 024 (queued behind 016 = my j3 and
  021 = task 1833's); rc file .../runs/7193/t1842-b.rc, rows arrive in out/tree-56e843dbbcb0/{a,c,cs}/results.jsonl.
- Read of jb: `against.t1809.same` on all 9 clips and sound equal = the piece is exact; seconds only with `aiclk`
  highest 1350. Before / after seconds come from different jobs (the tip tree's 6-forward job j1 ran under the capped
  clock): read the set-up split (first step end minus one steady forward: 0.183 s voice, 0.190 s sheet, 0.090 s twin
  before) rather than whole-clip seconds, or send one tip-tree job `c cs` for a same-box before row.

## 22:50 PST (run 7235): rows read, all jobs rc 0 on yyz2-d30u08, aiclk highest 1350 unless said

- Piece (b) device check, job t1842-jb (broker job 024, tree 56e843dbbcb0): all 9 clips byte-equal to task 1809's
  (`against.t1809.same: true`). Twin a 14.664 / 14.658 / 14.643 s (forward 2.16, set-up 0.09); voice c 16.043 /
  15.962 / 15.937 (mean 15.98; set-up 0.086 / 0.097 / 0.093); sheet cs 16.251 / 16.184 / 16.143 (mean 16.19; set-up
  0.100 / 0.102 / 0.092). Before (1809's job j7, tree 4065f4f71152): voice 16.089 / 16.006 / 15.936, set-up 0.19;
  sheet 16.327 / 16.275 / 16.236, set-up 0.20; twin set-up 0.08. So set-up 0.19 -> 0.09 s. load1 6.8-16.3.
- 4 forwards, voice (j2, broker job 007, tree 721c4cfd08d2): twin a4 10.266 / 10.378 / 10.409 (10.35); c4 floor on
  11.136 / 11.219 / 11.257 (11.21); c4o floor off 11.891 / 11.996 / 11.975 (11.95); pair PSNR-Y 26.33 / 27.12 /
  27.92 dB. Floor saves 0.74 s; voice over twin 0.86 s.
- 4 forwards, sheet (j3, broker job 016): twin as4 10.308 / 10.349 / 10.354 (10.34); cs4 floor on 11.478 / 11.500 /
  11.530 (seed 42 aiclk highest 1331: left out; load1 55-60); cs4o off 12.129 / 12.179 / 12.178 (seed 42 highest
  1337: left out); pair PSNR-Y 25.77 / 26.11 / 27.92 dB. Floor saves about 0.66 s; sheet over twin about 1.16 s.
- Short prompt, 6 forwards (j4, broker job 025): twin ap 14.681 / 14.716 / 14.631 (77441 -> 77824); voice cp
  16.158 / 16.073 / 15.978 (77956 -> 79872); cpf (floor override at 77824) byte-equal to cp. A short-prompt voice
  job still pads to 79872: no voice job that pads to 77824 exists with first + last, so no floor line at 77824.
- Test tidy of follow-up 20784 saved as scratch/tidy-20784.patch (applies on HEAD); goes in the piece (a) commit.
- Next: land piece (b) (checks --target origin/ltx-rt, ponytail lane, land branch, ttp push --detach); 4-forward
  rule rows (adapted post1809/judge1809 under tt-project/t1842) decide the reads_floor line of piece (a).

## State at 23:10 PST (12-13), run 7235 after its 3rd compaction

- Piece (b) review (ponytail lane, head 883c85eb7128): verdict "fix", one finding, real: the `traced` guard of
  `_condition_video_buffer` did not keep programs from being compiled after a capture (first traced request of the
  short buffer compiles its refresh copy; a later long reference binds the cap buffer and compiles at 149632 rows).
- Fix = task branch commit b4e2a2b5863a (code only): buffer chosen by size before `traced`; `warm` also needs the
  buffer bound, so a buffer's first request runs untraced once (traces released as for a cold rung); a model with
  two buffers compiles the refresh copy there (`ttnn.copy(value, value)`). Non-Flash models unchanged.
  Tests: `test_flash_uploads_a_short_reference_at_its_short_rows` (2-argument pick) and
  `test_the_first_request_of_a_condition_video_buffer_on_a_warm_rung_runs_untraced_once` (fails without the gate:
  traced [True, True, True]). Both files: 114 passed on CPU with build /home/smarton/fasth3/data/builds/f1d42f712847
  (`TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools LD_LIBRARY_PATH=$B/build_Release/lib`).
- Commits here need `SKIP=check-models-do-not-import-tests`: that hook fails on ltx-rt's own
  models/tt_dit/tools/diffvae_bench.py:756, not on my files.
- Land worktree ../t1842-land, branch ttp/t1842-flash-reference-overhead-next-exact-piec-land: ONE piece (b) commit
  14e5f5e16c25 on origin/ltx-rt 721c4cfd08d2 (squash of 883c85eb7128 + the fix; models diff to the task branch: 0).
  Not pushed. Old head 883c85eb7128 had checks rc 0 and the 9 clips byte-equal (job t1842-jb): both must be redone
  on 14e5f5e16c25.
- Export of the 4-forward clips done (t1842-exp rc 0, 12 clips in
  /home/smarton/fasth3/data/flash-ref-overhead/clips/tree-721c4cfd08d2/). Root files exp1842.sh and post1842.sh are
  untracked in tt-project/t1842: tp-commit them. judge1842.py not written yet.
- Next, in this order: (1) stage tree-14e5f5e16c25 on yyz2-d30u08 (`--link-dest` against tree-56e843dbbcb0, ledger
  entry), device-lint, `send1842.sh send t1842-jc tree-14e5f5e16c25 a c cs` detached; clips must be byte-equal to
  1809's again and the warm set-up row near 0.09 s; (2) `ttp checks --target origin/ltx-rt --detach` in the land
  worktree; (3) ponytail lane again on 14e5f5e16c25 until ponytail.json says pass for that head; (4) `ttp push
  --detach` from the land worktree; notes `landed:`, serve line, sulphur note; (5) piece (a) rule rows (post1842.sh
  through fasth3-cpu, fasth3-score list, looks), then its commit (scratch/tidy-20784.patch + the reads_floor line).

## State at 23:17 PST (run 7235, after the 4th compaction)
- Land head is still `14e5f5e16c25` (one piece (b) commit on ltx-rt tip 721c4cfd08d2), not pushed.
- Tree staged on yyz2-d30u08: `/mnt/raid/smarton/fasth3-d30u08/tree-14e5f5e16c25` (sha-ok; ledger entry 10254), with
  `scratch/stage1842.sh tree-14e5f5e16c25 tree-56e843dbbcb0`.
- Device check of that head: job `t1842-jc` = broker job 054 on yyz2-d30u08 (arms a c cs), sent 23:15 PST by detach
  `t1842-c3` (rc file `runs/7235/t1842-c3.rc`). Read with `python3 scratch/rows1842.py tree-14e5f5e16c25 a c cs`:
  9 clips byte-equal to 1809's, set-up near 0.09 s, aiclk highest 1350.
  Two earlier sends sent nothing: `t1842-c` waited on blx04's occupancy (stopped; use `--step none`), `t1842-c2` was
  refused by device-lint (the broker command had no exit mapping; fixed in send1842.sh, tp-commit after fb97afe80818).
- `ttp checks --target origin/ltx-rt --detach` runs in the land worktree on 14e5f5e16c25: result with
  `ttp checks --result /home/smarton/fasth3/tt-metal/tt-project/state/runs/7235`.
- Still owed before the push: ponytail lane on 14e5f5e16c25 (ponytail.json must name it with verdict pass).
- Then: push, `landed:` note, serve line, sulphur note; piece (a) rule rows (judge1842.py, post1842.sh, VBench list);
  piece (c) write-up; ROWS-floor.md and the ROWS / DUE notes.

## State at 23:48 PST 12-13 (run 7235, after the 5th compaction)

- Piece (b) land head is now **dc803793a692** on ltx-rt tip 6c3371f0f70e (the tip moved 721c4cfd08d2 -> 6c3371f0f70e, 5 commits
  of other tasks; rebase had one two-line conflict in pipeline_minimax_h3_flash.py, both lines kept). 319 CPU tests pass
  (4 minimax_h3 test files). Ponytail lane: pass on 14e5f5e16c25 and again on dc803793a692 (`runs/7235/ponytail.json`),
  no block; two notes: pipeline_minimax_h3.py:5148 (a buffer counts as bound once uploaded, also if its first request
  fails) and :5206 (a host warm-up that covers one buffer only gets one trace release on the other's first request).
  `ttp checks --target origin/ltx-rt --detach` passed on 14e5f5e16c25 at 23:33 PST and runs again on dc803793a692
  (`ttp checks --result /home/smarton/fasth3/tt-metal/tt-project/state/runs/7235`). Not pushed yet.
- Device check of 14e5f5e16c25, job jc (broker job 054 on yyz2-d30u08, 23:15-23:31 PST, stopped on time, rc 7): twin a and
  voice c, 6 clips, all byte-equal to 1809's. Seconds taken at load1 62-69 (Quad's 12 h run): not seconds rows.
  Sheet arm cs did not run; resent alone as job t1842-jd (detach t1842-d, rc file `runs/7235/t1842-d.rc`).
  blx04 reason: none (not used). d30u08 reason (order 5677): the tree and the built Flash weights sit only on
  yyz2-d30u08 (a copy of the weights counts as queue time), and yyz2-c21u08's device rows are suspect (order 5668).
  Picker at 23:32 PST: c21u08 438 s, d35u02 660 s (serving worker busy), d30u08 734 s.
- Order 5677 changes: send1842.sh ends 0 at the broker for stop codes 7 and 75 (tp-commit ad73fa0c595a), so the broker
  does not reset the mesh after my stop on time; picker read before each further job; no started job stopped.
- Piece (a), 4 forwards, rule 1809 (`python3 -I tt-project/t1842/judge1842.py` from the root; table
  `/home/smarton/fasth3/data/flash-ref-overhead/4f/ROWS-floor.md`; 'as served' = floor off, 'arm' = floor on):
  - sheet: **miss on line 7**: sound level with the floor -0.51 / -1.06 / -1.20 dB against floor off (seeds 42 / 43 / 44;
    limit 1.0 dB). Other lines read so far hold. So the floor does not pass for a sheet job of 4 forwards: narrow
    `reads_floor` (pipeline_minimax_h3_flash.py:358) so a sheet job of 4 forwards (`self._all_dense`) keeps rung 79872
    without the floor, with a CPU test, and a device check that cs4 is then byte-equal to cs4o of job j3.
  - voice: lines 2-5 and 7-10 hold, line 6 waits on VBench (detach t1842-vb, 12 clips on yyz2-c21u08's CPUs).
  - looks (`4f/looks.json`): voice line 10 pass on 3 seeds; sheet held in both columns, line 10 pass.
- Still to do: push dc803793a692 once checks pass (`ttp push --detach` in the land worktree), `landed:` note, serve line
  (after job jd shows the sheet clips byte-equal), sulphur note, `SENT`/`ROWS`/`DUE` notes, the 1842 section of
  ROWS-floor.md, piece (c) write-up, piece (a) narrowing commit (with the 20784 tidy, `scratch/tidy-20784.patch`).

## State at 23:45 PST 12-13 (the block above was written about 23:38 PST, not 23:48)

- LANDED: piece (b) is on origin/ltx-rt as dc803793a692 (push started 23:40:45 PST, marker
  `tt-project/state/pushes/t1842-20261214-074045-3814812.json`, pushed 23:44 PST). `landed:` note sent.
- ROWS: the task 1842 section is appended to `/home/smarton/fasth3/data/flash-ref-overhead/ROWS-floor.md`
  (rows at 6 and 4 forwards, overhead left; sheet at 4 forwards +1.16 s on seeds 43/44). Still to add: the rule
  verdict lines and job jd's result.
- Piece (a) decision: NOT built in this run. Rule 1809 at 4 forwards: sheet misses line 7 (sound level with the floor
  -0.51 / -1.06 / -1.20 dB against floor off; limit 1.0 dB); voice open on line 6 (VBench list `t1842-vb` running).
  A narrowing for sheet jobs of 4 forwards is not a small exact change: `reads_floor = False` makes the request skip
  rung 79872 (a padding change, never measured), and there is no per-request "rung 79872 without the floor" path
  (floor off ran with the process-wide MINIMAX_H3_AGMM_TABLE_FLOOR=0). Goes to a `continue:` follow-up with the
  20784 tidy (`scratch/tidy-20784.patch`) and the `reads_floor` comment line.
- Running: job t1842-jd (sheet arm on tree-14e5f5e16c25, broker job 058 on yyz2-d30u08; `runs/7235/t1842-d.rc`),
  VBench `runs/7235/t1842-vb.rc`.
- Next: when jd shows 3 sheet clips byte-equal to 1809's (`python3 scratch/rows1842.py tree-14e5f5e16c25 cs`): move
  the serve line 721c4cfd08d2 -> dc803793a692 (read the file first, fresh backup, ancestor check, `SERVE line:` note);
  sulphur note + `SENT flash ref pieces:`; judge when VBench is in (`python3 -I tt-project/t1842/judge1842.py` from the
  root); `ROWS flash ref pieces:` and `DUE flash ref pieces:` notes; `tp-commit --check`; result.json.

## State at 23:52 PST 12-13

- Update of 23:45 PST (orders 5689 / 5688): FastH3 lands no change to the Flash model path without telling ltx-rt-mac
  first. My push of dc803793a692 landed at 23:44 PST, before the update reached this run (23:46 PST). Told ltx-rt-mac
  after the fact: note df47619260e9e313 (`ttp note --reply a63c65cbf6b9ebc4`; `--to ltx-rt-mac` does not work from
  this machine). Say so in the hand-off. No further Flash-path push without a note first.
- Job jd (sheet arm on 14e5f5e16c25): 3 clips byte-equal to 1809's (host load 63-65, no seconds rows).
- Serve line was moved by another task to 6c3371f0f70e at 23:30 PST. Mine is HELD until the landed head itself passes
  on a device: tree-dc803793a692 staged on yyz2-d30u08 (ledger 10263), job t1842-je = broker job 059, arms cs c a,
  sent 23:47:45 PST, detached as `runs/7235/t1842-e` (queued behind job 049 at 23:49 PST). d30u08 reason: tree, build
  and Flash weights sit only there; c21u08's device rows are suspect (order 5668); picker read 23:46 PST.
- `scratch/after-je.sh` does the rest mechanically (dry run: `--dry`): checks je's clips byte-equal (voice + sheet at
  least 6, none differing), moves the serve line forward with a backup, `SERVE line:` note, the sulphur note (987
  characters), `SENT flash ref pieces:` note, a line in ROWS-floor.md; then, when `runs/7235/t1842-vb.rc` is 0, the
  judge's VERDICT lines into ROWS-floor.md. It prints `RESULT ok` or why it held. Run it again if VBench was not in.
- `ROWS flash ref pieces:` note sent 23:52 PST. Still owed: `DUE flash ref pieces:` note, result.json.

## State at 23:58 PST 12-13 (hand-off: waiting on job je)

- result.json of run 7235 written as `waiting` (retry: `ttp detach --check .../runs/7235/t1842-e.rc`, light wake).
- `ROWS flash ref pieces:` and `DUE flash ref pieces:` notes sent. tp-commit --check lists none of mine.
- EXACT NEXT STEP: `bash scratch/after-je.sh` in this worktree (once; again later if VBench was not in), then write the
  final result.json of the new run from `scratch/result-draft.json` (its `_how_to_finish` key says what to change; it
  holds the follow-up for sheet jobs of 4 forwards). If the script says the check did not pass: serve line stays held,
  say so, and hand the follow-up a line on it.
- fasth3-gap-row not run: row `ref2va-setup` belongs to tasks 906 / 947 / 966; my 0.10 s is measured on Flash only.

## State at 00:12 PST 12-14 (run 7263: finished)

- Job je (broker job 059, yyz2-d30u08, 23:51-23:58 PST) on the landed head dc803793a692: res `7 436 69.05 059`.
  Voice + sheet 6 of 6 clips byte-equal to task 1809's, none differing. The twin arm did not run
  (stopped on time: 109 s left, 150 needed; host load 67-72). Cover for the twin: jobs jb and jc, the change touches
  only reference jobs, base 6c3371f0f70e checked by task 1850. je's seconds are not rows.
- `bash scratch/after-je.sh` ran once: serve line 6c3371f0f70e -> dc803793a692 at 00:01 PST 12-14
  (backup `.bak-1214-t1842` beside it), sulphur note 9612f55dd4cd6e3d (read), SENT note filed,
  ROWS-floor.md has the je line and the verdicts.
- Rule 1809 at 4 forwards with VBench in: voice pass; sheet miss (line 7, sound level); table line does not land.
- 00:01 PST update (order 5706, yyz2-d30u08 device-down report): nothing to withdraw (je had ended); broker
  answered at 00:05 PST, its row for 059 shows exit 0, rc file holds 7. No job of this task on yyz2-d35u02.
- Hand-off: status done, written to run 7263's result.json. Left for the follow-up: the floor choice for
  sheet jobs of 4 forwards (with the 20784 test tidy, scratch/tidy-20784.patch).
