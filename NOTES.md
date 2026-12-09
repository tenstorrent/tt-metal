# Task 1669: Flash factored weights, six seeds of to_qkv only

State (run 6375, 2026-12-09 EST):
- COST of the line so far: $151.21 (tasks 1629, 1634, 1656).
- Land branch: `ttp/t1669-flash-factored-weights-six-seeds-of-to-q-land`, worktree `/home/smarton/fasth3/data/t1669/land`,
  head ee99b3368114 on origin/ltx-rt 29a433ebbce3: 3 of task 1656's 4 commits (no WIDE key), 346 added lines.
- Drivers: `tt-project/t1669/` = task 1656's set with 1656 -> 1669 in names, labels and folders; PICTURE-RULE.txt and
  ALLOW-rule.json are byte-equal copies (sha256 a2491448deff..., a64a45120a91...).
- Task 1656's review (run 6373): pass. Finding 1: to_qkv on first + last, seed 43, frame 24 fur gap +0.09 against the
  0.03 seed line in the three-seed table, so that cell is expected to miss again. Not moot: the text cell was never
  measured, and ltx-rt has since changed the first + last cell itself (BALANCED pins, decoder HiFi4), so its renders
  are new on this base.
- Coordinator update 14:43 EST: text clips first (stage a1), one job per lock hold, never two back to back while
  another FastH3 task waits; a miss ends as a proposal.

Chain (project host, detached, one stage per launch):
  BOX1669=yyz2-d30u08 ARM1669=qkv INPLACE1669=1 X1669=/home/smarton/fasth3/data/t1669/land SHA1669=<land head> \
    ttp detach chain1669-<stage> --idle-ok "waits on the lane lock" -- tt-project/t1669/chain1669.sh <stage>
  stages: a1 (text 44 42 43), e1 (first + last 44 42 43), a2 (text 46 47 48), e2 (first + last 46 47 48), then pic.
  Records: /home/smarton/fasth3/data/t1669/chain/yyz2-d30u08/state, post/SEC-<stage>.txt, post/QUAL-*.txt.

Next step: see the last lines of this file.

## State at 14:55 EST 12-09 (run 6375, after compaction 3)

- Lean tests on land head ee99b3368114: `ttp checks --target origin/ltx-rt` ran checks 1-4 clean
  (h3-host-tests.sh holds test_flash_minimax_h3.py and test_trace_release_minimax_h3.py: 828 passed, 3 skipped).
  My own 5th command used a bare `python` without numpy (environment, not the head): for the final checks give
  no extra command, or call `/home/smarton/fasth3/tt-metal/python_env/bin/python`.
- Text stage launched 14:49 EST, detached: chain `chain1669-a1` (pid 3578849),
  log `tt-project/state/runs/6375/chain1669-a1.log`, rc `.../chain1669-a1.rc`.
  Launch line: `BOX1669=yyz2-d30u08 ARM1669=qkv INPLACE1669=1 X1669=/home/smarton/fasth3/data/t1669/land
  SHA1669=ee99b3368114dff877ec31253a6f9300a6f0dcc7 ttp detach chain1669-a1 --idle-ok "waits on the lane lock of
  yyz2-d30u08" -- tt-project/t1669/chain1669.sh a1`. It waits for the lane lock behind task 1652 (coordinator
  update: 1652 first, one job per lock hold, never two of mine back to back while another FastH3 task waits).
- Ledger entry 8755 on yyz2-d30u08 (files only). Close after clean1669.sh, or keep the leaf if the change lands.
- Obligation o569: progress recorded 14:48 EST; next one due by 16:48 EST.
- Job count: at most 4 (a1, e1, a2, e2). If a1 needs a second job (the to_qkv leaf is built in it, about 160 s),
  drop e2 (first + last seeds 46 47 48) and say so.
- Open point for step 5: MINIMAX_H3_FLASH_FACTORED is read at load (FlashLayout.from_env, line 106 of
  pipeline_minimax_h3_flash.py), not per request. A default "for one cell" needs the layout chosen per
  cell at load, or both cells must hold. Decide at the verdict.

Exact next step on wake: read `/home/smarton/fasth3/data/t1669/post/SEC-a1.txt` and the chain log; check the qkv
arm logged `Flash factored: ff1 0 blocks, to_qkv N blocks`; post `FIRST:` with the text rows (seconds per arm,
load, stages); `ttp obligation progress o569`; then launch stage `e1` the same way (name chain1669-e1), later
`a2`, `e2`, then `pic`; judge with `scatter1669.py --allow ALLOW-rule.json`.

## Run 6384 (12-09, 15:00-15:40 EST)

- First text job k1669a11-195754 ended rc=3 after 1 s, device never opened. First error line:
  `job1669 15:15:04 EST: missing: t1669/test_t1669_spike.py; nothing opened`. Cause: the chain stages no spike test
  (6f0eaea40f55) but the job body still required it; the dry run's stand-in lane made the file, so it passed.
  Fix fec543198186 (body + dry run); dry run passes on the new body and misses on the old one.
- Relaunched 15:17 EST as `chain1669-a1b` (pid 1048291), stage a1 = text seeds 44 42 43, both arms in one job.
  Log and rc: tt-project/state/runs/6384/chain1669-a1b.{log,rc}. It re-stages the job files under the lane lock first.
- Coordinator update 14:50 EST: the 10 s text cell is the whole device work (six seeds: a1 then a2). NO e1/e2.
  First + last is a proposal from task 1656's tables: written, tt-project/t1669/PROPOSAL-firstlast10.md and
  RULE-fl10-qkv-1656.txt. By the rule as written that table has 4 seed reads over (fur f24 s43 the hard-line one;
  hair f120 s43, edge f120 s43, thin lines eyes s42 of part 2), not one.
- Update (d): the body sets MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1, read only in the pipeline's warmup(); the driver
  builds with warmup=False and renders an untimed warm clip first in each process, and does not set trace_audio off.
  Say so beside each seconds row; the row is not like-for-like with Parshwa's 13.54 s.
- Jobs so far: 0 opened the device. Plan: a1, a2, and one default-path clip if the text cell lands (3 of 4).

Next step: read /home/smarton/fasth3/data/t1669/post/SEC-a1.txt and the chain log; check the qkv arm logged
`Flash factored: ff1 0 blocks, to_qkv N blocks`; `ttp note "FIRST: ..."` with the rows; obligation progress o569;
launch a2 (same line as a1b, stage a2, name chain1669-a2) once no other FastH3 task waits on the lane; then
`chain1669.sh pic`, scatter1669.py --allow ALLOW-rule.json on the tx10 table, per seed; verdict; landing or proposal.

## Run 6389 (2026-12-09, 15:25-15:40 EST)

- Job k1669a11-202653 (stage a1, 153 s, yyz2-d30u08): base arm rc 0, three timed text clips; qkv arm rc 1 at the
  device open, 4 s after the base process closed the device. Chain rc=6. First error line (15:29:23 EST):
  `TT_THROW: Device 27: Timed out while waiting for active ethernet core 21-25 to become active again. Try resetting
  the board. Minimum tt-firmware version is 18.10.0 (assert.hpp:104)` (llrt.cpp:781, base-firmware heartbeat).
  The arm never loaded a model: not a fault of the change. No reset by us (borrowed box). Quad told and asked whether
  their 15:31 EST job opened every chip: note 438be316a5bf4052 (delivered; no answer read yet).
- Base rows of that job (kept: /home/smarton/fasth3/data/t1669/post/SEC-a1.job202653.txt, ab-a1.job202653.jsonl):
  seed 44 13.925 s (load 7.2), 42 13.787 s (6.6), 43 13.850 s (5.9); mean 13.854 s; forward 2.033 s x 6 = 12.206 s,
  decode 1.385 s. Untimed warm clip first; body sets MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1. Not like-for-like with
  Parshwa's 13.54 s. Frame hashes: s44 c126f1c4565da800, s42 0c2afa7c3514daa5, s43 271a81ad431ebe84 (the rerun's
  base arm should repeat them).
- `FIRST:` note posted (base rows, qkv no row, the device-open failure).
- Files of job 202653 set aside with suffix `.job202653`: on the lane t1669/out/fl1669a-{base,qkv}.job202653, here
  /home/smarton/fasth3/data/t1669/out/fl1669a-{base,qkv}.job202653 and post/*.job202653.*.
- Relaunched a1 with BOTH arms in one job (the seconds rule needs both arms in one job), 15:33 EST:
  `RETRY1669=1 BOX1669=yyz2-d30u08 ARM1669=qkv INPLACE1669=1 X1669=/home/smarton/fasth3/data/t1669/land
   SHA1669=ee99b3368114dff877ec31253a6f9300a6f0dcc7 ttp detach chain1669-a1c --idle-ok "waits on the lane lock of
   yyz2-d30u08" -- tt-project/t1669/chain1669.sh a1` (pid 1744102).
  Log and rc: tt-project/state/runs/6389/chain1669-a1c.{log,rc}. At 15:35 EST it waits on the lane lock (Quad task
  15516, job b5smoke2, since 15:31 EST).
- Job count (cap 4): 195754 (1 s, opened nothing), 202653 (base ok, qkv lost at the open), a1c (3rd). a2 is the 4th.
  A default-path clip on the exact head, needed only if the text cell lands, would be a 5th submission: say so.
- ltx-rt tip is now f45ee407c95d (one ref2va-only commit); the land head ee99b3368114 is still on 29a433ebbce3;
  `ttp push` rebases. Does not touch Flash text clips.
- Rule for the text cell: PICTURE-RULE.txt covers tx10 (12 lines under "tx10" in NUMBERS OF 2, hard lines 3c and 3d);
  no need for task 1634's lines.

Next step: read post/SEC-a1.txt and chain1669-a1c.log; if the device-open error came back, no reset: tell Quad, hand
off with it. Else check the qkv arm's `Flash factored: ff1 0 blocks, to_qkv N blocks` line and the base hashes, post
the rows, obligation progress o569, launch a2 (stage a2, name chain1669-a2, same line without RETRY1669) once no
other FastH3 task waits on the lane; then `chain1669.sh pic`, scatter1669.py --allow ALLOW-rule.json on the tx10
table, per seed; verdict; landing or proposal.

## Run 6403 (2026-12-09, 16:49-17:00 EST)

- Job k1669a11-203336 (chain1669-a1c, 16:42-16:47 EST, after Quad's reset: its rows count): both arms rc 0, 330 s.
  Table: /home/smarton/fasth3/data/t1669/post/SEC-a1.txt. 10 s text, seeds 44 / 42 / 43:
  base 14.005 / 13.795 / 13.878 s (mean 13.893, host load 44-49), to_qkv 13.775 / 13.696 / 13.757 s (mean 13.743,
  load 10-12). Gain 0.150 s a clip at unequal loads: forwards column 0.100 s (one forward 2.0280 -> 2.0123 s, x 6 = 0.094 s), text 0.021, decode
  0.012, set-up 0.008, rest 0.009. Per seed -0.230 / -0.099 / -0.121. Base frames repeat job 202653's hashes
  (c126f1c4565da800, 0c2afa7c3514daa5, 271a81ad431ebe84). qkv arm: `Flash factored: ff1 0 blocks, to_qkv 12 blocks`.
  Untimed warm clip first; body sets MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1: not like-for-like with Parshwa's 13.54 s.
  Job 202653's rows do not count (Quad's reply 6ea3c65afa5db753: only jobs started after 15:46 EST).
- Rows note (`FIRST (counted job)`) and obligation progress o569 posted 16:50 EST (next due by 18:50 EST).
- Decision: picture rows of seeds 44 42 43 BEFORE the job for seeds 46 47 48 (rule 5 is per seed: a miss on one of
  the three settles the cell, and the a2 device job is then not spent; the coordinator did the same for first + last).
- Launched 16:51 EST: `BOX1669=yyz2-d30u08 ARM1669=qkv INPLACE1669=1 X1669=/home/smarton/fasth3/data/t1669/land
  SHA1669=ee99b3368114dff877ec31253a6f9300a6f0dcc7 ttp detach chain1669-pic --idle-ok "waits on the lane lock of
  yyz2-d30u08" -- tt-project/t1669/chain1669.sh pic` (pid 1697808). Log and rc:
  tt-project/state/runs/6403/chain1669-pic.{log,rc}; rows log /home/smarton/fasth3/data/t1669/chain/yyz2-d30u08/
  rows-fl1669a-qkv.log. It waits on the lane lock (Quad task 15516, job b5smoke2, since 16:47 EST; 1 ahead).
- Jobs (cap 4): 195754 (1 s, opened nothing), 202653 (qkv lost at the device open), 203336 (counted). a2 would be the
  4th; a default-path clip on the exact head (step 5, only on a landing) comes on top.

Next step: read the chain log's `pic:` line (rc 0 = table there, 9 = a tool failed or was skipped) and the QUAL
table under /home/smarton/fasth3/data/t1669/post/ (QUAL-fl1669a-qkv-vs-fl1669a-base*.txt); run
`tt-project/t1669/scatter1669.py --allow tt-project/t1669/ALLOW-rule.json <table>`; look at the pairs and difference
videos before the numbers (rule 5, message id 2382). A per-seed miss on a line of the tx10 list or hard line 3c / 3d:
the cell misses: PROPOSAL (text) in the hand-off with the per-seed table and pairs, beside
tt-project/t1669/PROPOSAL-firstlast10.md; no a2. Every line holds on the three seeds: launch `a2 pic` in one chain
(name chain1669-a2), then the six-seed verdict; on a hold see the open point for step 5 above (default per cell).

## Run 6412 (2026-12-09, 17:08-17:15 EST, light wake after the project host's reboot at 17:02 EST)

- chain1669-pic of run 6403 died with the reboot while it still waited for the lane lock (rows log: only `ttp lock:
  waiting` lines, then SIGTERM): no picture row was made, nothing ran on the lane.
- Read before the relaunch: `ttp lock --probe yyz2-d30u08` free, `ttp occupancy yyz2-d30u08 --step test` free; the
  lane's 1-minute load was 122-128 from Quad's CPU suite pool (nice 19; no device job in the process list). The
  picture rows carry no seconds.
- Relaunched 17:09 EST with the same command (pid 241493): log and rc
  tt-project/state/runs/6412/chain1669-pic.{log,rc}; at 17:09:36 EST rows1669 had the lane lock and had sent its files.
- Next step: unchanged from the section 'Run 6403' above, with the `pic:` line read from
  tt-project/state/runs/6412/chain1669-pic.log.

## Run 6416 (2026-12-09, 17:10-17:20 EST, standard wake on the 17:10 EST update)

- Update of 17:10 EST acked. Checked after the reboot: the counted text rows of job 203336 stand
  (/home/smarton/fasth3/data/t1669/post/SEC-a1.txt: base 13.893 s, to_qkv 13.743 s, gain 0.150 s at unequal loads,
  base 44-49 against 10-12); no half-written result in the data folder; clips and rows.npy of both arms are whole.
- chain1669-pic (run 6412, pid 241493) is alive: its rows job took the lane lock of yyz2-d30u08 at 17:13:24 EST
  with nobody waiting and makes the picture rows in place (CPU only, cores 56-63, nice 19). The lock is the lane's
  exclusive lock, one hold of at most 540 s; exit 7 queues again at the back (up to 6 holds). At 17:16:30 EST it
  was on seed 42's difference video.
- Queue order on yyz2-d30u08 among FastH3 tasks (update): task 1672, task 1667, task 1668, then this task, then
  task 1673's timing job. The a2 device job is launched only when none of 1672, 1667, 1668 waits on the lane
  (`ttp lock --probe yyz2-d30u08`, `ttp machines activity yyz2-d30u08`).
- Open point for step 5, read in the land head (ee99b3368114): the key is read once at load
  (FlashLayout.from_env) and text and first + last share the t2va weights, so a default of to_qkv would also
  factor first + last, which misses the rule (seed 43 frame 24 +0.09 against 0.03). A text-only default needs a
  choice per request between factored and dense to_qkv (a second set of to_qkv weights or a swap, and traces of
  its own): more than a default flip, and the land head already adds 346 lines (cap 400). Decide at the verdict.
- Seconds caveat: the base arm ran first under the higher load. If a2 runs, read the gain per seed beside the
  load, and say the loads were unequal.
- Next step: unchanged from 'Run 6403', with the `pic:` line read from
  tt-project/state/runs/6412/chain1669-pic.log.

## Run 6421 (2026-12-09, 17:30-18:00 EST, wake on chain1669-pic rc 0): verdict, proposal, clean-up

- Picture rows of text seeds 44, 42, 43 (job 203336's clips) done 17:29:47 EST. Verdict by the rule as written
  (tt-project/t1669/RULE-tx10-qkv-1669.txt): text 10 s MISSES hard line 3d (luma) on 3 seed reads: seed 44 frame 0
  +0.3 against 0.1, seed 44 frame 8 +0.7 against 0.3, seed 42 frame 8 +0.7 against 0.3. Every other line ok on each
  seed; three-seed means all ok. By eye (pair sheets of each seed; seeds 42 and 43 read after the numbers): arm as sharp as base, no darkening, seams or
  artifacts; the arm paints a different scene from the same noise (PCC frames 0.79 to 0.91).
- Decision: no job for seeds 46, 47, 48 (the rule is per seed, renders repeat exactly: the cell is settled), no
  landing. Device jobs used: 3 of 4 (195754 opened nothing, 202653 lost the arm at device open, 203336 counted).
  The seconds stay one job at unequal loads: 0.150 s whole call, 0.094 s from 6 forwards (forwards column 0.100 s):
  the 0.10 s line is not shown to hold.
- Review lane (opus, fresh context) on head 1a1babdd7729: one block (the 'x 6 = 0.10 s' arithmetic, fixed to
  0.094 s and a range of 0.09 to 0.15 s) and five notes, all folded in (3b wording of first + last, what the eye
  read looked at, the pair the seed lines come from, the cross-check with task 1634's 0.54 s, a per-arm count in
  clean1669.sh). Report: tt-project/state/runs/6421/ponytail-report.md.
- Written: tt-project/t1669/PROPOSAL-text10.md (per-seed table, seconds, recommendation), pair sheets
  tt-project/t1669/pairs/PAIR-fl1669a-qkv-vs-fl1669a-base-text-s{44,42,43}.jpg (pairtext1669.py from the look
  pages' frames), QUAL and SEC tables copied into the task folder. First + last: PROPOSAL-firstlast10.md (as before).
- Land work kept without a push: tag archive/t1669-flash-factored-qkv-ee99b3368114 (local; 3 commits on ltx-rt
  29a433ebbce3, 346 added lines, lean tests passed in run 6375); land worktree and -land branch removed.
- Lane clean-up done 17:35-17:38 EST: clean1669.sh (threshold 6 mp4, removes the factored leaf
  *_factored_204a9518 too) as detached job clean1669 under the lane lock, rc 0, `CLEAN1669 DONE`: the lane's
  t1669 folder, /mnt/raid/smarton/fasth3-t1669 and the leaf are gone (/mnt/raid 6% used); clips are on blx04
  under /home/smarton/fasth3/data/t1669/{out,vid}. Ledger entry 8755 closed.
- Nothing else is open. No follow-up task: the factored weights line ends here unless the user says otherwise.

### Run 6421, 17:55 EST: re-check of the review folded in
- Review re-check on head 18df7481cfca: no block left; 3 notes fixed here (first + last proposal says two of three
  seeds; eye read worded as what was opened, pair sheets of seeds 42 and 43 now read; cross-check names task 1634's
  0.69 s and task 1656's own 0.45 s for both layers).
- Coordinator update 17:48 EST (Quad's soak on yyz2-d30u08, load 87): no second job is sent, the cell misses by the
  rule; acked.
- Next step: `ttp checks` on the head, `tp-commit --check`, write result.json (status done, no_push, the chat
  message with both proposals). No follow-up task: the factored line ends without the user's word.
- 18:00 EST: PROPOSAL-text10.md said the switch stays in the tree; it is not on ltx-rt (grep of origin/ltx-rt: no
  MINIMAX_H3_FLASH_FACTORED). Fixed: the code is only on the local tag archive/t1669-flash-factored-qkv-ee99b3368114.
