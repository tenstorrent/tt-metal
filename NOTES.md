# Task 1561: land the Flash 15 s first + last extra SDPA cores (112 at Q 256)

Run 5932 (dispatched 2026-12-08 20:55 EST), run 5963 (woken 22:15 EST for review task 1570's finding). Branch `ttp/t1561-land-the-flash-15-s-first-last-extra-sdp`.

## State (00:31 EST 12-09, run 6011): land head dda3df31bb44, chain waits for blx04's turn check

- Land branch `ttp/t1561-land-the-flash-15-s-first-last-extra-sdp-land` (worktree `tt-project/worktrees/t1561-land`), head
  **dda3df31bb445b1aabd03aae319f50c2e8e1aa86** = origin/ltx-rt ba296b215de6 + the one code commit (193 added lines,
  33 deleted). It differs from b4574fcadc8b's commit only by the op test opening the Galaxy's whole (4, 8) mesh (job
  340's set-up failure, see "Run 6011" below). Build inputs equal b4574fcadc8b's: build 31b1be538848 reused.
  Tree copy `/home/smarton/fasth3/data/t1561/tree-dda3df31bb44` (COMMIT, BUILD).
- `ttp checks --target origin/ltx-rt` on dda3df31bb44: 4 checks passed (run 6011, checks.log there).
- Ponytail lane on dda3df31bb44: see `tt-project/state/runs/6011/ponytail.json`. A later run that pushes needs the
  lane's file in its own run folder: run the lane again on the head it pushes (same diff: seconds).
- The head check's HyperFlow clip: ltx-rt ba296b215de6 made every job but first + last decode at HiFi4, so the old
  want e3cfdbb1a5528bec (old base 891bd27dc747, task 1510's rows) no longer holds as served. Arm `headh` renders the
  8-step HyperFlow text clip with `H3_VAE_DECODER_MM_FIDELITY=off` (each op's own fidelity, the decoder as before)
  and wants e3cfdbb1a5528bec: equal frames mean the denoise and the old decode are untouched by this commit. The
  Flash clips are first + last (decode unchanged) and run as served: 10 s wants 0b9816e082610250, 15 s ON wants
  8adfa694a6742f08. If `headh` differs: render the same clip with the same key on a tree of ba296b215de6 before
  judging (the difference may come from an ltx-rt commit since 891bd27dc747, not from this one).
- Device plan, stated before the first submit on this head: blx04 only (exabox void by the 00:13 EST update),
  one job at a time, each 600 s at most, preemptable: `optestb` (op test, about 3 box-minutes), `headf` (Flash 10 s
  first + last, about 7), `headh` (HyperFlow 8-step, about 6-8), `flashonheadb_15` (Flash 15 s first + last ON, about
  10; a second job if its warm-up runs past 570 s). 4 to 6 jobs, 30 to 45 box-minutes.
- Chain: `tt-project/t1561/chain1561.sh` re-pointed (new labels, so nothing of jobs 340, 348, 352 is adopted). It
  submits nothing before `tt-project/harness/bin/fasth3-blx04-turn` exists (a 60 s wait loop in front of the first
  arm); after that device-lint answers 75 while it is not our turn and chainlib retries each minute. It exports
  `FASTH3_BLX04_REASON` (device-lint's last-resort rule, correction #4346). Started detached:
  `ttp detach chain1561 --idle-ok "waits on the blx04 turn check, then the blx04 broker" -- bash tt-project/t1561/chain1561.sh`
  from this worktree. It ends by writing `/home/smarton/fasth3/data/t1561/HEADCHECK.txt` (last line `CHAIN1561 DONE`).
- Job 348's Flash 10 s row on the OLD head b4574fcadc8b (frames 0b9816e082610250 = want, warm call 15.433 s) is not
  counted for the landing: `headf` runs it again on dda3df31bb44.

## Exact next step (after the chain ends)
1. `cat /home/smarton/fasth3/data/t1561/HEADCHECK.txt`: wants `LAND CHECK PASS` (op test `1 passed`; headf, headh and
   flashonheadb_15 rows all SAME).
2. PASS: `git fetch origin ltx-rt`. Still ba296b215de6: in `tt-project/worktrees/t1561-land` run the ponytail lane
   for the run's own folder, then `ttp push --detach`; wait on its retry_when. ltx-rt moved: rebase the one commit;
   if a build input or a Flash / HyperFlow path moved, rerun the chain on the new head first (new labels).
3. After the landing: `ttp note "landed: <full sha> ..."` (key MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES, off value 0,
   steady calls 27.70-27.81 s on against 28.54-28.57 s off, author's table 27.77 s at 15 s); one
   `ttp note --to sulphur` with the same plus the flicker row (static_leaves flicker 0.15500 on, 0.14833 off) and the
   commit named as validated for serving (order o635); bring `/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt` up
   to date if this task's landing is the newest validated commit (o635); `bin/fasth3-gap-row` for the row;
   `ttp task FastH3 superseded 1540 <landed sha>`; `ttp obligation receipt o569 "<evidence>"`.
4. FAIL: land nothing; hand back the rows and the side-by-side pairs, with the failed job's first error line and its
   last 20 log lines.

## Earlier state (23:25 EST 12-08, run 5991, land head b4574fcadc8b; replaced by the above)
- Land head now: b4574fcadc8b81468800903e88747c54c2ef64a1 = origin/ltx-rt 14036f3c9c2fbe6a4714c31fae2e84a71e4cf26c
  + one commit (task 1578's cut of review 1576's findings: the links guard at attention_minimax_h3.py:535, its test
  row and a comment clause; 192 added lines). Re-review 1579 (run 5985) passed it with no finding. My land branch
  `ttp/t1561-land-the-flash-15-s-first-last-extra-sdp-land` points at it (branch -f, no checkout). The task branch
  holds the same code (a68ffbb29ca4 cherry-picked as 8cf482bd2f79; `git diff b4574fcadc8b HEAD -- models ttnn tests`
  shows only ltx-rt's own 14036f3c9c2f, the ErosMax chroma trim, which Flash and HyperFlow jobs never take).
- ltx-rt at 23:19 EST: 14036f3c9c2f, not moved, so no rebase.
- Tree copy `/home/smarton/fasth3/data/t1561/tree-b4574fcadc8b` (written by cancelled task 1582): checked with
  `diff -rq` against a fresh `git archive` of the head (same five paths): equal, only COMMIT and BUILD on top, both
  right. Kept, not remade.
- Build: `git diff --quiet 31b1be538848 b4574fcadc8b` over the build-input paths is rc 0, so build
  `/home/smarton/fasth3/data/builds/31b1be538848` serves this head; no new build.
- `chain1561.sh` re-pointed to tree-b4574fcadc8b (commit ae1cf100bc5f). Three input checks ok on the new head,
  device-lint rc 0 for the three commands, box-health 'broker up, device not held', occupancy free.
- Device plan stated before the first submit: 3 preemptable jobs of at most 600 s, about 25 box-minutes.
- Chain started 23:20 EST: `ttp detach chain1561` (pid 2713631; log and rc in tt-project/state/runs/5991/chain1561.*;
  the chain's own log, results and state in tt-project/t1561/chain1561.*). Job 340 = optest.1, queued behind FastH3
  jobs 338 (task 1560) and 339 (task 1581).
- `ttp checks --detach --target origin/ltx-rt` on 8cf482bd2f79 started 23:22 EST (result:
  `ttp checks --result tt-project/state/runs/5991`).
- Ponytail lane on b4574fcadc8b: passed in task 1578's run and in review 1579's run (5985/ponytail.json, no
  findings); not run a third time.

## Earlier next step (for head b4574fcadc8b; replaced by the above)
1. `cat /home/smarton/fasth3/data/t1561/HEADCHECK.txt`: wants `LAND CHECK PASS` (op test passed; Flash 10 s
   0b9816e082610250, HyperFlow 8-step e3cfdbb1a5528bec, Flash 15 s 8adfa694a6742f08 all SAME).
2. PASS and `git fetch origin ltx-rt` still 14036f3c9c2f -> `git switch ttp/t1561-land-the-flash-15-s-first-last-extra-sdp-land`,
   `ttp push --detach --land`, switch back; wait on its retry_when. ltx-rt moved: rebase the one commit, and if a
   build input or Flash/HyperFlow path moved, rerun the chain on the new head first.
3. After the push: `ttp note "landed: <full sha> ..."` (key MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES, off value 0,
   27.70-27.81 s a call against the author's 27.77 s; 28.54-28.57 s off), `ttp note --to sulphur` with the same and
   the flicker row (static_leaves 0.15500 on, 0.14833 off), `fasth3-gap-row`, `ttp task FastH3 superseded 1540 <sha>`,
   `ttp obligation receipt o569`, the chat `message` in result.json.
4. FAIL -> land nothing: the rows and side-by-side pairs (dense left, arm right) for a proposal.
5. Follow-up after the landing (folded from task 1578): the comment at SDPAProgramConfig.sub_core_grids in
   sdpa_config.hpp, riding on the next landing that needs a tree build.

## Earlier state (22:29 EST 12-08, land head fb85a8cecb11, replaced by the above)
- Base: origin/ltx-rt 5c9369c8e26e9336455b4efd386c9a94b9c79a93.
- Land head (the one commit to land): fb85a8cecb11e0fc99c901aceff38f4af486528e on local branch
  `ttp/t1561-land-the-flash-15-s-first-last-extra-sdp-land` (made with commit-tree, no checkout) = the base + one
  commit: task 1540's 16490d010193, the review cuts, the op test and run 5963's rows check, message corrected to
  "14 heads x 56 Q chunks". 195 lines added, 33 deleted. On the task branch the same code is f23fef0f8623 +
  4ee4db82e5fa (`git diff fb85a8cecb11 HEAD` is empty over the five code files); notes and drivers sit on top
  and stay off the land branch.
- Op test: `models/tt_dit/tests/unit/test_ring_joint_attention.py::test_ring_joint_sdpa_extra_cores` (the spec
  named tests/nightly/blackhole/sdpa/test_ring_joint_sdpa.py; `run_ring_joint_sdpa` and `test_ring_joint_sdpa_shapes`
  live in the tt_dit file). The model's own split: 1x2 ring, 14 heads, 2 x 14208 rows, Q 256 / K 512, 784 Q chunks on
  110 + 2 cores, PCC 0.999 against torch, on the whole output and (run 5963) on the rows the two extra cores
  compute alone: head 13, local rows 10752-14207 of each device (the helper derives them from the flat Q split).
  Needs a device: not run yet. If correct rows read below 0.999 there, the review's fallback is to compare with the
  same call at `extra_sdpa_cores=0`.
- VBench rows (step 3): `tt-project/t1561/vb-rows.txt`. Job 283's ON clips are byte-equal (cmp) to task 1510's
  flashq256_15 and job 277's OFF clips to task 1510's flashq192_15, seeds 44 / 42 / 43, so task 1510's rows
  (`/home/smarton/fasth3/data/t1510/vb/`) are reused; nothing was scored. 3-seed means ON / OFF (diff; spread):
  subject 0.97345 / 0.97353 (-0.00009; 0.00056), background 0.98206 / 0.98243 (-0.00037; 0.00057),
  imaging 0.78708 / 0.78712 (-0.00004; 0.00077): three tolerated misses inside the spread; motion smoothness
  0.99529 / 0.99519 and dynamic degree equal hold. Spread = task 1488's |LD15 - OFF15| (its NOTES.md, run 5616; its
  clips and logs are gone; it has no spread for motion smoothness or dynamic degree, which hold anyway).
  Verdict of the VBench part of the land rule: holds.
- Review findings of task 1540 (`tt-project/state/runs/5933/findings-for-1561.md`) and of cancelled task 1563:
  taken: 1 (op test; task 1563's one finding), 2 (the two "1","1" test rows cut), 3 (`and not windowed`), 4 (the
  comment line). Left: 5 (a comment line in sdpa_config.hpp: a C++ header change moves the build key, so a cold
  build and a device rerun for one comment) and the "0" test rows (the off switch's only test).
- Review task 1570 (run 5957, `tt-project/state/runs/5957/findings-for-1561.md`), six findings. Taken: 1 (the
  rows check above: the test can now fail when the extra cores' rows are wrong; whole-output PCC stays 0.9997-0.9999
  with only those rows wrong), 2 (commit message: 14 heads x 56 Q chunks), 3 (rows 13952, 15040, 4736 of the
  floor-rung table test cut). Left: 4 (the "0" row stays: the off switch's only test, as on ltx-rt), 5 (comment in
  sdpa_config.hpp: a header edit moves the build key, so a cold build and device rerun for one comment; can follow
  the landing), 6 (torch reference of the op test: measured 19.5 s on 4 threads at nice 19, `tmp/ref_time1561.py`,
  so no per-head loop is needed for the 570 s job). Not added: the review's optional "overlapping sub_core_grids
  raises" call (about 25 lines of set-up for a validate line; smallest form).
- Ponytail lane (opus): pass on fb85a8cecb11 against 5c9369c8e26e, no blocks, one note = finding 5
  (`tt-project/state/runs/5963/ponytail.json`). Run 5932's lane passed on f23fef0f8623.
- Commit hook `check-models-do-not-import-tests` fails on ltx-rt's own models/tt_dit/tools/diffvae_bench.py:756, not
  on a file of this change: run 5963's commits skipped that one hook (SKIP=), all others passed.
- `ttp checks --target origin/ltx-rt`: 4 checks passed on b803895ce444 (the land head's code + notes and drivers),
  rc 0 (`tt-project/state/runs/5963/checks.out`). CPU test of the table: `-k floor_rung_takes` 6 passed.
- Build: done 21:41 EST, rc 0 (`fasth3-build --tree 31b1be538848`): `/home/smarton/fasth3/data/builds/31b1be538848`
  (`.fh-build-ok`). Its build inputs are equal to fb85a8cecb11's (`git diff --quiet 31b1be538848 fb85a8cecb11` over
  the build-input paths: run 5963 changed two test files only), so no new build.
- Drivers (`tt-project/t1561/`, copies of task 1540's with names and paths changed): `chain1561.sh` (arms optest,
  head10, flashonhead_15; one broker job each, a next job on exit 7 or a preempt, up to 3 an arm), `run1561.sh`,
  `drive_flash1561.py` (byte copy), `optest1561.sh` (the op test as one job), `blx04-submit.sh` (the harness template).
  All pass `bash -n` and `ttp killscan`.
- Data folder `/home/smarton/fasth3/data/t1561`: `tree-fb85a8cecb11/` (git archive of the land head: conftest.py,
  models, pytest.ini, tests, tt_py_test_utils_common and ttnn/tt_lib/_internal/comparison_funcs.py, which the op test
  file imports; `BUILD` and `COMMIT` name the build and the head), `cases.json` (equal to task 1540's), `jit/`
  (reflink copy of task 1540's kernel cache), `tmp/`, `out/`.
- Input checks (no device), rerun on fb85a8cecb11 at 22:29 EST: `run1561.sh <head> head10 check ...` ok, `run1561.sh <head> flashonhead_15
  check ...` ok, `optest1561.sh <head> check` ok. The op test's check is an import of ttnn from the build and a parse
  of the test file: the file asks the cluster for its type at import (line 1216), so pytest cannot collect it while
  the devices are hidden.
- Not run: the op test on a device (first run is the chain's job 1). Open risk: it opens `mesh_device` (2,4) with
  FABRIC_1D like the file's other tests, the model's driver opens the 4x8 ring; a set-up failure there is exit 6 for
  that arm (the other two arms still run) and needs a fix round. A cold kernel cache on the new build path may end a
  job by its clock (exit 7): the chain then submits the next job of that arm.
- device-lint (`g15blx04`, 600 s) at 21:40 EST: rc 75 for all three commands, "FastH3's blx04 resource is paused".

## Coordinator updates
- 21:02 EST: deliver with `ttp push` from my own land branch (this change's commits only); task 1560 lands beside
  me: rebase between units if ltx-rt moves; the final device run is on the exact landing head.
- 21:07 EST: blx04 pause is on: NO device job until `timeout 50 tt-project/harness/bin/fasth3-box-health blx04`
  passes (expected 22:20 EST, 23:00 EST at the latest). Never stop a job that already runs.
- 21:14 EST: take the op test and the plain cuts of run 5933's list; after the push record
  `ttp task FastH3 superseded 1540 <landed sha>`.
- 21:21 EST: task 1563 is cancelled as replaced by this landing; its finding is the op test.

- 22:15 EST (run 5963): fix review task 1570's finding 1 in its smallest form before the push, CPU work during the
  hold; then back to the wait. The pause ends on sulphur's report that blx04 serves HyperFlow Flash.

## Device plan (state before the first submit)
Three jobs on blx04's broker, each preemptable, 600 s limit, about 25 box-minutes together, one chain
(`tt-project/t1561/chain1561.sh`), all on the exact landing head:
1. op test `test_ring_joint_sdpa_extra_cores` (about 3 min).
2. exact-head check (task 1540's `chain1540h.sh` pattern): Flash 10 s first + last (want 0b9816e082610250) and a
   served 8-step HyperFlow clip (want e3cfdbb1a5528bec), byte-equal to the base head's (about 10 min).
3. one ON 15 s first + last clip, seed 44, byte-equal to job 283's (want 8adfa694a6742f08) (about 10 min).

## Run 6011 (2026-12-09, about 23:20-01:00 EST): blx04 jobs 340 and 348, the chain stopped, the turn rule

State at the start of this run: chain1561 was running on land head b4574fcadc8b (tree copy tree-b4574fcadc8b, build 31b1be538848).

- blx04 job 340 (optest.1, the op test): FAILED, exit 6, at fixture set-up, the test body never ran.
  First error line (log /var/log/tt-device-broker/2026-12-09_042057_340.log line 70):
  `error | Metal | Fabric Router Sync: Timeout after 10000 ms on Device 1. Expected status 0xa2b2c2d2 (LOCAL_HANDSHAKE_COMPLETE) (fabric_firmware_initializer.cpp:215)`,
  then `ERROR at setup of test_ring_joint_sdpa_extra_cores[blackhole-2x4-device_params0]`, `1 error in 22.90s`.
  Cause: the test's `mesh_device` parametrize opened a bare (2, 4) mesh with FABRIC_1D on the Galaxy; links to
  unopened chips never handshake (same as tt-project/t43's job 989). Fix: open the Galaxy's whole mesh ((4, 8)) and let
  `create_ring_joint_sdpa_submesh` take the 1x2 submesh. The broker's health gate did one mesh reset after the job and
  read the box healthy at 04:33:29 UTC.
- blx04 job 348 (head10.1) on b4574fcadc8b: Flash 10 s first + last seed 44 frames_sha256 0b9816e082610250 = the
  base head's (PASS), warm call 15.433 s (author's table 15.22 s). It ended on its clock (exit 7) before the HyperFlow
  clips: "28 s left, the clip needs about 40 s". Rows: /home/smarton/fasth3/data/t1561/out/head10/results.jsonl.
- Chain stopped with `ttp detach --stop chain1561`; queued job 352 (head10.2) taken out with `tt-device-mcp kill 352`
  before it ran. Nothing of task 1561 is in blx04's broker.
- Coordinator update 20:58 PST (move the checks to exabox) was voided by the update of 00:13 EST 12-09: nothing goes
  to exabox, nothing was staged there. New rule: one FastH3 job in blx04's broker at a time; the chain submits only once
  `test -x /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-blx04-turn` passes (device-lint then answers 75
  when it is not our turn; chainlib retries once a minute). Turn order: 1577, 1584, 1586, then 1561, 1574, 1573.
- Order o635 (user msg 4353): after the landing, name sulphur the landed commit as validated for serving with its off
  key (MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES=0) and keep /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt current.
- ltx-rt moved to ba296b215de6 (two models-only commits past 14036f3c9c2f: Flash's rung 109568 for 15 s text, the
  decoder at HiFi4 except on first + last jobs). The land commit is rebuilt on it with the op test's mesh fix.
  The HyperFlow 8-step text clip's old want e3cfdbb1a5528bec predates the decoder commit: see the section below
  for how the head check compares it.
- 00:31 EST: chain1561 started detached (run 6011's folder: chain1561.log, chain1561.rc); it waits at the turn gate (events: tt-project/t1561/chain1561.results). Wake: `ttp detach --check tt-project/state/runs/6011/chain1561.rc`.

## Run 6019 (12-09, about 00:40-01:05 EST): the turn-file gate dropped, chain restarted, landing scripted

- Update of 00:3x EST: `harness/bin/fasth3-blx04-turn` will never exist. The submit check is device-lint's
  `fasth3-blx04-last-resort` (exit 75 unless FASTH3_BLX04_REASON is set, no other owner's job waits on blx04 and no
  other FastH3 job runs or waits there). Exabox takes no FastH3 job tonight. Tasks 1577, 1584 and 1586 retry every
  60 s and go first; this task retries every 5 minutes.
- chain1561.sh: the wait on the turn file is gone, FASTH3_BLX04_REASON is the update's line, a refused submit is
  retried every 300 s, 96 times a job (8 h). The old chain (run 6011, pid 443277) was stopped with
  `ttp detach --stop chain1561`; it had no job in the broker. Restarted 00:45 EST: `ttp detach chain1561` in run 6019
  (pid 1234908; log and rc in tt-project/state/runs/6019/chain1561.{log,rc}). Arms as before: optestb, headf, headh,
  flashonheadb_15 on land head dda3df31bb44. First submit refused in turn (job 361 of task 1584 ran).
- Landing without a model run: `tt-project/t1561/land1561.sh dda3df31bb44... <chain rc>` runs detached in run 6019
  (pid 1392974; land1561.{log,rc}). It waits for the chain's end and lands only on `LAND CHECK PASS` with the land
  worktree clean at dda3df31bb44 and origin/ltx-rt still ba296b215de6: `ttp push --detach`, the landed note, the note
  to sulphur, `ttp task FastH3 superseded 1540`, the o569 receipt, one line appended to LTX-RT-SERVE.txt, and
  /home/smarton/fasth3/data/t1561/final.json (the hand-off; the wait's on_pass_cmd copies it to the result).
  Exit codes: 3 nothing pushed (check failed, or worktree or ltx-rt not what was tested), 4 push ended without
  landing, 5 landed but commit not found, 6 landed but the note to sulphur failed. The landed sha: data/t1561/land1561.sha.
- No gap-table row: fasth3-gap-row counts seconds on the 10 s clip (tt-project/t879), this cut is on the 15 s clip.
- Not done: a yyz2 lane was not READY; if one is, the remaining arms move there under `ttp lock <box>` as its marker says
  (byte checks against blx04 clips count only if the lane's proof clip matched blx04's bytes).

### Exact next step (a wake after land1561 ended non-zero)
1. `tail -20 tt-project/state/runs/6019/land1561.log`; `cat /home/smarton/fasth3/data/t1561/HEADCHECK.txt`.
2. rc 3 with ltx-rt moved: rebase the one commit in worktrees/t1561-land; if a build input or a Flash/HyperFlow path
   moved, re-point chain1561.sh (new tree copy, new labels) and run it again; else `ttp checks --target origin/ltx-rt`,
   then `ttp push --detach` and the post-landing steps of land1561.sh by hand.
3. rc 3 with LAND CHECK FAIL: land nothing; quote the failed job's first error line and last 20 log lines; hand back
   the rows and side-by-side pairs (dense left, arm right).
4. rc 4: `ttp push --result $(cat /home/smarton/fasth3/data/t1561/land1561.marker)`; fix what the check names (a test
   sulphur fixed at a tip holding 908f02e36f72: rebase and rerun, no fix in this commit).
5. rc 5 or 6: finish the notes by hand (land1561.sh's texts).

## Run 6036 (12-09, about 01:06-01:20 EST): the lanes update read, nothing moved

- Update (coordinator, 22:00 PST 12-08): lane markers are yyz2-d26u08 /home/smarton/fasth3-d26u08/READY (preferred),
  yyz2-c21u08 /mnt/raid/smarton/fasth3-c21u08/READY, yyz2-d30u08 /mnt/raid/smarton/fasth3-d30u08/READY. Read at
  01:12 EST: all three folders have their DONE-* files and no READY, so no lane is usable and nothing moved.
  A byte check against blx04 clips counts on a lane only if the lane's proof clip matched blx04's bytes; the three
  jobs left are all such checks, so they stay on blx04 in turn unless a READY lane has that match.
- Op test PASSED on blx04: job 365 (optestb.1) on land head dda3df31bb44, log
  /var/log/tt-device-broker/2026-12-09_055530_365.log: `1 passed in 24.38s`, extra-core rows 10752-14208 PCC 0.99974,
  rows 24960-28416 PCC 0.99974.
- chain1561 (run 6019, pid 1234914) and land1561.sh (run 6019, pid 1392974) still run. headf.1 was refused 3 times
  (a live stream held blx04, then another FastH3 job in the broker); it retries every 5 min. Nothing of this task is
  in blx04's broker between tries.
- Next step unchanged: 'Exact next step' of run 6019 above.

## Run 6040 (12-09, about 01:12-01:25 EST): the 22:10 PST lanes update read, nothing moved

- Update (coordinator, 22:10 PST 12-08): yyz2-d26u08 is out as first lane (its chips wait for a reset by Quad); take
  the first READY among yyz2-d30u08, yyz2-c21u08 and f201. Read by ssh at 01:18 EST: yyz2-d30u08 and yyz2-c21u08 have
  DONE-base/build/check/flash/small/transformer/venv and no READY; f201 has no marker posted yet. No lane is usable.
- chain1561 (pid 1234914) and land1561.sh (pid 1392974), both in run 6019, still run. headf.1 refused 4 times
  (01:12 EST: another FastH3 job in blx04's broker); nothing of this task is in the broker between tries.
- Next step unchanged: 'Exact next step' of run 6019 above.

## Run 6062 (12-09, about 06:50-07:45 EST): head check passed, rebased onto the moved ltx-rt, checks and push started

- chain1561 ended rc 0: /home/smarton/fasth3/data/t1561/HEADCHECK.txt says `HEADCHECK PASS: 0 differ, missing []`,
  `op test: 1 passed in 24.38s`, `LAND CHECK PASS` on head dda3df31bb44 (jobs 365 op test, 373 headf same bytes
  0b9816e082610250 call 15.418 s, 374 headh same bytes e3cfdbb1a5528bec call 7.707 s, 376 flashonheadb_15 same bytes
  8adfa694a6742f08 call 28.022 s with host load 44-55; sdpa rows [14208, True, False, 256, 512]).
- land1561.sh of run 6019 ended rc 3: ltx-rt had moved ba296b215de6 -> deb2f7ef46dd. Rebased the one commit in
  tt-project/worktrees/t1561-land: new head 402925332dff7df1212433832ae6a353017454ff. `git patch-id --stable` equal to
  dda3df31bb44's; `git diff dda3df31bb44 402925332dff` equals the ltx-rt move itself (one docstring line in policy.py
  and test_policy_minimax_h3.py). No build input and no Flash or HyperFlow path moved: the device head check was not
  run again.
- Ponytail lane (opus) on 402925332dff: pass, notes only (run 6062's ponytail.json). 193 added lines against ltx-rt.
- land1561.sh now takes `<sha to push> <chain rc file> [<tested sha> [<ltx-rt tip>]]`, names the tested head in its
  texts, cancels the push (exit 7) when it fell back from a spill host and waits over 3 min at blx04's load gate.
- First start (detached land1561) ended rc 4 at once: ttp push wants `ttp checks` passed on the head in the land
  worktree. Nothing was pushed.
- Started 07:40 EST: detached `land1561b` = tt-project/t1561/checks-then-land.sh (ttp checks --target origin/ltx-rt in
  the land worktree, log tt-project/state/runs/6062/checks1561.log, then land1561.sh). Log and rc:
  tt-project/state/runs/6062/land1561b.{log,rc}.

### Exact next step (run 6062)

Wake when `ttp detach --check tt-project/state/runs/6062/land1561b.rc` passes.
- rc 0: landed and posted; /home/smarton/fasth3/data/t1561/final.json is the hand-off (the wait's on_pass_cmd copies it).
- rc 2: ttp checks failed on 402925332dff: read checks1561.log; a failure that also fails on origin/ltx-rt is not ours.
- rc 3 with `ltx-rt moved`: rebase the one commit again, compare `git diff <old head> <new head>` with the ltx-rt move;
  rerun the chain only if a build input or a Flash/HyperFlow path moved; then start checks-then-land.sh with the new
  head as arg 1, dda3df31bb44 as arg 3 and the new tip as arg 4.
- rc 4: `ttp push --result $(cat /home/smarton/fasth3/data/t1561/land1561.marker)`. rc 7: start it again once
  `tt-project/harness/bin/fasth3-checks-spill-pre <host>` passes. rc 5 or 6: finish the notes by hand.

## Run 6078 (02:11-02:30 EST 12-09): the hand-off sent back by the new-test check

The commit is on ltx-rt as a29b7b89691c78f625dd18c3b71074ef6ae9e077 (pushed 02:11 EST 12-09, parent 6922546cce57).
land1561.sh made the landed note, the note to sulphur, the supersede of task 1540 and the o569 receipt. The
coordinator's update of 02:16 EST: the chat line, the serve name and a note to sulphur on the C++ rebuild are done.

New tests on the base (what the check asked for). Worktree at base 6922546cce57 with the two test files of
a29b7b89691c on top (removed again), build f1d42f712847 (the base's key):

    TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools LD_LIBRARY_PATH=$B/build_Release/lib TTP_NO_DEVICE=1 \
      tt-project/harness/bin/fasth3-cpu timeout 250 /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest \
      --rootdir=. --confcutdir=. -p no:cacheprovider -q models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py \
      -k "test_only_a_floor_rung_takes_the_sdpa_chunk_pair_measured_there or test_every_floor_rung_sdpa_chunk_pair_sits_at_a_flash_floor_rung"

- base 6922546cce57: `6 failed, 33 deselected in 1.66s`; first error `AttributeError: module
  'models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3' has no attribute
  'FLOOR_RUNG_SDPA_EXTRA_CORES_FLAG'` (test_flash_minimax_h3.py:482).
- landed a29b7b89691c (worktree t1561-land, build 31b1be538848 of the tested head, same C++): `6 passed, 33 deselected
  in 1.53s`.
- test_ring_joint_sdpa_extra_cores (device) was not run on the base: no device job was submitted for it. By reading it
  would pass there: no line of ring_joint_sdpa* on the base reads sub_core_grids, so the op runs Q 256 / K 512 on 110
  cores and the PCC rows still match torch. It is the correctness test of the new path (rows the two extra cores
  compute, PCC >= 0.999; review task 1570's model of a missing K chunk reads 0.9964 there).

De-slop (`ttp slop`): the landed commit alone adds nothing the scan counts. Every finding of the branch scan is in the
drivers under tt-project/t1561/, which are off the push branch and stay as they ran (the record of jobs 365-376):
blx04-submit.sh is the harness template copied with only the names changed, its comments are the template's;
chain1561.sh and drive_flash1561.py name the tasks and jobs whose rows they compare against; the duplicate names
(_run, fail, get, load, now, say, state) are short helpers of one-shot scripts that share only a name with other files.

Gap table: fasth3-gap-row takes only its 10 row keys (seconds on the 10 s 10Eros-Max clip); none is this cut, which
saves nothing on that clip. No row recorded; recording under another key would overwrite that task's row.
