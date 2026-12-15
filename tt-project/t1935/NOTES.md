# Task 1935: drop yyz2-d30u08 and yyz2-d35u02 (state, 10:28 PST 12-15)

Never connect to either box (no ssh, scp, rsync, ping, no known_hosts edit). Change only FastH3's own things.

Done:
- Ledger: 134 FastH3 entries closed without running an undo (117 on yyz2-d30u08, 17 on yyz2-d35u02).
  Left open, not ours: sulphur's 2 on yyz2-d30u08 and 33 on yyz2-d35u02. Snapshots from before the closes:
  /tmp/led1935-yyz2-d30u08.json, /tmp/led1935-yyz2-d35u02.json (source for LOST-BOXES.md).
- Harness commit 87e88d69: lane lines, the two health schedules, lint/kit/lane-health/box-wait refusals,
  both boxes on bin/fasth3-boxes-withdrawn.txt, off the scoring host list and the CPU-only list, tests.

Left:
1. prompts/coordinator.md (about lines 798-806) and prompts/worker.md (about 313, 333): rewrite inside ttp:local blocks.
2. Skim bin/fasth3-box-health, templates/chain/chainlib.sh, templates/blx04-submit.sh, broker-box test scripts.
3. Settings: `ttp config FastH3 resources_tasks.yyz2-d30u08 ''`, same for yyz2-d35u02,
   `delivery.checks_spill_hosts` without yyz2-d30u08. project.json has another edit not mine (machines.allowed).
4. `ttp checks --purpose harness`, commit.
5. LOST-BOXES.md here, tp-commit.
6. Reply to tt-buddy's note: `ttp note --reply 39a96c8a46c6b85c '<text>'` (under 600 characters).
7. Upstream follow-up: task_update with resources + spec refused (coordinator.py ~3784-3941, db.py ~1639).
8. Process list (read only), `ttp obligation receipt o947`, result.json with `message` and `no_push`.
Process seen at 10:15 PST: pid 1210752, task 1895's watcher calib1895a.sh (theirs to stop).

## State at 10:55 PST 12-15
- Harness commits: 87e88d69 (lists, scripts, schedules, tests), 41bf21cd (prompts name both boxes only as not ours).
- Settings: the coordinator removed resources_tasks.yyz2-d30u08 and resources_tasks.yyz2-d35u02 (10:41 PST) and set
  delivery.checks_spill_hosts to ["yyz2-c31u02"]; a worker may not change them. The account's checks.no_spill_hosts
  still names both boxes: it is a ban list of the account, it stays.
- Ledger: 117 + 17 FastH3 entries ended without their undos. LOST-BOXES.md (this folder) is the record of what was lost.
- tt-project/exabox/STAGED.md: the two spots that named the boxes now say not ours.
- Left: `ttp checks --purpose harness` (detached as checks1935b; not run by 11:15 PST = named as not run), the reply to
  tt-buddy's note 39a96c8a46c6b85c, the hand-off.
