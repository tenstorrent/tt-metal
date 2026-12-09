# Task 1555 notes (checks overflow on yyz2-c31u02)

Times are EST (America/Toronto), 2026-12-08.

## Done
- Harness commit 0078f4fc: `bin/fasth3-checks-spill-ran` and `bin/fasth3-checks-spill-ready` read the hosts from
  `delivery.checks_spill_hosts` (strings or `{"host": ...}` tables); `bin/fasth3-checks-stage` makes `<stage>/seed.git`
  itself (bare single-branch clone of ltx-rt from public GitHub, kept when there, no half clone left).
  Tests: `bin/tests/test_fasth3_checks_spill.py`, 15 passed.
- Stage's git-seed command run on yyz2-c31u02 with seed.git kept: `GIT_SEED_OK 84df873aec96`, rc 0.
- 20:07: no run had spilled yet. Cause: ttp's own device check refused the box because Quad's soak holds
  /dev/tenstorrent/0 (state/runs/5897/checks.log, 19:47). Reported as a missing entry; the coordinator set
  `checks.spill_beside_device` to ["yyz2-c31u02"] at about 20:10.
- Note to Quad sent 20:11 (queued as number 12 in the outbox; id d376697ebf9feca3, 600 characters,
  sha256 46646a7b73b7): push checks may run on yyz2-c31u02 beside its soak until 2026-12-15 or the repair; one line
  from Quad stops it and FastH3 sets `checks.spill_beside_device` back.

## First real spilled run
- `fasth3-checks-spill-ran --since 1796776860` at 20:11: rc 0, names `state/runs/5900/checks.log` (task 1552's
  `ttp checks` of head 04caa0944506, started 20:09:42, on yyz2-c31u02 behind the wrapper, 2 test workers).
  Still running at 20:12 (`checks.running` there).

## Next step
- When `state/runs/5900/checks.running` is gone: read the summary lines of that checks.log (per check command: host,
  passed/failed counts, time, exit) and report them. A send-back or host failure: quote first error line and last 20
  lines, fix the stage.
- Then write result.json (cells: readers-follow-setting, stage-seed, quad-note, first-real-run when read).
- Follow-ups: `bin/fasth3-checks-seed-mirror` still defaults to withdrawn yyz2-d26u02; set
  `checks.spill_beside_device` back when the CPU-only decision ends (2026-12-15), the box goes to repair or Quad says stop.
