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

## First real spilled run (read 20:16)
- `state/runs/5900/checks.log`: task 1552's `ttp checks` of head 04caa0944506 (the push test scripts, before its
  push), on yyz2-c31u02 behind the wrapper, nice 19, 2 test workers, 20:09:42 to 20:12:17, rc 0.
  - ltx-unit-tests.sh: 198 passed, 1 failed, 2 skipped (66.6 s with the rerun, exit 1). The failure is
    test_ltx_encoder_trace_control.py::EncoderTraceTests::test_pipeline_captures_encoder_after_dit_and_gemma; ttp
    reran it on the base 84df873aec96 on the same host, it failed the same way: pre-existing, not blocking.
  - ltx-ref-tests.sh: 126 passed (30.9 s, exit 0). h3-host-tests.sh: 805 passed, 3 skipped (37.9 s, exit 0).
  - Total 1,129 passed, 1 failed, 5 skipped: the dry run's counts. ttp's verdict: "4 check(s) passed ... LANDING ONLY".
  - push-branch-code-only.sh ran on blx04 (it names a local path). No send-back or refusal line.
- Box after the run (read-only ssh, 20:16): no /tmp/ttp-check.* left, stage there, no process of ours.
- Found: each run's copy of the commit is in /tmp/ttp-check.* on the box (ttp's own, removed at the end) and the
  mirror is in ~/.tt-project/check-mirrors: not under /mnt/raid/smarton/. Quad told by a second note
  (bb5c5fb1fc156e09, queued 20:17, 491 characters, sha256 be1047d03741). The coordinator decides whether its
  CPU-only decision accepts that.
- Harness commit 586cf94f: the worker rule on a parked push or checks run (prompts/worker.md) named yyz2-d26u02 as the
  host to probe; it now names the host the setting names.

## Left for follow-ups
- prompts/worker.md line 463 (scoring route list) and 21 memory lines still name yyz2-d26u02.
- `bin/fasth3-checks-seed-mirror` defaults to yyz2-d26u02 (it answers 75 for a withdrawn box, so harmless).
- Set `checks.spill_beside_device` back when the CPU-only decision ends (2026-12-15), the box goes to repair or Quad
  says stop.
