# Task #1071: prompt-encode reuse (MINIMAX_H3_PROMPT_REUSE)

State at 2026-11-30 19:54 PST (run 3882).

- Premise holds: sulphur's reference stream client sends the same prompt and first/last pictures for every clip of a
  stream (`/home/smarton/sulphur/ltx-server` at d181c3f42: `tools/stream_live_client.py:213` and `:232`,
  `tools/stream_rtf.py:555-559`, `tools/ltx_cases.py:205-219`, `ltx_server/h3.py:1269-1326`). What the streams on
  f302 send was asked of sulphur in note f058ed39a429a5c5 (delivered, no answer read yet).
- Built and CPU-tested here: a798f72908fa on branch `ttp/t1071-ltx-rt-reuse-the-prompt-encoding-when-an`
  (base 4366b7002057; 194 added lines). The 4 new tests in `test_policy_minimax_h3.py` pass on it and fail on the
  base; the six-file H3 host suite passes (294 passed, 1 skipped).
- Duplicate: the same follow-up of task #1067 is folded into task #1070's spec. Task #1070 built it first
  (9e567e88e474), and its blx04 job 793 covers this task's device cells (rule: `tt-project/t1070/RULE-reuse.txt`).
  This task therefore ran no device job and landed nothing. Coordinator told by a high notify at 19:51 PST;
  upstream note 83475961444890a1.
- Fact relayed for task #1070: on 9e567e88e474 the push-check suite fails 3 tests
  (`test_decode_order_minimax_h3.py::test_a_base_10_s_text_request_hands_its_step_cache_default_only_to_a_whole_schedule`,
  AttributeError `_prompt_reuse`; log `tt-project/state/runs/3882/out/clip-5.log`), and its new test file
  `test_prompt_reuse_minimax_h3.py` is not one of the six files `harness/checks/h3-host-tests.sh` runs.
  a798f72908fa has the fix for that test.

## Next step (the wake after `tt-project/t1071/wait-reuse.sh` passes)

1. `bash tt-project/t1071/wait-reuse.sh` says which way the wait ended.
2. The reuse is on ltx-rt: read `ttp task FastH3 show 1070` and its run's result.json for the commit, job 793's
   timing lines (text encode on a hit against a miss at 10 s and 4 s), the identical-output result and its note to
   sulphur. Report them in this task's result.json `message`, then
   `ttp obligation receipt o350 "<the commit on ltx-rt and job 793's numbers>"`. Hand off done, outcome shelved
   (a798f72908fa not landed: a duplicate of the landed change).
3. Task #1070 ended without it: ask for standard tier. If job 793 passed its cells, a798f72908fa is the candidate:
   one blx04 job for it from `tt-project/t1070/` scripts (prep1070.sh, run1070.sh, spec-reuse.txt,
   drive_t1070_reuse.py), then slop, ponytail review, `ttp checks --target origin/ltx-rt`, `ttp push --detach`.
