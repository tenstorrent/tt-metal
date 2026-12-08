# task 1457: re-review of the Flash land head (state, 2026-12-07 22:40 PST)

Head reviewed: ddc859a8060ce242068819d82414155ab47a401f (branch t1463-land; clean checkout in
tt-project/worktrees/t1456-land, branch ttp/t1456-flash-land). 879 added lines, 5 commits on origin/ltx-rt 9ef37adb150f.

Done
- Lean lane on the exact head: pass, two notes (tt-project/state/runs/5489/ponytail.json).
- Whole diff read (state/runs/5489/pony/change.diff). The five findings of review 1455 are addressed; no blocking
  correctness problem found.
- 5335e68f5e7e..ddc859a8060c touches only release() (+4) and the CPU test file (+35): W2 of blx04 job 767 stands by state.
- Swap rows on the exact head: blx04 job 984 (task 1463's hand-off, state/runs/5482/result.json).

Open
- `ttp checks --detach --target origin/ltx-rt` of run 5489 (pid in state/runs/5489/checks.pid) waits on the host load guard.
- Device test case test_flash_end_to_end[blackhole-4x8-fl2va-6fwd-10s]: task 1484, blx04 job 992 (out
  /home/smarton/fasth3/data/t1463/out/e2e4e/e2e.json), at most one more job (e2e5e). A second cut while compiling is told
  with the push; the swap clips on the exact head then stand as its device test.
- Do tests that set pipeline.transformer_config by hand (test_lowres_steps 129, 355, 865; test_decode_order 137, 184)
  still pass with the config re-read in _build_transformer? Focused CPU run on build /home/smarton/fasth3/data/builds/1544d8031e07.
- GitHub ssh was down at 22:30 PST (publickey); ttp push needs it.

Next
1. Settle the transformer_config question. 2. Read checks and the device row. 3. Pass: `ttp push --detach` in
tt-project/worktrees/t1456-land, then the landed note and one note to sulphur. Else hand off waiting.

Follow-ups to list: (a) Flash still builds and uploads an unused device time_embedder (transformer_minimax_h3.py ~379),
own device run; (b) cuts: share _TIME_EMBEDDER_KEYS and the prefixes with Turbo, drop the ref2va dead code and the
single-valued parametrizes of the device test, the stub in the release test, state left by a failed second adopt;
(c) a narrower warm-up for the device case; (d) W2 on the exact head only if wanted.
