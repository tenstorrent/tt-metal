# Task 1561: land the Flash 15 s first + last extra SDPA cores (112 at Q 256)

Run 5932 (dispatched 2026-12-08 20:55 EST). Branch `ttp/t1561-land-the-flash-15-s-first-last-extra-sdp`.

## State (2026-12-08 21:35 EST)
- Base: origin/ltx-rt 5c9369c8e26e9336455b4efd386c9a94b9c79a93.
- Code head (the one commit to land): f23fef0f86230991b13399569995653082f1d62b = task 1540's 16490d010193 picked
  onto the base, the review cuts and the op test. 185 lines added, 33 deleted. Notes and drivers sit on top of it
  and stay off the land branch.
- Op test: `models/tt_dit/tests/unit/test_ring_joint_attention.py::test_ring_joint_sdpa_extra_cores` (the spec
  named tests/nightly/blackhole/sdpa/test_ring_joint_sdpa.py; `run_ring_joint_sdpa` and `test_ring_joint_sdpa_shapes`
  live in the tt_dit file). The model's own split: 1x2 ring, 14 heads, 2 x 14208 rows, Q 256 / K 512, 784 Q chunks on
  110 + 2 cores, PCC 0.999 against torch. Needs a device: not run yet.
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
- Ponytail lane: pass on f23fef0f8623 against 5c9369c8e26e, no findings (`$TTP_RUN_DIR/ponytail.json`). Its one
  note on the first pass (the op-test shape) was taken.
- `ttp checks --target origin/ltx-rt`: passed on 18e4b002cdb0 (the head before the test-shape amend); run again on
  the current head.
- Build: detached `build1561` (`fasth3-build --tree 31b1be538848`): dir `/home/smarton/fasth3/data/builds/31b1be538848`,
  log `/home/smarton/fasth3/data/builds/31b1be538848.log`, rc file `$TTP_RUN_DIR/build1561.rc`. Its build inputs are
  equal to f23fef0f8623's (`git diff --quiet 31b1be538848 f23fef0f8623` over the build-input paths).

## Coordinator updates
- 21:02 EST: deliver with `ttp push` from my own land branch (this change's commits only); task 1560 lands beside
  me: rebase between units if ltx-rt moves; the final device run is on the exact landing head.
- 21:07 EST: blx04 pause is on: NO device job until `timeout 50 tt-project/harness/bin/fasth3-box-health blx04`
  passes (expected 22:20 EST, 23:00 EST at the latest). Never stop a job that already runs.
- 21:14 EST: take the op test and the plain cuts of run 5933's list; after the push record
  `ttp task FastH3 superseded 1540 <landed sha>`.
- 21:21 EST: task 1563 is cancelled as replaced by this landing; its finding is the op test.

## Device plan (state before the first submit)
Three jobs on blx04's broker, each preemptable, 600 s limit, about 25 box-minutes together, one chain
(`tt-project/t1561/chain1561.sh`), all on the exact landing head:
1. op test `test_ring_joint_sdpa_extra_cores` (about 3 min).
2. exact-head check (task 1540's `chain1540h.sh` pattern): Flash 10 s first + last (want 0b9816e082610250) and a
   served 8-step HyperFlow clip (want e3cfdbb1a5528bec), byte-equal to the base head's (about 10 min).
3. one ON 15 s first + last clip, seed 44, byte-equal to job 283's (want 8adfa694a6742f08) (about 10 min).

## Exact next step
1. Build done (`$TTP_RUN_DIR/build1561.rc` is 0) -> CPU test `test_flash_minimax_h3.py` and a collect of the op test
   with this worktree against the build.
2. Pause lifted and origin/ltx-rt still 5c9369c8e26e (else rebase, new build if a build input moved) ->
   `ttp detach chain1561 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1561/chain1561.sh`.
3. All three hold (`/home/smarton/fasth3/data/t1561/HEADCHECK.txt` says PASS) -> land branch
   `ttp/t1561-land-the-flash-15-s-first-last-extra-sdp-land` at f23fef0f8623, `ttp push --detach`,
   `ttp note "landed: <sha> ..."`, note to sulphur with the flicker row, `fasth3-gap-row`,
   `ttp task FastH3 superseded 1540 <sha>`, `ttp obligation receipt o569`. Else land nothing: rows and pairs.
