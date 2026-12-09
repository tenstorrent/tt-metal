# Task 1561: land the Flash 15 s first + last extra SDPA cores (112 at Q 256)

Run 5932 (dispatched 2026-12-08 20:55 EST). Branch `ttp/t1561-land-the-flash-15-s-first-last-extra-sdp`.

## Done
- 31b1be538848: cherry-pick of 16490d010193 (task 1540) onto origin/ltx-rt 7a06b31c9dfe.
- ec6730b04737: the op test `models/tt_dit/tests/unit/test_ring_joint_attention.py::test_ring_joint_sdpa_extra_cores`
  (the spec named tests/nightly/blackhole/sdpa/test_ring_joint_sdpa.py; `test_ring_joint_sdpa_shapes` lives in the
  tt_dit file). Q 256 / K 512, 1x2 ring, 56 heads x 14 Q chunks = 784 on 110 + 2 cores, PCC 0.999 against torch.
  Needs a device: not run yet.
- VBench rows (step 3): `tt-project/t1561/vb-rows.txt`. Job 283's ON clips are byte-equal (cmp) to task 1510's
  flashq256_15 and job 277's OFF clips to task 1510's flashq192_15, seeds 44 / 42 / 43, so task 1510's rows
  (`/home/smarton/fasth3/data/t1510/vb/`) are reused; nothing was scored. 3-seed means ON / OFF (diff; spread):
  subject 0.97345 / 0.97353 (-0.00009; 0.00056), background 0.98206 / 0.98243 (-0.00037; 0.00057),
  imaging 0.78708 / 0.78712 (-0.00004; 0.00077): three tolerated misses inside the spread; motion smoothness
  0.99529 / 0.99519 and dynamic degree equal hold. Spread = task 1488's |LD15 - OFF15| (its NOTES.md, run 5616; its
  clips and logs are gone; it has no spread for motion smoothness or dynamic degree, which hold anyway).
  Verdict of the VBench part of the land rule: holds.
- Build: detached `build1561` (`fasth3-build --tree 31b1be538848`), rc file
  `/home/smarton/fasth3/tt-metal/tt-project/state/runs/5932/build1561.rc`.

## Coordinator updates
- 21:02 EST: deliver with `ttp push` from my own land branch (this change's commits only); task 1560 lands beside
  me: rebase between units if ltx-rt moves; the final device run is on the exact landing head.
- 21:07 EST: blx04 pause is on: NO device job until `timeout 50 tt-project/harness/bin/fasth3-box-health blx04`
  passes (expected 22:20 EST, 23:00 EST at the latest). Never stop a job that already runs.

## Device plan (state before the first submit)
Three jobs on blx04's broker, each preemptable, 600 s limit, about 25 box-minutes together:
1. op test `test_ring_joint_sdpa_extra_cores` (about 3 min).
2. exact-head check (task 1540's `chain1540h.sh` pattern): Flash 10 s first + last and a served 8-step HyperFlow
   clip, byte-equal to the base head's (about 10 min).
3. one ON 15 s first + last clip, seed 44, byte-equal to job 283's (sha256 d7af4d0f22460e60...) (about 10 min).

## Exact next step
Build done -> CPU tests + `ttp checks --target origin/ltx-rt` + ponytail lane on the head. Then wait for the pause
to lift, run the three jobs on the exact landing head (rebase first if origin/ltx-rt moved), land with `ttp push`
from a `-land` branch, `ttp note "landed: ..."`, note to sulphur, `fasth3-gap-row`.
