# Task 1619 notes (worker runs; newest state first)

## State at 03:05 EST 12-09 (run 6105)
- Done: step 1 and 1b on paper: `tt-project/t1619/LAYOUT.md`. A layout fits: R1 (one Float32 running out slot, B aliased to A;
  Float32 running sum + bf16 chunk sum; double Q buffer kept) ends at 1,468,480 B, 25,536 B under the pipeline's L1 buffers at
  1,494,016 B, 81,920 B freed against task 1511's layout. Relay: not shown to pass 0.3 s a 10 s clip with the rescale; decided by
  the rescale's measured 10 s row.
- No code yet, no device job, no rule file yet.
- Next: step 2, the build from origin/ltx-rt (b3c81d4fdda5):
  1. read sdpa_streaming_common.hpp, sparse_ring_streaming.hpp 609-627 / 714-764 / 877-887 (the lazy rule to share),
     sdpa_config.hpp, transformer_nanobind.cpp, the factory CB section 2586-2664, tests/nightly/blackhole/sdpa/test_ring_joint_sdpa.py;
     task 1511's diffs are in tmp/k1511.diff (kernel) and tmp/o1511.diff (rest), untracked.
  2. implement: shared helper (finding 1), switch `lazy_rescale` default false, layout R1, in-place reject, host refusals
     (finding 3), unit test as a parameter of the nightly test (finding 4, 5), no model name (6), under 400 added lines (7).
  3. build through tt-project/harness/bin/fasth3-build (detached), unit test on a READY lane, switch off byte-equal.
  4. write /home/smarton/fasth3/private/flash/RULE-add-1619.txt + .sha256 BEFORE any clip is opened.
  5. device A/B: fl15 then fl10 (both arms in one job, <= 570 s, a READY lane under its ttp lock; job1588.sh pattern).
- Obligation o639: progress with evidence every 2 h (`ttp obligation progress o639 "<evidence>"`), receipt when delivered.
