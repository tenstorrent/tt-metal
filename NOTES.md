# Task 2022: review of ltx-rt commits after serve line 4f60c90b109a (notes, 16:57 PST 12-16)

Review only, no push. Tip of origin/ltx-rt at 16:51 PST: 525bece48c3f.

## First pair (task 1991): b583dde65f83, 02218692c3c6
- Diffs hold only what the subjects say. Mutations on the scratch copy (/home/smarton/fasth3/data/t2022/mut, CPU):
  fl15 entry removed -> tip's and b583's tests fail; seconds -> None, sampler -> euler fail; start-frame 8 + 3 entry
  at 4/8/15 s added -> tip's test fails (b583's passes: what 02218692c3c6 adds).
- Serving keys (ltx-server h3.py at 55468190a60, read only): one served job matches the entry (ErosMax v1t, 1344x768,
  15 s, 8 + 3 lcm, both pictures), no other.
- Checks: push record state/pushes/t1991-20261217-001638-3088505 (993 passed, 3 skipped); my run 4 of 4 passed.
- Rows of tasks 1971 and 1991 for fl15 found, switch by env, bars written first. One miss by the letter: head shift
  frames 1-8 seed 42, +0.10 against 0.09 (landed under message 3135's rule, numbers told).
- Findings, none blocking: comment in policy.py leaves out that miss; one 131-char comment line; 3 lines reflow churn.
  Test gap (three entries no negative case pins) is owned by a new test-only task (coordinator, 16:48 PST).
- Device proof on yyz2-c21u08 (broker): job 341 (q1) refused by my own 202 GiB line, nothing opened; job 343 (q2, r3:
  fl15 seed 42, unset against =0) ended RC 0 in 259 s at 16:55 PST. Rows: data/t2022/out/lane-r3, judge-lane.txt.
- Second job r4 (unset against =1, same bytes; coordinator's three-way read): lane2022b.sh, drive2022b.py,
  lanechain2022b.sh here; judge2022b.py to write; send as detach t2022-lane3 after 343.

## Second pair (task 2003): 191d04a6c5d2, 525bece48c3f
- Flash pipeline file byte-identical to head 268c7fc2ac4e (blx04 broker job 230): no device job of mine.
- Mutations (data/t2022/mut2-all.sh): pad removed, off key dead, key inverted -> test fails each; 191d04a6c5d2's test
  fails with the off key set in the environment, 525bece48c3f's passes (what the second commit adds).
- Sound by own quality (order 6901): words 11 of 11 with the pad against 0 of 11; 88 against 58 full-scale samples
  and -12.4 LUFS are not from the fix (open with task 2003).
- Left: checks record state/pushes/t2003-20261217-002856-3915854, cuts, verdict line.

## Next
1. Read judge-lane.txt; send r4; `ttp note` verdict 1 ('serve line may move to 02218692c3c6...: yes|no').
2. Pair 2 checks + verdict note ('serve line may move to 525bece48c3f...').
3. Re-fetch tip; remove t2022 + tree-02218692c3c6 from the box, close ledger 11226; result.json.
