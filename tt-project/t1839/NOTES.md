# Task 1839 notes (Flash 4-step two-thirds first forward: fair text brightness read, swim or motion per miss)

Started 21:01 PST 2026-12-13, run 7189. no_push: measure and notes only.

## State
- 21:06 PST: rule file RULE-fair.txt written and committed before any clip.
- Next: kit for yyz2-c21u08 (chain1839.sh, job1839.sh, drive1839.py from task 1815's kit), tree = ltx-rt tip
  721c4cfd08d2 + endpoint fix e22a55b68f4d (local, never pushed; task 1815's arm ran with it), lane build
  a29b7b89691c. One job: st1, seeds 42-49, blocks twin / arm (-r) / 6-step dense, 570 s body.
- Then: Console LightX2V st1 clips (records first), reads on the box's CPUs, crop pairs, rows, tables.

## Findings so far
- ltx-rt tip 721c4cfd08d2 does not hold the endpoint fix e22a55b68f4d that task 1815's arm ran with
  (tree 5d358a126b6f = 46dfa072d6a5 + e22a55b68f4d). Without it the low-res forward is asked for r=1.0.
