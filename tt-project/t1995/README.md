# Task 1995 kit and rows (saved by task 2005)

Source: /home/smarton/fasth3/data/t1995 (ledger entry 11153 removes it on 2026-12-23, so this folder is the save).
Files: drive1995.py (decode-only driver), run1995.sh, chain1995.sh, job-s1-1.spec, env1995.yaml, rows.jsonl (job 158, blx04).

## Result of task 1995 (job 158, ErosMax two-pass 10 s 1344x768 decode, seed 44, tree 43af2ee2c2d5, build 91b739f8f40b)
- Decode wall 1.208 s (stream 3+1) and 1.201 s (web 8+3). The decode is chip-bound.
- Eager dispatch (the "device" bucket) is about 0.55 s; readback_join (the wait for the chip) is 0.50-0.53 s.
- Profiler on: about 0.07 s added; profiled chip time about 1.12 s.
- Host work: first host prep about 0.01 s, blend 0.012 s, tail 0.017 s.

## Corrections to the earlier notes
1. The buckets sum to the wall within 0.017 s on the web clip (1.184 against 1.201 s), not 0.013 s.
2. The host part the chip waits for at the start is about 0.01 s. The 0.06 s is the first dispatch, during which the chip already runs.
3. The job ran at 1-minute host load 43-65 (rows.jsonl load row: 42.9), not on a quiet host.

## Box hours
Job 158 is booked twice in the box hours of 2026-12-16: 785 s by the chain and 140 s by hand. The box-hours file is not edited by hand; count it once (the 785 s chain booking covers the job).
