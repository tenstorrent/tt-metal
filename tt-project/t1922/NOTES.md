# Task 1922 notes (run 7562)

Flash on ex1: the plain start-picture kind against the reference kind, one broker job on yyz2-d30u08. No push.

## Done
- Step 0: no cell of this task is on record; all three are rendered.
- RULE.txt: the reading rule, committed (06890f082c5b) before any job was sent. Never rewritten.
- Kit: drive1922.py (the driver, from t1919/drive1919.py; T1922_TASK picks the kind: t2va = plain start picture with
  `image=`, ref2va = reference kind with the start picture as anchor "first"; the noise hook is unchanged),
  box/job1922.sh (two processes in one broker job: t2va for plain-s42 and plain-s43, then ref2va for ref-novoice-s43),
  stage1922.sh (copies the kit to the box, sums list), chain1922.sh (lint, one send, probe, collect, fetch, dense reader).
- Coordinator update 7561.10 (17:03 PST 12-14): add to the rows the frame steps at 18, 22 and 26 and frame 0 against
  frames 22 and 40, and send the rows to serving's thread 95a5310762c5ba02 too.

## Where things are
- Box: /mnt/raid/smarton/fasth3-d30u08/t1918 (bin/drive1922.py, bin/job1922.sh, job1922.sha256, out/ps-f6-x483329/).
- blx04: clips /home/smarton/fasth3/data/t1918/out/ps-f6-x483329/, reads /home/smarton/fasth3/data/t1918/t1922/.
- Chain state: tt-project/t1922/broker/ (ps-f6-x483329.job, .rec, .probe, .sends).
- Expected start-noise hashes (job 368): seed 42 video 86f4a49fd5b0211e64e8, seed 43 video bf2f6280ec4b79603aa1.

## Next step
See the last section of this file (kept up to date).
