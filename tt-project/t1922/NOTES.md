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
State at 17:20 PST 12-14 (run 7562):
- Sent: broker job 405 on yyz2-d30u08, tag ps-f6-x483329, 17:13 PST, by the detached chain `t1922-chainb`
  (log and .rc in tt-project/state/runs/7562/; launched with `--step none`: the first wrapper `t1922-chain` waited on
  blx04's occupancy and was stopped by me before it sent anything). Machine ledger entry #10698 (files on the box).
- Sums lists job1922.sha256 and box.sha256, and the rows script rows1922.py, are in this folder.
- Order o945 (17:15 PST) is task 1925's: nothing of it is mine.
Left:
1. Chain ended (`CHAIN DONE rc=0` at the end of t1922-chainb.log): look at broker/ps-f6-x483329.rec (RC line) and
   .sends (more than one send is said in the rows). A failed job: its last 20 log lines and first error line first.
2. `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t1922/rows1922.py`
   -> /home/smarton/fasth3/data/t1918/t1922/rows.md, rows.json, look-all.png; open look-all.png and the dense-*.png
   strips of the three new clips; class each by RULE.txt as it is written (never rewrite it).
3. Notes: `FIRST:` and `ROWS flash start-picture split:` (each under 900 characters, PST), the rows as replies to
   e507442db34a726d (ltx-rt-mac), 3c9a6a880bf53886 and 95a5310762c5ba02 (serving; with the steps at 18 / 22 / 26 and
   frame 0 against 22 and 40), each ending `[Authored by AI]`.
4. result.json in the run folder of the run that finishes: message (the look, rows, reading), cells plain-s42,
   plain-s43, ref-novoice-s43, no_push, ledger #10698. Not finished: `waiting`, wake_tier standard, retry_when
   `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7562/t1922-chainb.rc`.
