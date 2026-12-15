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

## Result (run 7562, 17:27 PST 12-14)
Broker job 405 on yyz2-d30u08 (tag ps-f6-x483329, one send, rc 0), three clips written and fetched; rows in
/home/smarton/fasth3/data/t1918/t1922/rows.md and rows.json, sheet look-all.png, strips dense-*.png.
All three clips: noise hook on, video and first-picture noise hashes equal to the reference kind's at the same seed.
Class by the look, RULE.txt as written:
- plain-s42: PUSH-IN, frames 4-45 (frame 0 against 22/40/80/120: 72.0/70.7/69.3/68.9; peak 31.4 at 30).
- plain-s43: CUT, hard, at frame 37, to a close-up of the mascot (8.1/76.3/78.0/78.9; peak 78.7 at 37).
- ref-novoice-s43: CUT, a dissolve over frames 35-46, to a medium shot of mascot and car (7.4/37.2/66.5/66.7; peak 8.4 at 46).
Reading: rule a (both plain clips leave): leaving the wide shot does not need the reference kind. Rule d: at seed 43
the class (CUT) does not need the voice. Rule e: seed 42 both kinds PUSH-IN (plain earlier and faster), seed 43 both CUT.
Limit found in the logs: with MINIMAX_H3_PROMPT_KEYFRAMES=1 the plain kind also encodes the start picture in the
prompt (1289 presentation tokens, 1008 vision, "1 keyframe(s)"); the plain kind without that key was not run.
Notes sent: FIRST, ROWS, replies ebd44cca78751474 (ltx-rt-mac), 0e8768b4ca884716 and 51193e7a39fffd8a (serving); texts in notes/.
Quiet hold checked (17:25 PST, the box's quiet/pause.log): job 405 stopped the two CPU renders of task 1895 (pids
123752, 123853) at 17:16:58 PST and its trap continued them at 17:19:38 PST (160 s). They are stopped again since
17:21:43 PST by task 1923's job (tag t1923-main, broker job 410, running): not this task's hold, nothing to release.

## Next step
None for this task: write result.json in the run folder if it is not there yet. No further device job on this question without ltx-rt-mac's or the owner's
agent's word. Files on the box stay under machine ledger entry #10698 (expires in 7 days).
