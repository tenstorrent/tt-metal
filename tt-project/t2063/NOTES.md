# Task 2063 notes (VBench rows and words rows of task 2062's single clips)

Rows only: no verdict of ours, no arm ended, no render, no speed measurement, no_push.

## State (run 8391, 12-17)
- Route change of the coordinator (05:27 PST): VBench by CPU scoring on the project host's places
  (fasth3-score, switch `--blx04 "<reason>" --local`, cap 4), label every row 'CPU scoring'.
- 05:36:38 PST: three detached list calls started (`ttp detach t2063-vb1..3 -- tt-project/t2063/score.sh`).
  Each first runs the pilot row (list-pilot.txt: clip-srv-s42, subject_consistency only, log
  /home/smarton/fasth3/data/t2063/score/pilot-srv-s42.log), then shares list-vb.txt: 12 rows
  (srv, fast31a, e41, e51 x seeds 42-44, all five dimensions, logs
  /home/smarton/fasth3/data/t2062/score/j1-<arm>-s<seed>.log, the paths judge2062.py reads).
- e31cs is not scored: clip-e31cs-s42..44.mp4 are byte-equal (sha256) to clip-fast31a-s42..44.mp4.
- Start and end time of the scoring, with host load: /home/smarton/fasth3/data/t2063/score/times.txt
  (lines `start|end rc=N <epoch> <PST time> load ... call <pid>`). The ROWS note must carry them.
- Wait probe: `tt-project/t2063/probe.sh` (exit 0 once run 8391's three .rc files exist).
- Words rows: the reader's environment (faster-whisper venv /mnt/raid/smarton/fasth3-t1735/venv) exists only on
  yyz2-c31u02; bounded search of the project tree and /home/smarton/fasth3/data found no faster_whisper or
  ctranslate2, python_env has neither. `ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-c31u02 true` gave rc 255
  at 05:35 PST (the loopback forward refused: the Mac bridge route, not ours to repair). They wait on that route.
  Not on that box's host cores 07:30-08:15 PST 12-17 (tt-buddy's broker upgrade).

- Pilot passed: 05:36:38 to 05:38:37 PST, `VB {"tag": "t2063-pilot-srv-s42", "subject_consistency": 0.9649279074481696}`
  (CPU). The 12 rows started 05:38:37 PST on 3 places (host load 34.9 at the start); expected end about 06:55 PST.
- `tt-project/t2063/rows.py` prints the rows text (per recipe and seed, five dimensions, difference to 8 + 3).
- Second ssh test to yyz2-c31u02 at 05:37 PST: rc 255 again (loopback forward refused).

## Done (run 8423, 12-17): both cells read, rows sent
- VBench (CPU scoring, project host): the 12 rows have their VB line. Scoring 05:38:37 PST to 09:45:38, 09:46:56
  and 09:53:30 PST (3 calls, all rc 0; host load 34.9 at the start, 40.4 / 32.0 / 27.9 at the ends; a clip took
  3008-4516 s for the five dimensions). Times: /home/smarton/fasth3/data/t2063/score/times.txt.
- judge2062.py's output with these rows: /home/smarton/fasth3/data/t2063/judge-{fast31a,e41,e51}.txt (sent as
  rows and distances to the bar, never as a verdict of ours).
- Words: ssh test to yyz2-c31u02 passed 09:57 PST; `ttp detach t2063-words -- bash tt-project/t2063/words.sh
  <end epoch>` (12 tracks; e31cs's sound is byte-equal to fast31a's) ran 09:58-10:00 PST, rc 0; rows in
  /home/smarton/fasth3/data/t2062/read/words-j1.jsonl, text by `python3 tt-project/t2063/words_rows.py`.
  All 12 clips: 10 of 10 words of the line, WER 0.00, 0 words outside the line.
- Sent: reply note dda5999eb3d6adb4 to ltx-rt-mac (answer to 66b2e2f9d47efc9b) and the ROWS note for the chat;
  texts in /home/smarton/fasth3/data/t2063/send/ (reply-note.txt, rows-note.txt, message.txt).
- Coordinator's update 10:03 PST: /mnt/raid/smarton/fasth3-t1735/t2062 on yyz2-c31u02 removed by the removal rule
  at 10:06 PST (checks: same sha256 as the project host's words-j1.jsonl, only our 14 files, no symlink, one
  device, no mount, no open file of account smarton's processes), ledger entry 11448 closed; sizes of FastH3's
  folders there are in the hand-off (script and output: /home/smarton/fasth3/data/t2063/disk/).
- Not read: device-backend VBench rows (CPU scoring replaced them, route change 05:27 PST). Nothing else is left.
