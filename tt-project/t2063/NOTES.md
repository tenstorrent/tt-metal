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

## Next step (the wake after the scoring)
1. `tt-project/t2063/probe.sh`; `cat /home/smarton/fasth3/data/t2063/score/times.txt`; the three logs in
   tt-project/state/runs/8391/t2063-vb*.log (a FAILED row: quote its log's last 20 lines).
2. Rows: `D=/home/smarton/fasth3/data/t2062; for a in fast31a e41 e51; do python3 tt-project/t2062/judge2062.py $a
   --forwards --vb-left "$D/score/j1-srv-s%s.log" --vb-right "$D/score/j1-$a-s%s.log"; done` (its rule lines are
   not sent as a verdict: rows only), plus the five dimensions per recipe and seed from the VB lines.
3. Words: one ssh test to yyz2-c31u02 (outside 07:30-08:15 PST); passes: `ttp detach t2063-words -- bash
   tt-project/t2062/words2062.sh`, rows in /home/smarton/fasth3/data/t2062/read/words-j1.jsonl; else say they wait.
4. Send: `ttp note --reply 66b2e2f9d47efc9b "<rows> [Authored by AI]"` (under 4,000 characters) to ltx-rt-mac,
   `ttp note "ROWS ..."` for chat c3897f6, result.json with the rows as `message`, cells vbench-j1 and words-j1.
