# Task 1973: the extra words in voice clips (rows only, no_push)

Order: message id 6609 (the owner's word via the owner's agent), part of o954. No serving change, nothing to sulphur.

## State at 07:07 PST 12-16 (run 7919)

Done
- 06:55 PST: first `ROWS extra words` note (6 hybrid clips from task 1964's records, both prompts).
- Kit: `words1973.py` (Whisper medium words with times, the line's span, each extra word's source, pauses, Silero
  detector, and the read after everything outside the line is faded out; seconds a clip of each read),
  `list1973.tsv` (36 tracks: 18 hybrid voice, 18 plain), `stage1973.sh` (copy to yyz2-c31u02, run, copy rows back),
  `table1973.py` (tables over the rows), `mouth1973.py` + `stagemouth1973.sh` (mouth motion per frame of the 18 hybrid
  voice clips).
- Pilot (2 clips, rows `data/t1973/rows/pilot.jsonl`): long f8 s43 line 0.0-5.16 s, 9 extra after; short f8 s43 line
  4.98-9.54 s, 6 extra before; fading out everything outside the line leaves 0 extra words and 11 of 11 in both.
  Whisper medium with word times 8.6-9.8 s a clip on 4 threads (host load about 30 of 64), detector 0.02 s.
- Records read: task 1966's `BLOCK-8fwd.txt` and `data/t1966/rows/a4/read.jsonl`: the card's file adds words too
  (8 forwards: long 2 of 3, short 2 of 3; 4 forwards: long 3 of 3 with 12-14 words, short 1 of 3). The hybrid's long
  clips at 4 forwards: 0 / 7 / 0 extra words (seed 46: 'thank you very much for your time').
- Plain twins on record (tasks 1949 / 1959; pictures shifted 16 px x n, the same scene and seeds): long 6 of 6 clips with
  4-12 extra words after the line, short at 4 forwards 2 of 3. The twin with pictures not shifted is task 1966's job P
  (not run yet: blx04 is held by a live stream). No device job of mine: both prompts have a 4-forward twin on record.

Running (detached, this run's folder `tt-project/state/runs/7919`)
- `words1973hv` and `words1973p`: the word read of the 18 hybrid and the 18 plain tracks on yyz2-c31u02 (4 threads
  each, nice 19, under the CPU lock). Rows come back to `/home/smarton/fasth3/data/t1973/rows/words-hv.jsonl` and
  `words-p.jsonl`. Started 07:03 PST, about 9 min each.
- `mouth1973`: rows to `data/t1973/rows/mouth.jsonl`.
- The first detached job (`words1973`, 07:01 PST) waited on blx04's stream hold (step test); stopped by me, restarted
  with `--step none` (its load is on yyz2-c31u02).

Next
1. `python3 tt-project/t1973/table1973.py data/t1973/rows/words-hv.jsonl data/t1973/rows/words-p.jsonl --clips --json tt-project/t1973/rows1973.jsonl`
2. Notes: second `ROWS extra words` (times and sources), plain twin, cause, stop options; obligation receipt o954.
3. result.json: cells transcripts, plain-twin, cause, stop-options; `message` is the chat answer; no_push.

## Writes outside the task folder
- blx04 `/home/smarton/fasth3/data/t1973` (ledger #11065; undo `rm -rf /home/smarton/fasth3/data/t1973`).
- yyz2-c31u02 `/mnt/raid/smarton/fasth3-t1735/t1973` (ledger #11068; undo `ssh yyz2-c31u02 rm -rf /mnt/raid/smarton/fasth3-t1735/t1973`).

## State 07:11 PST 12-16 (run 7919, after the 3rd compaction)
- Jobs (detached, yyz2-c31u02 host CPUs, CPU lock, `--step none`): `words1973hv` and `words1973p` running (9 and 8 of 18 rows at
  07:08 PST); `mouth1973` done rc 0, rows in `/home/smarton/fasth3/data/t1973/rows/mouth.jsonl` (18).
- New scripts: `mouthtable1973.py` (mouth motion per span kind: line / extra / quiet), `small1973.py` + `stagesmall1973.sh`
  (base and tiny Whisper against the medium rows: seconds a clip, edge distance, would a cut keep an extra word or clip the line).
  The small models are on yyz2-c31u02 in `$R/dl-whisper-base|tiny` (public Hugging Face repos Systran/faster-whisper-*, no token).
- Findings so far: see the first 'ROWS extra words' note (06:55 PST); the long prompt already says "silence after she finishes",
  "no other voice" and "After the last word she closes her lips ... until the clip ends" and still gets extras on 3 of 3 voice clips
  at 8 forwards; task 1966's length job is about prompt length (165 / 278 / 393 words), not clip length, and has no rows yet.
- Milestone (coordinator update 07:09 PST): o954 `extra-words-times-and-stop-options`, due 09:00 PST: the note with per-word times on
  the 36 clips, the plain twin read and the stop options with cost; then
  `ttp obligation receipt o954 "<evidence>" --milestone extra-words-times-and-stop-options`.
- Next: when both word jobs end: `python3 tt-project/t1973/table1973.py <rows>/words-hv.jsonl <rows>/words-p.jsonl --clips --json
  tt-project/t1973/rows1973.jsonl`; `python_env/bin/python tt-project/t1973/mouthtable1973.py <rows>/words-hv.jsonl <rows>/mouth.jsonl
  tt-project/t1973/mouth1973.jsonl`; start `stagesmall1973.sh` detached; post the notes; receipt; result.json.
