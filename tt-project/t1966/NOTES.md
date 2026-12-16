# Task 1966 notes (run 7893, times PST)
Job 2 of the voice bug: card's ref2va file (10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix, 40.2 GB, task 1952 cache) on blx04,
voice B + first + last, one pass, 8 forwards, prompts long/short, seeds 43/46/44 (6 clips), settings of job 1 (#1964).
- Chain: t1966-chain (state /home/smarton/fasth3/data/t1966/cf.state, log chain.log), job 037 submitted 13:42 PST 12-16.
- Out: /home/smarton/fasth3/data/t1966/out/cf/voice8 (rows.jsonl, audio-*.npy, clip-*.mp4).
- Next: bash t1966/stage-measure1966.sh (detached under ttp lock --cpu yyz2-c31u02), then table1966.py, 'ROWS card file' note.
- Job 1 (hybrid) rows: t1964/rows1964.jsonl, whose1964.jsonl.
