# Task 2091 notes (Flash voice wording: twin without voice file, second voice)
- Kit: tt-project/t2091/ (drive2091.py, job2091.sh, chain2091.sh, job-t.spec). Data: /home/smarton/fasth3/data/t2091/ (in/voiceB.wav, in/prompt-F2.txt, out/t/ after the job).
- Chain: `ttp detach chain2091` from run 8527; log tt-project/state/runs/<run>/chain2091.log, done marker data/t2091/kit/chain2091-t.done. Waits behind task 2090's job 505 (one FastH3 job at a time).
- Job: 13 clips, W2v:42 first (stop check: frames sha prefix d0752765d963 = job 502 W2 s42, likeness 0.52 +-0.10), then W2n, W3n, F2, M2 seeds 42-44. Budget 570 s. Exit 7 = more to do (chain resends).
- After the job: `bin/fasth3-box-hours add blx04 2091 <s> <what>`; then
  `ttp machines change add yyz2-c31u02 ...` (ledger), `ttp detach sound2091 -- bash tt-project/t2091/scratch/sound2091.sh t 'flash-twin' t` (reader twice: man's file, voiceB), close ledger.
  table: `python3 -I scratch/table2091.py data/t2091/out/t/rows.jsonl data/t2091/sound/t`; per-clip rows: ROWS.txt in the sound folder; frames sheet: `scratch/look2089.py <frames dir> <out> <prefix>`.
- Rule: no-voice twins <= 0.20 against the man's file: voice file does it; >= 0.40: description alone; between: "between". F2 vs M2 likeness to second voice.
- Nobody listened. Look at frames 0, 17, 120, 242 for the cartoon scene.
