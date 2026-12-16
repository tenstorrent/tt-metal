# Task 1964 notes (run 7881, 2026-12-16, times PST)

One blx04 broker job: ErosMax fast (v1t), ref2va voice B + first + last (woman pictures, not offset), one pass,
8 forwards, seeds 43, 46, 44 x prompts short / long / short-sound / long-nosound (12 clips), then short at 4 forwards
on the three seeds (3 clips). Tree c43101b15110 (/home/smarton/fasth3/data/t1942/tree), build 91b739f8f40b.
Nothing lands (no_push).

## Done
- Kit: drive1964.py (drive1956.py + T1964_CELLS), run1964.sh, chain1964.sh, blx04-submit.sh, env1964.yaml,
  unset.inc, prompts/{short,long,short-sound,long-nosound}.txt. Staged copy: /home/smarton/fasth3/data/t1964/job
  (ledger 11011, ends 12-19).
- Chain t1964-chain (detached, run dir 7881: t1964-chain.{log,rc}) sent broker job 033 at 05:23:14 PST; started
  05:23:21 PST. Output: /home/smarton/fasth3/data/t1964/out/pj/voice8 (rows.jsonl, audio-<prompt>-f<fwd>-s<seed>.npy,
  clip-*.mp4, run-*.log). Chain steps: /home/smarton/fasth3/data/t1964/chain-steps.log; exit code in pj.done.
- 6 clips saved at 05:26:50 PST (3.5 min in).

## Next
1. Job end: chain-steps.log, rows.jsonl (15 clip rows; warm row audio_sha = first clip's; seq 79872; voice_sha equal).
   Box hours: bin/fasth3-box-hours add blx04 1964 <s> <what> if chainlib did not. ttp obligation progress o954.
2. Measure on yyz2-c31u02 (ttp lock --cpu yyz2-c31u02): folder /mnt/raid/smarton/fasth3-t1735/t1964 (ledger entry
   first): wav/ = the 15 audio files + twins from /home/smarton/fasth3/data/t1959/stage/wav
   (p1f8-s46, p1f4-s46, p1sf4-s43/44/46); twins p-long-f8 s43/s44 are clips/e1949a/wav/p1-s4x.npy there, f4 e1949b.
   `venv/bin/python -I t1964/whose1959.py /mnt/raid/smarton/fasth3-t1735 t1964/list1964.tsv t1964/out`;
   loudness / peak / clip share with scripts/extra1946.py on the folder. Fetch rows, remove the folder, close ledger.
   Own-voice cosine: from derived.json matrix; same-prompt twins exist only for long (f8) and short (f4 twins only).
3. `ttp note "ROWS prompt job ..."` (table, per prompt n of 3 at 0.30, the read, one clip per cell); ROWS-note.txt.
4. tp-commit all files, tp-commit --check, result.json (message = chat answer, cells, no_push).
