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
- Job 033 ended 05:29:16 PST, rc 0 (status completed), 15 of 15 clips, run 328.6 s; box hours booked by the chain
  (362 s). rows.jsonl checked: warm row's sound sha = first clip's, padded 79872 on every clip, one voice sha,
  prompt shas as the files. Notes at the submit and the end posted by the chain; o954 progress recorded about 05:31 PST.
- Measure: detached t1964-measure (run dir 7881), under ttp lock --cpu yyz2-c31u02, measure1964.sh (whose1959.py then
  extra1946.py), rc 0 at about 05:33 PST. Fetched to /home/smarton/fasth3/data/t1964/rows/{out,whose.log}.
- Table: `python3 table1964.py /home/smarton/fasth3/data/t1964/rows/out rows1964.jsonl` -> rows1964.jsonl (15 rows),
  derived1964.json, refs1964.json, extra1964.jsonl, whose1964.jsonl (whose1959.py's 24 rows, with the plain twins).
- ROWS note posted 05:35:42 PST; its text is ROWS-note.txt.

## Result (one clip per cell; speaker cosine on the spoken line to the sent voice B, line 0.30; seeds 43 / 46 / 44)
| prompt | fwd | s43 | s46 | s44 | at 0.30 |
| --- | --- | --- | --- | --- | --- |
| short | 8 | 0.462 | 0.326 | 0.480 | 3 of 3 |
| long | 8 | 0.176 | 0.133 | 0.322 | 1 of 3 |
| short + the two sound sentences | 8 | 0.484 | 0.289 | 0.367 | 2 of 3 |
| long without them | 8 | 0.139 | 0.082 | 0.322 | 1 of 3 |
| short | 4 | 0.449 | 0.428 | 0.478 | 3 of 3 |

- To the wrong voice A: 0.005-0.080 on all 15. Speech 5.9-7.6 s, rms -18.2 to -20.8 dBFS, peak 0.65-0.90, no clipping.
- Own-voice (cosine to the no-voice clip of the same seed and prompt): long 0.74 / 0.64 / 0.53; short 8 fwd against
  the 4-fwd twin 0.30 / 0.50 / 0.35; short 4 fwd 0.30 / 0.47 / 0.31; short-sound and long-nosound: no twin on record.
- All 15 clips say the full line. Short prompt, seeds 43 and 44: invented words before the line; long: after it.
- Read: the length, not the two sound sentences. Long without them is no better than long (0.139 / 0.082 / 0.322);
  short + them loses 0.00 / 0.04 / 0.11; the 17 other sentences (short against long without the sound sentences)
  cost 0.32 / 0.24 / 0.16. Number of sentences against what they say: not separated by this job.
- Packed rows by prompt: short 78058, short-sound 78119, long-nosound 78513, long 78574 (all padded to 79872).

## Clean-up
- /mnt/raid/smarton/fasth3-t1735/t1964 on yyz2-c31u02 removed at about 05:37 PST (31 files, all mine, no links, not a
  mount point, no process on it); ledger 11012 closed. Clips and rows stay on blx04 in /home/smarton/fasth3/data/t1964
  (ledger 11011, ends 12-19).
- o954 progress recorded at the submit, the job's end and the rows (05:37 PST).

## Next
Nothing left but result.json in the run dir (message = chat answer, cells, no_push).
