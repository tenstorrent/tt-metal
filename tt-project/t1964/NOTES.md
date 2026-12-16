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
  prompt shas as the files. Notes at the submit and the end posted by the chain; o954 progress recorded 05:32 PST.
- Measure started 05:31 PST: detached t1964-measure (run dir 7881, .log/.rc), under ttp lock --cpu yyz2-c31u02,
  `bash /mnt/raid/smarton/fasth3-t1735/t1964/measure1964.sh` (whose1959.py then extra1946.py); folder ledger 11012.
  Writes t1964/out/{rows.jsonl,derived.json,refs.json,emb.npz,extra.jsonl}, t1964/whose.log, t1964/measure.done.
- First rows (05:36 PST, sent voice on the line): s43 short 0.462 / long 0.176 / short-sound 0.484 / long-nosound 0.139;
  s46 short 0.326 / long 0.133 / short-sound 0.289. Read so far: the length, not the two sound sentences.

## Next
1. When t1964-measure.rc is 0: rsync yyz2-c31u02:/mnt/raid/smarton/fasth3-t1735/t1964/{out,whose.log} to
   /home/smarton/fasth3/data/t1964/rows/; `python3 tt-project/t1964/table1964.py /home/smarton/fasth3/data/t1964/rows/out
   tt-project/t1964/rows1964.jsonl`; copy derived.json, refs.json as derived1964.json, refs1964.json.
2. `ttp note "ROWS prompt job ..."` (table, per prompt n of 3 at 0.30, the read, one clip per cell); ROWS-note.txt.
3. Remove /mnt/raid/smarton/fasth3-t1735/t1964 on yyz2-c31u02, `ttp machines change close 11012`.
4. ttp obligation progress o954; tp-commit all files, tp-commit --check; result.json (message = chat answer, cells, no_push).
