# Task 1773: card level 2 (message 5339): voice clip to -17.2 LUFS with a -6 dBFS peak limit, man and woman, seeds 42-44

Rule line: `tt-project/t1760/NOTES.md`, block "Rule line for card level 2 (task 1773), written 09:17 PST 12-13" (commit 888e6ba29265), written before any clip.
RATE note sent: "card level 2 10:15 PST".

## State at 09:24 PST 12-13 (run 7004)

- Level script `tt-project/t1773/level1773.py` (own BS.1770 read in numpy, equal to the torchaudio reads on record: voice A -24.44, voice B -19.30 LUFS). Tried on the project host on both references:
  voice A gain +8.50 dB: -24.44 -> -17.21 LUFS, peak -8.00 -> -6.00 dBFS, limiter at work on 56.1% of the frames, deepest cut 6.50 dB (sha256 start 3c253fb6a1771fa8);
  voice B gain +4.90 dB: -19.30 -> -17.22 LUFS, peak -1.82 -> -6.00 dBFS, limiter on 35.0% of the frames, deepest cut 9.08 dB (sha256 start dd9426081601bdf6).
- Job g (`tt-project/t1760/procs/g.txt`): man-card17, woman-card17 (the verdict), pier-card17 (rows beside), card file, 6 forwards, same noise as the rows on record.
- Chain started 09:23 PST: `ttp detach t1773chain --idle-ok "waits on the yyz2-d30u08 lock" -- tt-project/t1773/chain1773.sh <run dir 7004>`.
  It takes one hold of yyz2-d30u08 (stage + levelled references on the box, then job g through send1760.sh --held, at most 570 s), sends again on 7 or 75,
  then reads (post1760.sh: measures.jsonl per label), loudness rows on yyz2-c31u02 (`level/level-17.out`), the table
  `/home/smarton/fasth3/data/voice-cardfile/level/proof-17.md` (`proof1773.py`), and the FIRST note.
  Logs in `tt-project/state/runs/7004/`: t1773chain.log, t1773stage.log (the 2 `level` lines and sha lines), t1773g-N.log, t1773post-*.log, t1773posts.done.
- At 09:23 PST the box was held by Quad task 15829 with 2 waiting.

## Next step

Once `ttp detach --check tt-project/state/runs/7004/t1773chain.rc` passes:
1. Read `t1773chain.log`, `t1773stage.log` and the table; check each of the 6 verdict rows has a read (9 with the pier). A failed job: quote its last 20 log lines and first error line.
2. `ttp note "ROWS card level 2: ..."` (rows, each line k of 6, verdict, pier rows; on a miss the nearest setting the figures point to, not run).
3. Holds: `ttp note --reply 9627b9ba4b165818 "<about 1000 characters, time from date in PST, ending [Authored by AI]>"`; misses: the rows marked 'does not hold'. Then `ttp note "SENT card level 2: <note id> <time>"`.
4. `ttp obligation receipt o788 ...` and `o772`, result.json with `message` (chat c3897f6), cells rule-line, job, rows, sent, `no_push`.
