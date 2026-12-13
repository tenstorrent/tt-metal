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

## State at 10:05 PST 12-13 (run 7014): read, sent, done

- Job g ran once on yyz2-d30u08 (lock got 09:40 PST after Quad task 15829, job rc 0, box-hours row added by send1760.sh). 9 clips read (6 verdict, 3 pier).
- Verdict by the rule line: **does not hold**. Loudness 5 of 6, peak 6 of 6, similarity 6 of 6. The miss: woman seed 43 at -14.87 LUFS (0.13 dB above -15).
  man 42/43/44: -17.66/-17.09/-16.42 LUFS, peak -2.94/-1.60/-1.89 dBFS, similarity 0.822/0.799/0.783.
  woman 42/43/44: -15.70/-14.87/-16.59 LUFS, peak -1.84/-1.45/-2.95 dBFS, similarity 0.696/0.721/0.693.
  pier (beside): -16.66/-16.85/-16.53 LUFS, peak -2.70/-2.24/-2.61 dBFS, similarity 0.775/0.815/0.818.
- Nearest setting the figures point to (not run): -18.0 LUFS with the same -6 dBFS limit (clips would sit at about -18.5 to -15.7).
- Meter check tone reads -0.27 LUFS (expected 0.0): the reads may be about 0.3 dB low; the miss stays a miss.
- Notes: ROWS card level 2 (10:02 PST); reply to the serving project 555a0a134cc61670 on 9627b9ba4b165818 (10:03 PST, 987 characters, text in `tt-project/t1773/tmp/reply.txt`); SENT card level 2 (10:03 PST).
- Table: `/home/smarton/fasth3/data/voice-cardfile/level/proof-17.md` (with a read section at its end).

## Next step

None in this task. A run at -18.0 LUFS with the -6 dBFS limit needs the owner's agent's word (the follow-up in the hand-off of run 7014): job spec as `tt-project/t1760/procs/g.txt` with `level1773.py` at target -18.0.
