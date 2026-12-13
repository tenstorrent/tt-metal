# Task 1775: ErosMax card file voice level at intake, third run (-18.0 LUFS with the -6 dBFS peak limit)

## Rule line for card level 3, written 10:18 PST 12-13, before any clip of it (never rewritten)

- Order: message id 5339 (09:01 PST 12-13, the owner's word via the owner's agent): "Voice clip to -17.2 LUFS with the
  -6 dBFS peak limit, at intake. Lines for the man and woman job: clip loudness between -19 and -15 LUFS, clip peak at
  or under -1 dBFS, fitting voice at 0.68 or more (woman seed 44 no lower than its 0.65 before levelling). If they
  hold, give the serving project the target as a setting and it builds the intake step; the card file goes to its
  f201 A/B after that. No loudness step at export." This run's target is -18.0 LUFS (the -17.2 run of task 1773
  missed line L on woman seed 43, -14.87 LUFS).
- The three lines, each read per clip on the card file's clips (6 forwards Euler, seeds 42-44, both voice references
  limited to -6 dBFS peaks and then brought to -18.0 LUFS at intake):
  (L) each clip's integrated loudness between -19 and -15 LUFS (both ends inside);
  (P) each clip's sample peak at or under -1.0 dBFS;
  (S) fitting-voice similarity 0.68 or more on each clip (voice A for the man, voice B for the woman), woman seed 44
      no lower than 0.65.
- "holds" = all three lines on each of the 6 man and woman clips. A clip with no row counts as a miss. The pier with
  voice A stands beside and is not in the verdict.
- Meter: the same as task 1773 (tt-project/t1760/tmp/lufs1763.py on yyz2-c31u02; its check tone reads about 0.3 dB
  low); similarity by tt-project/t1760/post1760.sh. No correction is applied to a figure before it meets a line.
- Watched and named in the rows: woman seed 42 on similarity (0.696 at -17.2, bar 0.68) and man seed 42 on the low
  side of the band (-17.66 LUFS at -17.2).

## State at 10:22 PST 12-13 (run 7019)

- Files: g18.txt (job spec: man-card18, woman-card18, pier-card18 with voiceA-ref-l18.wav / voiceB-ref-l18.wav),
  stage1775.sh, hold1775.sh, chain1775.sh, proof1775.py (commit 4ff5e947e025).
- Chain started 10:18 PST: `ttp detach t1775chain --idle-ok "waits on the yyz2-d30u08 lock" --
  tt-project/t1775/chain1775.sh <run dir 7019>`; log and rc in tt-project/state/runs/7019/ (t1775chain.log,
  t1775chain.rc, t1775stage.log, t1775g-N.log, t1775post-*.log, t1775posts.done, t1775first.txt).
- Lock before the start: yyz2-d30u08 free, nobody waiting (task 1771's tail job had ended); occupancy gate passed.
- Stage (10:19 PST), levelled files read back on the box:
  voice A: gain +7.26 dB, -24.44 -> -18.02 LUFS, peak -8.00 -> -6.00 dBFS, limiter on 39.7% of the frames;
  voice B: gain +3.50 dB, -19.30 -> -18.01 LUFS, peak -1.82 -> -6.00 dBFS, limiter on 26.6% of the frames.
  sha256 (first 16): voiceA-ref-l18.wav e5c8efda351bf96d, voiceB-ref-l18.wav 7ac86dea26d65a1e.
- RATE note filed 10:19 PST (the hold files one too). Job g18 runs on the box (out/man-card18 exists).
- Machine change: nothing new; the two -l18.wav files, procs/g18.txt and out/*-card18 are inside folder t1756, which
  entry 9915 of yyz2-d30u08 covers (ends 12-16 03:57 PST).
- Next step, once `ttp detach --check .../runs/7019/t1775chain.rc` passes: read
  /home/smarton/fasth3/data/voice-cardfile/level/proof-18.md (and proof-18.err, t1775chain.log); file
  `ROWS card level 3:` (first words 'holds' or 'does not hold', k of 6 per line, six rows, pier rows; name woman
  seed 42 on similarity and man seed 42 on the low side); the FIRST note is filed by the chain. Then the note to
  the serving project with `ttp note --reply 9627b9ba4b165818` (at most 1000 characters, ends "[Authored by AI]"):
  the setting and the six rows if it holds, else the rows marked 'does not hold' with no target named as proven;
  then `SENT card level 3:`; `tp-commit --check`; result.json with `message` for the chat, `no_push: measure only`,
  cells level18-man, level18-woman, level18-pier.
- If the job ended 7 with a verdict clip missing after the sends, or a read failed: the chain log says which; a read
  alone can be run again with tt-project/t1760/post1760.sh <key> <pic> <label> and the tail of chain1775.sh.

## Result at 10:35 PST 12-13 (run 7024)

- Job g18 on yyz2-d30u08: rc 0 after 348 s of body (lock 10:18-10:25 PST), 9 clips; box-hours row added (375 s).
  The chain's reads ended rc 0 at 10:26 PST; proof-18.err is empty. The box lock is free.
- By the rule line of 10:18 PST: **holds**. Loudness 6 of 6, peak 6 of 6, similarity 6 of 6.
  LUFS / peak dBFS / voice: man 42 -18.41 / -2.89 / 0.807; man 43 -17.77 / -1.79 / 0.817; man 44 -17.24 / -2.19 / 0.773;
  woman 42 -16.44 / -1.82 / 0.715; woman 43 -16.21 / -1.95 / 0.717; woman 44 -17.30 / -2.73 / 0.683.
- Watched: woman seed 42 voice 0.715 (0.696 at -17.2, bar 0.68); man seed 42 -18.41 LUFS, 0.59 dB inside the low end.
  Narrowest: woman 43 is 1.21 dB under the -15 line; woman 44 voice 0.683 (its bar 0.65).
- Pier beside (not in the verdict): 42 -16.11 / -1.05 / 0.582, 43 -17.13 / -2.71 / 0.830, 44 -17.14 / -2.49 / 0.801.
  Seed 42's clip speaks 27 words (garbled ones before its 11-word line), which is what its voice figure reads;
  it was 0.775 at -17.2 and 0.844 before levelling. One clip, one seed: no cause is claimed.
- Table: /home/smarton/fasth3/data/voice-cardfile/level/proof-18.md (PROOF18 line: holds true).
- Spec update of 10:23 PST (message id 5370): the owner's agent took -18.0 LUFS as the intake setting before these rows
  and the coordinator sent it (note 15fc11305458ce48). So the setting was not sent again: one note for the records with
  the six rows marked holds went on the same thread (5fc95e73346e69e1, 870 characters, 10:33 PST).
- Notes filed: RATE, FIRST (chain), ROWS, SENT. Receipts recorded on o772 and o788.
- Nothing is left running; no further level job and no other device job, by the update.
