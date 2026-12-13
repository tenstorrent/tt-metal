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
