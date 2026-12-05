# t1325: two-pass shapes list after the three-seed read (CPU read only, nothing rendered)

Done 2026-12-05 (run 4817). Result folder: /home/smarton/fasth3/private/two-pass-shapes/three-seeds-same-export/
(TABLE-SAME-EXPORT.txt, TABLE-LUMA-STILL-3SEEDS.txt, TABLE-LUMA-STILL-ONESEED.txt, rows-same-export.json,
CARD-SHARPEN.txt, clips/, crops/). Ledger entry 7366 on blx04.

- Reading fixed first: ../RULE-SHAPES-LUMA-READING.txt (04:47 PST), dated lines added at the end.
- measure1325.py + post1325.sh, post1325b.sh: export of the 24 two-pass clips with unsharp 0.5, rows, pair videos,
  the chat's perframe.py and bands.py on all four arms. pf106.py: perframe.py with frame 106 for the 4 s clips.
  table1325.py writes the three tables. crops1325.py: hair-window sheets. card*.py: the card read (python -I).
- The chat's tools changed at 05:09:34 PST (16-pixel margin); all four arms were re-read with the new version.
- bands.py raises TypeError on clips under 121 frames: the 4 s shapes have no bands rows.
- table1325.py bands parser: a clip-name line is one that ends in .mp4 (the first test skipped names with "sharp").
- Result: rows passing 18 of 24 with the same export on both arms, 19 of 24 plain. List section appended to
  ../TABLE-SHAPES.txt: ErosMax 768x768 8 s added (16 shapes); 768x1344 4 s and 5 s keep; 768x768 15 s kept, handed as
  a proposal to take it off (mean luma at frame 120 just over the +2 line with the filter on both arms).
- Note to sulphur: 27e843addbb884ec. Nothing left to run.
