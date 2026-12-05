# Task 1321: LightX2V frame 0, the pin against a rendered frame 0, adapter v1.2 against v1.3

State at 04:20 PST 2026-12-05 (run 4807): seed 44 measured from frames another task had kept; no device job
submitted. Handed off blocked on this task's disk limit.

## Done
- Rule: `/home/smarton/fasth3/private/lx-frame0-pin/RULE-PIN.txt` (03:30 PST, read-only, sha256 87d39df8551d...;
  copy here as RULE-PIN.txt). Never rewrite it.
- Seed 44, adapter v1.3: exports pin / nopin / raw (crf 17), raw23 (crf 23 ultrafast, the rule's) and raw23sf
  (superfast + film tune at crf 23, what Console's clip header says; added after the header was read) from the
  lossless frames of task 1299's blx04 job 707:
  `/home/smarton/fasth3/data/t1299/out/lxh/lxh-ex4s-n243-f4-a-s44.yuv` (tree ltx-rt 1f60777b73a1, Sol attention off,
  no low-res steps).
- Rows: rows.jsonl (5 exports, Console's 3 clips, our 3 as-served clips with the corrected decode), tables.txt,
  inside.txt (16-pixel margin left out), resize.txt, jump.txt, check-perframe.txt, check-first.txt.
- Page for seed 44: `/home/smarton/fasth3/private/lx-frame0-pin/page-s44/index.html` (facts: PAGE-s44.json).
- Findings and the look: FINDINGS-s44.txt.

## Scripts (all CPU; run as `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I -B <script>`)
- serving1321.py: copy of serving's level match and pin (ltx-server main aca13af825f1).
- lx1321.py: `export FRAMES.yuv PICTURE.png OUT_DIR TAG`, `rows PICTURE OUT.jsonl LABEL=CLIP.mp4[,PRE.npy] ...`,
  `table OUT.jsonl`, `page OUT_DIR PICTURE PAGE.json`. Decodes with `-map 0:v:0 -vsync passthrough`
  (`LX1321_SYNC=default` gives the chat tools' decode).
- jump1321.py, inside1321.py, resize1321.py, decode1321.py: the small checks behind jump.txt, inside.txt,
  resize.txt and the one-frame-late finding.

## Not done, and why
- v13-s42, v13-s43 and the v1.2 arm: `du -sxBG /home/smarton/fasth3/data` read 1082 G at 03:34 PST and 1110 G at
  04:12 PST; this task's spec says hand off blocked at 1080 G or more. The harness's own check
  (`fasth3-blx04-disk`, limit 1300 G, 300 G free on /home) would pass.
- v1.2 has no converted weight leaf (the file is at /home/smarton/models/lightx2v-h3-turbo/, sha256 c3d4a2cf...);
  converting adds about 40 G or more.

## Next steps once room is allowed
1. Read what serving runs for h3-fast (Sol attention, low-res steps) in /home/smarton/sulphur/ltx-server (read
   only) and choose the job's settings to match; say so on the page. Job 707's frames were Sol off, no low-res steps.
2. Copy task 1299's job scripts (tt-project/t1299: blx04-submit.sh, prep1299.sh, run1299.sh, chain1299.sh; its job
   707 made the seed-44 clip) to this folder as *1321*, data under /home/smarton/fasth3/data/t1321 (reflink copies
   of /home/smarton/fasth3/data/t1316/tree-1f60777b73a1, t1316/jit, t1267/dit_cache), ledger entry with
   `ttp machines change add blx04 ... --expires 2026-12-12`. Host check of the driver before the first job.
3. Job A: one model load, v1.3, start picture, seeds 44, 42, 43, 243 frames, lossless frames kept. 600 s,
   preemptable, through blx04-submit.sh; `LINE:` note within 5 minutes of the submit.
4. Job B (v1.2): only after a cleanup; one job to convert, one to render the three seeds.
5. Per seed: `lx1321.py export`, `rows`, `table`, `page`; then the rule's three decisions on three seeds, the
   look, and the hand-off message with the Console rows beside every table.
