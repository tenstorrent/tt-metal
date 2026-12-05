# Task 1321: LightX2V frame 0, the pin against a rendered frame 0, adapter v1.2 against v1.3

State at 04:25 PST 2026-12-05 (run 4807): seed 44 measured from frames another task had kept; no device job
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
  04:12 PST (1108 G at 04:20 PST); this task's spec says hand off blocked at 1080 G or more. The harness's own check
  (`fasth3-blx04-disk`, limit 1300 G, 300 G free on /home) would pass.
- v1.2 has no converted weight leaf (the file is at /home/smarton/models/lightx2v-h3-turbo/, sha256 c3d4a2cf...);
  converting adds about 40 G or more.

## Next steps once room is allowed
1. Settings: answered at 04:25 PST. Serving (ltx-server main aca13af825f1, ltx_server/h3.py line 154, OFF_ENV)
   renders the adapter modes (LightX2V, HyperFlow) with MINIMAX_H3_LOWRES_STEPS=0 and H3_SOL_ATTN=0. That is task
   1299's label `lxh` and job 707's settings, so the seed-44 frames are as served. Use label `lxh` again.
2. Copy task 1299's job scripts (tt-project/t1299: blx04-submit.sh, prep1299.sh, run1299.sh, chain1299.sh; its job
   707 made the seed-44 clip) to this folder as *1321*, data root /home/smarton/fasth3/data/t1321 (reflink copies
   of /home/smarton/fasth3/data/t1316/tree-1f60777b73a1, t1316/jit and t1267/dit_cache, which holds the v1.3
   LightX2V leaf, text encoder, VAE, audio and vision tower (all three seen at 04:25 PST; task 1299 has removed its
   own tree, jit and dit_cache), with t1299's cases.json and frames/ex4-first.png, each checked with cmp as
   prep1317.sh does), ledger entry with
   `ttp machines change add blx04 ... --undo "rm -rf /home/smarton/fasth3/data/t1321" --expires 2026-12-12`.
   The driver is tt-project/t1205/drive_t1205.py (run1299.sh copies it into the tree). Host check before the first
   job: `bash run1321.sh <commit> lxh check <plan> -` and the CPU-only collect (`T1205_COLLECT=1`).
   Change in blx04-submit.sh: the filter on `tt-project/t1299/` becomes `tt-project/t1321/`; CAP stays 600.
3. Job A: one model load, v1.3, start picture, plan `ex4s-n243-f4-a-s44,ex4s-n243-f4-a-s42,ex4s-n243-f4-a-s43`
   (seed 44 again so the three seeds come from one job; compare its frames with job 707's: the same noise should
   give the same clip), lossless frames kept (the driver writes <label>-<token>.yuv). 600 s, preemptable, budget
   570 s; a job that keeps part of its plan exits 7 and the chain's second job renders the rest. `LINE:` note
   within 5 minutes of the submit, `WAIT20:` if it waits over 20 minutes behind other projects.
   Seconds per clip come from the job's renders.jsonl (render_s, step_s, sections_s, decode device and total);
   drop the job's first clip (job 707's one clip was a first clip: 78.4 s with set-up).
4. Job B (v1.2): only after a cleanup. The driver refuses any adapter but v1.3 (drive_t1205.py line 57 ADAPTERS,
   the digest check at line 426) and never converts weights (its load wrapper sets create_cache=False), so a copy of
   the driver needs a `lx12` entry (6.0, 3.0, 4, "c3d4a2cf618e"), T1205_ADAPTER=
   /home/smarton/models/lightx2v-h3-turbo/<the v1.2 file>, and one job that converts the leaf (create_cache on)
   before the render job. If the conversion does not fit 600 s, report the v1.2 arm as unrunnable in one line.
5. Per seed: `lx1321.py export`, `rows`, `table`, `page`; then the rule's three decisions on three seeds, the
   look, and the hand-off message with the Console rows beside every table.
