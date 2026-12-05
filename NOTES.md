# Task 1327 notes (state as of 2026-12-05 08:15 PST, run 4863)

Head: cbfd3f216d44 (one code commit on ltx-rt c03c0c2ef67d): ErosMax 10 s 1344x768 first+last 4-forward jobs decode
at 32 px tile overlap by default; `H3_VAE_TILE_OVERLAP` wins both ways.

Done
- said-check, bg-erosmax-stream, note to sulphur 43fcb0507f1ab8ea (load line), jobs 751/752/753 (cells), 762 (default
  path on the old head 09eaaff5e277: decoded at 64; cause: forwards matched on grid points; fixed on cbfd3f216d44).
- Cells (rule rows + background row, seeds 44 and 42): portrait pass, 5 s pass, old Eros pass, square pass with no
  gain (arms identical), 15 s fail (seed 42 head pulse 9.60 against 9.17 px). Table: /home/smarton/fasth3/data/t1327/post/TABLE.md

Running
- d1327b: chain `d` key d.2, the default-path job on cbfd3f216d44 (tt-project/t1327/d.state, d.results; out in
  /home/smarton/fasth3/data/t1327/out/dfl; job 762's old output is out/dfl-job762-09eaaff5e277).
  Pass = renders.jsonl decode_fields [32, true] on the timed clips, setup.jsonl warm32 error null and vae_after [64, false],
  decode about 1.11 s, rule rows pass (post1327.sh).
- v1327: VBench of the 20 cell clips (post/vbench.list; a clip is done when post/vb/<clip>.log has a line starting `VB `).
- checks1327: `ttp checks` on cbfd3f216d44.

Next
1. Default-path job passes -> land branch from origin/ltx-rt with the one commit, size check (283 added), ponytail
   pass on the exact head, `ttp push --detach`, `ttp note "landed: ..."`, note to sulphur, `bin/fasth3-gap-row vae-decode 0.19 <sha> 1327`.
2. VBench in -> post1327.sh; cells whose background is not worse (old Eros, portrait, 5 s) go in a second small commit
   (old Eros needs its digest in policy.py); square and 15 s stay at 64; text and start-picture cells: not measured.
3. result.json with the per-cell table in `message`.
