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

## Run 4863, 08:30 PST 12-05
- Landing head: 91179de6a19ac2a8b0b200ee591fa74b32cc5d9f (on origin/ltx-rt 4601c870464c), land branch `ttp/t1327-default-on-of-video-decode-tile-overlap--land`. 306 added lines. Review (ponytail.json) passed on cbfd3f216d44; its two test notes are in 91179de6a19a.
- Default path on the device: job 879 on cbfd3f216d44 passed (decode at 32, 1.11 s, clip 9.71 s, identical to task 1316's overlap-32 clips). Job 982 (chain e, detached d1327c, run 4863) repeats it on 91179de6a19a; outputs in data/t1327/out/dfl, then `post1327.sh default-path`.
- Next: `ttp push --detach` from the land branch; after it lands: `ttp note "landed: ..."`, `ttp note --to sulphur` (text: tt-project/t1327/note-sulphur-2.txt), `bin/fasth3-gap-row vae-decode 0.19 <commit> 1327`.
- VBench batch v1327 (20 clips, detached from run 4828): 7 of 20 scored at 08:28 PST. When done: `post1327.sh all`; cells with no dimension over 1% down (old Eros 10 s, ErosMax portrait, ErosMax 5 s) go default-on in a second small commit (old Eros needs its digest EROS_MAX_BETA7_FIX1 in policy.py), each with its own default-path device run. Square (no gain) and 15 s (fails head pulse, seed 42) stay at 64.

## 08:57 PST 12-05 (run 4863): landed
- ltx-rt = 91179de6a19a (overlap 32 default for ErosMax v1t 10 s 1344x768 first+last f4 one pass), pushed 08:55 PST.
- sulphur note 2: 3f1c41cda046e7c2 (tt-project/t1327/note-sulphur-2.txt). gap-row vae-decode 0.18 run.
- NEXT: when VBench batch v1327 ends (runs/4828/v1327.rc) run post1327.sh all; cells with no VBench dimension over 1% down (old Eros 10 s: digest EROS_MAX_BETA7_FIX1 into policy.py; ErosMax (10,768,1344,4); ErosMax (5,1344,768,4)) get a second small default commit + CPU tests + default-path blx04 job on the exact head, then ttp push, note to sulphur, gap-row. Square (no gain) and 15 s (fails) stay 64.
- NEXT 2: two-pass 3 small + 1 full Euler row, 64 against 32, seeds 44/42: needs a two-pass arm token in drive_t1327.py (request keys from task 1328).
