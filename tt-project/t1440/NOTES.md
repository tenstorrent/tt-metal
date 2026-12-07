# Task #1440: old Eros November twin (fox text job of #790, today against 11-27)

State at 2026-12-07 08:58 PST

Done
- noise-check: SAME-NOISE (seeds 0-4, 243 and 158 frames); `/home/smarton/fasth3/data/t1440/noise/compare.json`,
  section A of `/home/smarton/fasth3/private/blur-olderos/twin/table.txt`.
- RULE.txt written before any clip of today exists (sha256 a8f11ff4...b156). Never rewrite it.
- sulphur-answer: folded into section F of `/home/smarton/fasth3/private/blur-olderos/serving/table.txt`,
  with the placement of tree 349d4a3f814b (holds 837397d5d01e; not 006e48b30d37, not 69c24eff0c3d) and arm L.
- Staging under `/home/smarton/fasth3/data/t1440` (blx04 change #7826, expires 12-10).

Running (detached from run 5219; they outlive it)
- chain `warm`  (ttp detach chain1440w): 1 job, builds caches for S-243, S-158, L-158, keeps no clip.
- chain `clips` (ttp detach chain1440c, T1440_AFTER=warm): up to 2 jobs; untimed first clip per group, then
  seeds 0-4 kept as `<arm>-f<frames>-s<seed>.yuv/.aud.npy/.json` in `/home/smarton/fasth3/data/t1440/out/clips/`.
- Task cap: 3 jobs in all (`*.ran` files here). Submitted: warm = blx04 job 590 (08:43 PST), clips = blx04 job 591
  (08:46 PST); places 13 and 14 in the broker's line at 08:50 PST.
- Job ids: `warm.state`, `clips.state` (lines `<key>\tjob\t<id>`); results `warm.results`, `clips.results`;
  chain rc in `warm.done`, `clips.done`.

Probe: `bash tt-project/t1440/probe1440.sh warm clips` (exit 0 once both chains ended).

Post step (written and dry-run on decodes of two 11-27 clips at 08:52 PST; 45 s for one seed of 6 s)
- `bash tt-project/t1440/post1440.sh` (from the project root, CPU only through fasth3-cpu, safe to rerun): 
  `export1440.py` -> `twin/clips/<name>.uf20.mp4` (the tree's export_video_audio_yuv at its defaults = #790's class;
  checked: x264 core 165, crf 20, subme 0, no B-frames, no cabac, like #790's file) and `<name>.raw17.mp4`
  (veryfast crf 17 mbtree=0); `measure1440.py` -> `twin/rows.json`, `twin/rows.txt` (the rows of RULE.txt with the
  first-pass words, support rows), `twin/crops/f<frames>-s<seed>.png` (2x, columns NOV | S | L, lines = frames)
  and `small-*.png` (1x, cheap to open); `pairs1440.sh` -> `twin/pairs/f<frames>-s<seed>.mp4` and `win-*.mp4`
  (colour on top, each clip's own frame-to-frame difference x8 under it; columns NOV | S | L).
- Dry-run finding to put in the table as a limit: a re-encode of the 11-27 clip's own decode at the same class
  reads 1.04 / 1.10 / 1.24 on the window (frames 8/24/96): the number moves that much with encode grain alone.
  Today's clips are encoded once from frames, as #790's were.
- Model-card line (from task #1417's read, `tt-project/t1417/notes/rows-eros-files.txt`): card = shift 12/3, 8 steps
  Euler/simple or er_sde/sgm_uniform, its workflow two passes (8 steps at 736x416, learned upscaler, 3 steps at
  denoise 0.3 at 1344x768, 10% sparse attention). This job, both sides: 4 Euler forwards on nodes 0 8 16 24 32,
  shift 12/3, one pass at 1344x768, dense attention.

Result (run 5261, 12-07 about 10:35 PST; note 1/3 carries 10:50 PST by mistake): all five cells done, 2 of 3 device jobs used, nothing left to run
- blx04 jobs 590 (warm, ended 09:51 PST) and 591 (clips, ended 09:55 PST): rc 0; 18 renders, 15 kept (S 10 s,
  S 6 s, L 6 s; seeds 0-4), none missing, noise_as_checked true on all. Post step rc 0 (`post1440.sh`).
- `twin/table.txt` now has C2 (job results), R (rows), V (verdict by RULE.txt), N (limits, not known), after
  A, B, C, M. `serving/table.txt` section D has the UPDATE 12-07 block. RULE.txt unchanged (sha a8f11ff4...b156).
- Verdict: S (today as served) / NOV (11-27): NOT SOFTER at 10 s (window mean 1.08 1.11 0.97 0.94) or 6 s
  (1.02 0.98 1.02); the per-seed readings of 0.88-0.89 (10 s s1 f96, s4 f120; 6 s s1 f96) are not softer in the
  2x crops. Flicker: 10 s level (1.014); 6 s first-pass MORE (1.078, 4 of 5 seeds >= 1.03), not shown by the
  difference videos (seeds 0 and 3 looked at): reported as a first-pass miss, the coordinator decides.
- L (look only): not blurrier than NOV; frame 96 reads 1.05-1.77 on all five seeds and the crops agree on
  seeds 1, 2, 3; it repaints the scene (content differs on 10 of 15 frames).
- Looked at: all ten 1x sheets; 2x rows f243 s0/s2/s3 fr24, s1 fr96, s4 fr8 and fr120, f158 s1 fr96, s3 fr8;
  difference strips f158 s0, s3 and f243 s2 (cut-outs in `/home/smarton/fasth3/data/t1440/tmp/look/`).
- Posted: `ROWS olderos-twin` 1/3, 2/3, 3/3 (texts in `/home/smarton/fasth3/data/t1440/tmp/notes/`).
- Open, for the coordinator: whether the 6 s flicker miss gets an arm of its own (hifi2 FF-up/to_qkv on the
  fox 6 s request, one job); not started here.
