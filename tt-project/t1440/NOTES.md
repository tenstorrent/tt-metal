# Task #1440: old Eros November twin (fox text job of #790, today against 11-27)

State at 2026-12-07 08:47 PST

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
- Task cap: 3 jobs in all (`*.ran` files here). First submit at 08:41 PST was refused: 12 FastH3 jobs already
  wait on blx04. The chain retries every 60 s and posts a note on submit.
- Job ids: `warm.state`, `clips.state` (lines `<key>\tjob\t<id>`); results `warm.results`, `clips.results`;
  chain rc in `warm.done`, `clips.done`.

Probe: `bash tt-project/t1440/probe1440.sh warm clips` (exit 0 once both chains ended).

Next step (after both chains ended)
1. Read `out/warm/setup.jsonl`, `out/clips/setup.jsonl`, `renders.jsonl` (capped): matmuls applied, rungs,
   low-res line in L only, noise_as_checked true, warnings. A failed job: quote its last 20 log lines and
   first error line (`tt-device-mcp logs`, or `out/<label>/run.last.log`).
2. Exports through fasth3-cpu: each kept `.yuv` -> x264 ultrafast crf 20 with `export_video_audio_yuv`
   (defaults, the pair's class) and a raw copy veryfast crf 17 mbtree=0.
3. Rows by RULE.txt (windows in `windows.json`): subject-window and whole-frame detail at 8/24/96(/120),
   like-content correlation, joint still-mask flicker; support rows; 6 s as three columns (NOV, S, L).
   2x crop sheets and pair videos with a diff video under each.
4. Append rows, verdict, limits, model-card and sources lines to `twin/table.txt`; rows to section D of
   `serving/table.txt`.
5. `ROWS olderos-twin` notes (at most 3, under 1,100 characters each), result.json with `message`,
   `ttp obligation receipt o569`, `tp-commit --check`.
If cells are missing after 3 jobs: report them `cells_unrunnable`, no 4th job.
