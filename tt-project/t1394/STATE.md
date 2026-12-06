# Task 1394 (order o497): what changed HyperFlow / LightX2V start-picture clips on 12-05 — state

Status 2026-12-06 00:10 PST: both parts read (the original question and the coordinator's decode-joins part of 23:44 PST 12-05); CPU only, no device job, no code change; hand-off written from run 5023.

Answer
- Both effects are serving's export filters (sulphur's ltx-server, ltx_server/h3.py at release eae0a99e491), not model code:
  - flicker: `TEMPORAL_VF = hqdn3d=0.0001:0.0001:6:4.5` on every H3 mode and export path (h3.py:258, :291; server commit
    a625e4ffada1, 12-05 05:13 PST; on no box at the morning's release 3b41762b9).
  - HyperFlow detail: new `unsharp=5:5:0.2:5:5:0` for the HyperFlow modes (h3.py:251-254; server commit 49c3324885ba,
    12-05 13:20 PST). LightX2V gets none.
- Our tree, d38be857ad21..3170ed33b257 (13 commits): only 988af3f8762d (8-bit chunk cross-fade, each pixel at its own
  fade frame; temporal_minimax_h3.py:142-151 on head ef206bbfd4a5, every model and path, no switch) changes these clips'
  pixels by default, by at most 1 grey level at chunk joins. Ranked last.
- Open: HyperFlow's night clips are a different render from the morning's at seeds 44/42/43 (1/8-size luma differs by
  2.72/2.12/1.80 grey levels, largest in the middle-left block where the hedgehog is; LightX2V 0.37-0.51, the same
  render). No HyperFlow-only change shows in our diff or in serving's request keys. Cause not found.

CPU check (rule written first: run folder RULE-2026-12-05-2332PST.md). Export of these rows: served mp4 as fetched, then
one more x264 veryfast crf 17 mbtree=0 encode; seed 44; first.py windows sign text / leaves; perframe.py MARGIN=16 whole frame.
- HyperFlow morning clip: control 0.18/0.19, detail 1.12/1.15/1.30; + temporal 0.11/0.14, 1.11/1.15/1.30;
  + temporal + sharpen 0.13/0.16, 1.34/1.40/1.62; sharpen alone 0.20/0.21, 1.34/1.40/1.61.
  Night as served: 0.12/0.10, 1.39/1.33/1.62. Morning as served: 0.21/0.20, 1.13/1.16/1.29.
- LightX2V morning clip: control 0.18/0.15; + temporal 0.11/0.10. Night as served 0.10/0.09; morning 0.21/0.16.
- Verdict by the rule: sharpen confirmed. Temporal filter: LightX2V both windows and HyperFlow's sign-text window within
  0.03; HyperFlow's leaves window 0.14 against 0.10, outside the bound: not confirmed for that window.

Coverage (head ef206bbfd4a5 and server eae0a99e491)
- Chunk-join fix and temporal filter: every ErosMax, Mystic and old Eros path, reference jobs too.
- Export sharpen: ErosMax 0.5 (and -r2v), Mystic 0.25 (and -r2v), HyperFlow 0.2, old Eros (h3-10eros, h3-10eros-r2v)
  none, LightX2V none.

Files: run folder tt-project/state/runs/5023 (reenc.sh, reenc/first.txt, reenc/perframe.txt, reenc/psnr.txt,
reenc/psnr2.txt, reenc/lowres_diff.txt, reenc/tone_diff.txt).

Decode joins (coordinator's part B, 23:44 PST 12-05) — done 00:10 PST 12-06
- Rule written first: `tt-project/state/runs/5023/RULE-DECODE-JOINS-2026-12-05-2349PST.md` (never rewritten).
- Join frames from code (origin/ltx-rt): `vae_minimax_h3.py:94-105` (17 frames a chunk = 5 latent frames, overlap 2 latent
  frames = 5 frames), `:1736-1738`, `:1797`; `temporal_minimax_h3.py:24-43`, `:100-111`, `:142-161`;
  `pipeline_minimax_h3.py:3669`, `:3696-3698`. Chunk k = frames 17k..17k+16, faded on 17k..17k+4. The authors' VAE has the
  same numbers.
- Measure script and rows: `tt-project/state/runs/5023/joins/joins.py`, `ROWS-decode-joins.txt` (the table, verdict and
  candidates), `A-lossless.txt`, `A2-lossless-c4.txt`, `B2-mp4-aligned.txt` (served mp4s, aligned by one frame),
  `C-ttc-export.txt`, `D-erosmax.txt`. `B-mp4.txt` is the first pass without the one-frame alignment: do not quote it.
- Verdict: the model's own. Lossless, same noise, HyperFlow ex4 seed 44 (sign / leaves): authors' code on CPU 1.54 / 1.69,
  tt-metal main 1.58 / 1.66, ltx-rt speed defaults off 1.62 / 1.65, as served 1.80 / 1.82. ErosMax 8+3 lossless 1344x768,
  3 seeds: 1.49 / 1.64. Against TT Console's mp4 (seed 44 only) our mp4s read 21-43% higher; encoders differ; not settled.
- Records: task 1299 (988af3f8762d), 1360, 1377, 1383, 1391, 1342, 1340, 1320; follow-up 11897 ran as task 1330 (overlap 3
  and 4 measured worse; same latent on CPU 0.938 against device 0.944). The pulse of those tasks is this same thing.
- No new CPU decode was run: the two decodes asked for are one code path (the authors' own temporal tiling), and a decode in
  one piece is not a route the model has. Sulphur's "5 to 9 times" line was not found in ltx_server/h3.py as read.
- Order 3429 ("fix everything") changed nothing in this read; fixes go out as follow-up tasks in the hand-off.

