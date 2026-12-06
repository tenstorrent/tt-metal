# Task 1394 (order o497): what changed HyperFlow / LightX2V start-picture clips on 12-05 — state

Status 2026-12-05 23:46 PST: read and CPU check finished, no device job, hand-off written from run 5023.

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
