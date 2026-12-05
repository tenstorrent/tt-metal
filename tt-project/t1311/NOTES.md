# t1311: soft 4-step Eros clips, TT Console's LightX2V against ours, the frame-0 pin (a read, CPU only)

Written 2026-12-05 02:35 PST. Nothing in the tree changed; no device job; no clip rendered.

The answer is in `/home/smarton/fasth3/private/console-compare/READ.txt` (three answers in its first lines).

## What was read
- ltx-rt at d38be857ad21 (`git show origin/ltx-rt:<path>`): `models/tt_dit/pipelines/minimax_h3/`
  `pipeline_minimax_h3.py`, `policy.py`, `scheduler.py`, `packing.py`, and
  `models/tt_dit/models/transformers/minimax_h3/transformer_block_minimax_h3.py`.
- tt-metal main at cb3007050f5e (12-05 01:25 PST): `pipeline_minimax_h3_turbo.py`, `pipeline_minimax_h3.py`,
  `packing.py`, `conditioning.py`. Not read on main: `scheduler.py`, the transformer block.
- Serving's checkout `/home/smarton/sulphur/ltx-server` at 53b0d6c93 (read only): `h3.py`, `config.py`,
  `worker.py`, `public_api.py`.
- tt-inference-server main at f5abc7c1070d (12-04 13:10 PST), public raw files fetched with curl into the
  run folder's `tis/` and only grepped: `generation_runners.py`, `video_manager.py`, dev `video.yaml`,
  `minimax_h3_request.py`.
- Cards: `/home/smarton/fasth3/data/t1111/dl-card/tenstrip-README.md` (TenStrip/10Eros-Max), its workflow under
  `/home/smarton/fasth3/data/t1030/card/workflow/SampleWorkFlowTwoPassOptimized/`, and the README of
  lightx2v/Minimax-h3-Turbo (fetched; it gives no shift, sampler or strength).
- The chat's batch `/home/smarton/chat-run/cb/b1/` (read only): `summary.json`, `bands.txt`, `ttc-s44.log`,
  two clips of seed 44, and `/home/smarton/chat-run/perframe.py`.

## Findings worth keeping
- ErosMax v1t at 4 forwards on shift 12: grid 1.0, 0.973, 0.923, 0.80, 0 (the tree's scheduler). The last
  forward starts at 0.80. At 8 forwards it starts at 0.632; LightX2V's shift-6 grid at 0.667.
- The 2/3 low-res default is for text jobs only (pipeline_minimax_h3.py:2789-2795): not a cause on frame jobs.
- Serving's `BASE_MATMUL_ENV` (h3.py:161-162) turns balanced all-gather and LoFi matmuls back on for v1t,
  which the tree turns off for that file (policy.py:131-136).
- Console's LightX2V uses adapter file v1.2; we serve v1.3 (h3.py:51). Console's frame 0 is rendered; ours
  is the picture pinned by serving (h3.py:1083-1113).
- `perframe.py` inflates detail against the picture by about 1.36: it decodes the clip with `-pix_fmt gray`
  (full range) and maps the picture to 16-235. Check on frame 0, seed 44: lx 77.2 gray against 56.5 raw Y
  (1.367); Console 98.6 against 72.3 (1.365). Clip-to-clip comparisons are not affected.
- Hugging Face: no login on blx04; `tenstorrent/minimax-h3-fl2va-lightx2v` answers 401 repository not found.
- `gh auth status` is refused on this workstation; public files came by curl.

## Not checked
No person has looked at a frame for this read. No arm of the ranking is measured. Console's deployed
tt-metal commit is not in any source read.
