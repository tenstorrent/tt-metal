# t1354: the stream recipe 3 small + 1 full Euler, handed to sulphur

Done 2026-12-05. No device job, no render, no tree change.

## The note

- Sent 08:47 PST 12-05 as the reply to sulphur's note c48ad649b0568ffd (`ttp note --reply`), once.
- Note id f17a7231734021ee; ttp stored 2685 characters, sha256 72d52d0f7704. The text (2490 characters) is
  `note-sulphur.txt` in this folder.
- At 08:48 PST its status was `filed-local` (in sulphur's inbox on this machine, not yet read).

## What the note rests on

Keys, checked against `tt-project/t1324/drive_t1324s.py`, `run1324.sh` and the per-clip records in
`/home/smarton/fasth3/data/t1324/out/srv/` (blx04 job 738, tree f08d45a1ebf1), and against
`pipeline_minimax_h3.py` and `policy.py` at origin/ltx-rt 4601c870464c:

- Load time (read once when the pipeline loads): `MINIMAX_H3_LOWRES_UPSCALER=<file>`. Sulphur's
  `/home/sulphur/models/v1/upscaler.safetensors` is our file: 364309088 bytes, sha256
  e45171c819d6e80b288ec10b164160632a0da661833174d5d4d1818e3defe4e9. Optional: `H3_VAE_TILE_OVERLAP=32` (note
  43fcb0507f1ab8ea; 6.95 s measured with it).
- Per request (read from the process env at each call): `MINIMAX_H3_LOWRES_STEPS=3`,
  `MINIMAX_H3_LOWRES_SCALE=2/3`, `MINIMAX_H3_LOWRES_UPSCALE=learned`, `MINIMAX_H3_REFINE_STEPS=1`,
  `MINIMAX_H3_SAMPLER=euler`; `MINIMAX_H3_REFINE_DENOISE` unset (0.3). The request asks 3 forwards
  (`num_inference_steps=4`), with `image` and `last_image`, 243 frames, 1344x768.
- Sigmas as logged: small pass video 1.0, 0.96, 0.85714, 0 and audio 1.0, 0.85714, 0.6, 0; refine video
  0.71875, 0 and audio 0.38983, 0. Shift 12 video, 3 audio (`VIDEO_SHIFT`, `AUDIO_SHIFT`), unchanged.
- Small pass 896x512 (latent 32x56), learned upscale to latent 84x48 (0.31 s steady), the refine pass draws its
  own noise.

Commits on ltx-rt:

- 131ab76fe28e: the lowest commit with all of the recipe's code (so 3159993419c8 has it). We never rendered a
  first+last-frame two-pass clip on either.
- 68ead95632ea: from here a shape the upscaler cannot run renders one pass with a log line; below it, it raises.
  Given as the lowest to use.
- f08d45a1ebf1: the tree of the 7.10 s.
- 4601c870464c: the tip, recommended. It holds task 1329's two same-output host cuts (ab1329921b92, c03c0c2ef67d;
  4 small + 1 full went 8.058 to 7.788 s). 3 + 1 was not re-timed on it.

Warm: the pipeline's warm-up does not trace the recipe (it never runs the refine pass). In job 738 the first
clip of the recipe took 9.906 s against 7.047 s steady: 63 denoise program-cache misses, the upscaler 2.217 s
against 0.313 s. So one request of the recipe per worker after load.

Sulphur's side, read only (`/home/smarton/sulphur/ltx-server`, `ltx_server/h3.py` at 75349de03): `request_env`
sets and restores the keys around each job; `TWO_PASS_ENV` has sampler lcm and 3 refine forwards; `two_pass_job`
leaves stream clips out today. The stream variant needs sampler euler, 1 refine forward and 3 small forwards.

## Rows told (10 seeds 42-51, same noise)

- 7.10 s a clip against 9.97 s as served; target 8.0 s.
- Hold: fur detail at frames 8 / 24 / 120 1.19 / 1.47 / 1.55 against 1.06 / 1.29 / 1.31; whole-frame flicker
  -10.3%; brightness -5.59 / -5.88 / -6.59 against -5.94 / -6.41 / -7.30 grey levels; pose step at frames 1-2 on
  0 of 10 seeds (served 1); head dip on 4 of 10 in both.
- Miss: fur-window still-pixel flicker +10.9% (1.196 against 1.078, higher on 7 seeds); head travel in frames
  1-8 worse on 6 seeds, better on 3, median +3.1 px.
- Open: VBench on 10 seeds; the background row on a scene with camera motion (task 1351); a person's look.
- Why Euler: with the LCM step the same cut shows a pose jump on seed 44.

Tables and pairs: `/home/smarton/fasth3/private/stream-2pass/` (TABLE-H10.txt, pairs/H31e-s42..51.mp4) and
`/home/smarton/fasth3/private/head-dip-rate/`.
