# Task 2069: C2S on HyperFlow-Flash (first + last with a voice)

State at 11:13 PST 12-17 (run 8431, after 3 compactions): design done, no code yet.

## Scene (coordinator update 10:58 PST)
Hedgehog first + last + voice packet of task 1870: `/home/smarton/fasth3/data/flash-fl-voice-packet/`
(`fixture/anchor-first.png`, `anchor-last.png`, `voice.wav`, `prompt-served.txt`; arm `v6/`, kit `kit/drive1870.py`).
Seed 42, 243 frames, 1344x768, 6 forwards. Noise hashes to match (meta.json): cond_anchor d53b5df415da332cd106,
video 86f4a49fd5b0211e64e8, audio 0373310fab9b8f55dd36. Prompt: file sha 98462429..., text as sent f5588a0c... (same text).
Control is rendered fresh in the same job (old v6-s42.mp4 predates the voice packing fix).

## Design, step 1 (coarse)
- Key `MINIMAX_H3_FLASH_C2S` = off | coarse | full (unset = off = path untouched; other values raise).
- `pipelines/minimax_h3/c2s_minimax_h3.py`: `c2s_mode`, `coarse_sigmas(s, r) = s / (r - (r - 1) s)`,
  `c2s_restore_rows` = `s*noise + (r-(r-1)s) * U(low - t*P(noise))`, `t = s/(r-(r-1)s)`; P = `lowres_noise_rows`;
  U = zero-pad of the low spectrum with P's Nyquist multipliers so P(U(g)) = g.
- Base hooks (defaults unchanged): `_lowres_keyed()` (ref2va gate L3268), `_lowres_window(scheduler, steps)`,
  `_lowres_handoff(...)` in `_denoise_lowres`.
- Flash overrides: `_lowres_stage` -> (2, h*2/3, w*2/3) on a 6-forward request with references; window with
  coarse sigmas (t, r and Euler interval mapped; packet: 1 -> .9742075862 -> .8772046080; restore at .9146425724);
  audio window unchanged; full anchor blocks come back untouched.
- Job env of task 2064 exports MINIMAX_H3_LOWRES_STEPS=0: C2S must not read that key.

## Step 2 (late local attention)
Authors' Flash file (`hyperflow_h3_flash_transformer.py`) has no C2S/local attention: follow the method text.
Ride `sparse_ring_sdpa` with an own geometric mask (VSA path passes its own uint32 mask; Sol's `base` band in
`sol_prepass.py` is 1-D raster). Keep >= 1 block per ring iteration per Q row. Add a per-forward dispatch log.

## Job form
Copy `tt-project/t2058/job2058.sh`, `drive2058.py`, `blx04-submit.sh`; build `/home/smarton/fasth3/data/builds/91b739f8f40b`.

## Next step
Write the module, hooks, overrides and `tests/models/minimax_h3/test_c2s_minimax_h3.py`; commit; driver + job; submit.
