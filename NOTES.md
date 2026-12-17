# Task 2069: C2S on HyperFlow-Flash (first + last with a voice)

State at 11:18 PST 12-17 (run 8431, after 4 compactions): design done, packet CPU check passed, no code yet.

## Scene (coordinator update 10:58 PST)
Hedgehog first + last + voice packet of task 1870: `/home/smarton/fasth3/data/flash-fl-voice-packet/`
(`fixture/anchor-first.png`, `anchor-last.png`, `voice.wav`, `prompt-served.txt`; arm `v6/`, kit `kit/drive1870.py`).
Seed 42, 243 frames, 1344x768, 6 forwards. Noise hashes to match (meta.json): cond_anchor d53b5df415da332cd106,
video 86f4a49fd5b0211e64e8, audio 0373310fab9b8f55dd36. Prompt: file sha 98462429..., text as sent f5588a0c... (same text).
Control is rendered fresh in the same job (old v6-s42.mp4 predates the voice packing fix).

## Design, step 1 (coarse)
- Key `MINIMAX_H3_FLASH_C2S` = off | coarse | full (unset = off = path untouched; other values raise).
- `pipelines/minimax_h3/c2s_minimax_h3.py`: `c2s_mode`, `coarse_sigmas(s, r) = s / (r - (r - 1) s)`,
  `fourier_resize` (torch port of the packet's separable real Fourier `resize_basis`; differs from the tree's
  `lowres_noise_rows` at one corner Nyquist bin, so C2S uses its own for start noise and restore),
  `c2s_noise_rows`, `c2s_restore_rows` = `s*noise + gain*R_up(low - t*R_down(noise))`, `t = s/(r-(r-1)s)`,
  `gain = r/(1+(r-1)t)`.
- Base hooks (defaults unchanged): `_lowres_keyed()` (ref2va gate L3268), `_lowres_noise(video_rows, video_shape)`,
  `_lowres_window(scheduler, steps)`, `_lowres_handoff(...)` in `_denoise_lowres` (L4951, L4955, handoff call).
- Flash overrides: `_lowres_stage` -> (2, h*2/3, w*2/3) on a 6-forward request with references; window with
  coarse sigmas (t, r and Euler interval mapped; packet: 1 -> .9742075862 -> .8772046080; restore at .9146425724);
  audio window unchanged; full anchor blocks come back untouched.
- Job env of task 2064 exports MINIMAX_H3_LOWRES_STEPS=0: C2S must not read that key.

## Coordinator update 11:11 PST (acked)
- ltx-rt-mac's packet `/home/smarton/work/ltx-rt-mac/t543/run2917/c2s-inputs` (read only) is the reference for the
  transition and schedule; four hashes checked, match. Copy: `/home/smarton/fasth3/data/t2069/packet-copy` (read-only).
- CPU check before the first device job: DONE 11:13 PST, passed. Record `/home/smarton/fasth3/data/t2069/packet-check/result.txt`
  (interpreter python_env 3.10.19, numpy 1.26.4, scipy 1.15.3; package list sha256 caebe903ed18...; command and cwd inside).
- Thread notes to ltx-rt-mac: `ttp note --reply d78e3f3d5f85a3c6 "..."` (fallback `--reply 342856cd46f8b8bb`), first line
  names thread 342856cd46f8b8bb: (a) acceptance now [SENT? see below], (b) with FIRST, (c) with ROWS, (d) on a blocker.
- 'No duplicate render': the control of the coarse job is reused for the full pair if inputs, noise, settings are equal.
- Obligation o1132: `ttp obligation progress o1132 "<evidence>"` every 2 h; milestone coarse-pair due 14:00 PST:
  `ttp obligation receipt o1132 "<evidence>" --milestone coarse-pair` after the FIRST note and thread note.
- Message 7176 vs packet: 'both video endpoints' = both sigma endpoints (t, r) AND both picture anchors: do both.

## Step 2 (late local attention)
Authors' Flash file (`hyperflow_h3_flash_transformer.py`) has no C2S/local attention: follow the method text.
Ride `sparse_ring_sdpa` with an own geometric mask (VSA path passes its own uint32 mask; Sol's `base` band in
`sol_prepass.py` is 1-D raster). Keep >= 1 block per ring iteration per Q row. Add a per-forward dispatch log.

## Job form
Copy `tt-project/t2058/job2058.sh`, `drive2058.py`, `blx04-submit.sh`; build `/home/smarton/fasth3/data/builds/91b739f8f40b`.

## Next step
Write the module, hooks, overrides and `tests/models/minimax_h3/test_c2s_minimax_h3.py`; commit; driver + job; submit.
