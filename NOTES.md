# Task 2075: 17-frame flicker on still lines (HyperFlow-Flash hedgehog, blx04 job 432)

State at 13:12 PST 12-17 (run 8447). Nothing landed, no code change yet.

## Done (files only)
- Measure `scratch/phase17.py` (region luma, top 15% gradient pixels, RMS of temporal 2nd difference, peaks, lag correlation,
  fold by 17). Regions x0,x1,y0,y1: rail 1190,1326,219,261; reel 620,681,428,462. Run:
  `fasth3-cpu python_env/bin/python scratch/phase17.py <yuv> --size 1344x768`.
- Job 432 control (dense, `/home/smarton/fasth3/data/t2069/out/coarse1/frames/control-s42.yuv`): rail 14/14 peaks on 17k,
  lag-17 0.949, peak 4.24 vs median 2.18; reel 12/14, lag-17 0.853. Coarse: rail 13/14, 0.921; reel 10/14, 0.830.
  Fold: step at every latent boundary (phases 1, 4-5, 8-9, 12-13, 16 ~2.5) and a doubled one at phase 0 (4.24).
- References (rail peaks on 17k of 14 | lag-17): full H3 50 steps 2 | 0.27; HyperFlow 8 serving 3 | 0.23; LightX2V ours 3 | 0.19;
  Console 0 | 0.01; authors' CPU Flash (no voice, 107 f) 0 | 0.08; its device twin (same noise) lag-17 0.61; our Flash no-voice
  t2058 ofd/hfd 14 | 0.975 at a lower level; packet t6 11 | 0.74; packet v6 13 | 0.85. Converted yuv: `/home/smarton/fasth3/data/t2075/refs/`.
- Code read: the 17-frame boundary is the VAE's clip layout (clip_length 17, 5 latents per clip, latent 5i codes frame 17i alone;
  chunk c decodes latents [5c,5c+7) alone, head = frames 17c..17c+16, tail = 5 frames cross-faded into the next chunk; output
  frame 17k is 100% the old chunk's tail[0]). No halo/history/cache; no key for temporal chunking; job 432 ran tile 256, overlap 64,
  chunk-join dither on.
- Raw latents (`scratch/latent17.py`): the 5-latent period is as strong in the authors' latents, so it does not discriminate.
- Task 1254 (run 4634): the authors' VAE alone makes a 17-frame step on a static round trip (R17 1.54-1.73); device decode of
  LightX2V latents matched the authors' VAE (49.7-51 dB, same step), plus a small 17k+3 addition from the 8-bit cross-fade.
- Task 2072: level separates clips, not the presence of peaks. fl2va_bf16 no-voice clips are steady; ref2va_bf16 clips (v6, p6,
  control) are high. Ref2VA weights are a suspect beside the decode.

## Running / next
1. yyz2-d26u08, folder `/home/smarton/fasth3-t2075/` (mine): the authors' fp32 VAE on chunks 0-3 of v6's saved latents
   (`scratch/awin2075.py`, launch `bin/awin26-2075.sh v6 4`, venv of task 1876, VAE weights of task 1917, read only). Latent copy
   log: `/home/smarton/fasth3/data/t2075/log/rsync-lat.log`. Output `out/v6/{regions.npz,luma-all-u8.npy,win.npz,DONE}` -> pull to
   `/home/smarton/fasth3/data/t2075/auth-v6/`, measure against the device decode (job 432 control frames 0-67).
2. Crops of job 432 control at frames 15-19, 32-36 into `/home/smarton/fasth3/private/t2075-phase17/` + SHA256SUMS; look at them.
3. `ttp note "FIRST: ..."`, then `ttp obligation receipt o1133 "<evidence>" --milestone flicker-first` (due 14:00 PST).
4. blx04 broker job (own blx04-submit.sh from the template, device-lint, FASTH3_BLX04_REASON, FASTH3_BLX04_DUE=15:00, -t <= 600):
   decode v6's saved latents as run and with variants, keep head/tail before the blend at seams 17, 34; milestone
   flicker-device-rows due 15:30 PST.
5. Fix behind an off key, CPU tests, before/after job, ROWS note, checks, ponytail, land.
