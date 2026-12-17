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

## State 13:20 PST 12-17 (run 8447, after the 4th compaction)

Done since the last block:
- `scratch/phase17.py` now also prints the plain second-difference rows (`d2_17k`, `d2_other`, `seam_ratio`, the owner's
  agent's row), `--frames N`, `--brief`. `scratch/crops2075.py` makes the frame and frame-difference crops.
  `scratch/cmp2075.py` sets the authors' decode (regions.npz of awin2075.py) beside the device yuv of the same latents.
- Brief table (rail | reel: peaks on 17k of 14, lag17, d2@17k, d2 other, seam ratio):
  control-s42 raw 14, .949, 1.945, 1.034, 1.88 | 12, .853, 3.766, 1.701, 2.21
  coarse-s42 raw 13, .921, 2.403, 1.171, 2.05 | 10, .830, 4.272, 1.892, 2.26
  authors-cpu-flash-s42 (107 f) 0, .084, .067, .068, 0.99 | 2, -.065, .191, .093, 2.04
  ours-fl107-s42 (device twin) 6, .613, .336, .120, 2.81 | 5, .645, .625, .315, 1.98
  console-lx-t2058-s42 0, .011, .457, .300, 1.52 | 2, .019, .929, .411, 2.26
  console-lx-ttc-s42 4, .065, .319, .095, 3.34 | 4, .050, .767, .345, 2.23
  flash-t6-s42 11, .741, .523, .134, 3.89 | 5, .194, .627, .344, 1.82
  flash-v6-s42 mp4 13, .848, 1.135, .434, 2.62 | 10, .838, 2.852, 1.131, 2.52
  fullh3-50-s44 2, .271, .124, .056, 2.20 | 3, .170, .128, .093, 1.39
  hf8-default 5, .204, .221, .142, 1.55 | 0, .023, .999, .778, 1.28
  hf8-serving 3, .225, .158, .137, 1.16 | 4, .332, .814, .470, 1.73
  hf8-t1712 3, .278, .232, .103, 2.25 | 5, .057, .514, .261, 1.97
  lx4-t1712 3, .188, .174, .079, 2.21 | 4, .023, .406, .193, 2.10
- Reading: the 17k/other ratio is 1.2-3.9 in every clip (the VAE layout's own step, task 1254). Job 432's control and v6
  differ in LEVEL: still lines change 3-8 times more at all frames, so the usual factor shows. mp4 halves the level.
- Raw latent per-phase levels do not separate voice latents from the authors' no-voice latents: no evidence either way.
- Crops of job 432's control are in /home/smarton/fasth3/private/t2075-phase17/ (frame 17 and 34 jump and jump back).
- Authors' VAE on v6's latents: started 13:18 PST on yyz2-d26u08, `/home/smarton/fasth3-t2075/out/v6/` (4 chunks, frames
  0-67; array sha256 checked cb2847b5...). When `out/v6/DONE` exists: copy `scratch/cmp2075.py` to `bin/`, pull
  `out/v6/regions.npz` (small) and run `cmp2075.py regions.npz /home/smarton/fasth3/data/t2069/out/coarse1/frames/control-s42.yuv`
  here through fasth3-cpu. NOTE: v6 (task 1870, tree bd5ff4ccf50e) and job 432's control share model, inputs and noise
  (task 2072: first 3 s frame-identical), so the control's raw frames are the device decode of (nearly) these latents.

Next: FIRST note (due 14:00 PST) + `ttp obligation receipt o1133 ... --milestone flicker-first`; SHA256SUMS in the
private folder; the blx04 broker job of step 2 (decode v6's saved latents as run and with variants; ref2va_bf16 with no
reference); rows by 15:30 PST (`--milestone flicker-device-rows`).

## State at 13:30 PST 12-17 (after compaction 5)

- FIRST note sent (in the run's progress.md) and milestone flicker-first receipt filed at about 13:26 PST.
- Authors' VAE on v6's latents runs on yyz2-d26u08 (pid 2384519, `/home/smarton/fasth3-t2075/`, 4 chunks = frames 0-67).
  About 35 s a TILE, 28 tiles a chunk: 16+ min a chunk, more under the box's load. First chunk not done at 13:29 PST.
  Probe: `timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d26u08 'test -e /home/smarton/fasth3-t2075/out/v6/DONE'`.
  Then pull only `out/v6/regions.npz` and run `scratch/cmp2075.py regions.npz /home/smarton/fasth3/data/t2069/out/coarse1/frames/control-s42.yuv`
  through fasth3-cpu (check the RGB scale of regions.npz first). Remove `in/` and `out/` there when finished.
- Next: the device job with the decoder alone (kit in `tt-project/t2075/`, outputs in `/home/smarton/fasth3/data/t2075/`):
  v6's latents decoded as job 432 ran (yuv420, overlap 64), overlap 32, raw clips kept before the blend so the joins are
  redone on the host, and the same decoder on the authors' no-voice latents. Rows due in chat by 15:30 PST
  (`ttp obligation receipt o1133 "<evidence>" --milestone flicker-device-rows`).
- Then: a ref2va_bf16 render with no reference, latents kept (coordinator update 13:06 PST), if the decoder is cleared.

## State at 13:45 PST (device chain launched)

- Kit: `tt-project/t2075/` (drive2075.py, job2075.sh, env2075.yaml, job-*.spec, blx04-submit.sh, chain2075.sh), copied to
  `/home/smarton/fasth3/data/t2075/kit/`. Chain launched 13:44 PST under `ttp detach chain2075` (run 8447):
  state `kit/chain2075.state`, log `kit/chain2075.log`, done marker `kit/chain2075.done`, `kit/chain2075.dec1|float1`.
- Phase dec1 (out `/home/smarton/fasth3/data/t2075/out/dec1/`): arms v6-asrun, au-asrun, v6-ov32, v6-shift1, v6-hifi4,
  v6-gather, v6-neighbor; per arm `<arm>.yuv`, `<arm>.json`; asrun and ov32 also `<arm>-clips.npy` (raw 28-frame clips
  before the host join). Phase float1 (out `.../out/float1/`): v6-float (`.yuv` luma only, `-regions.npz` with
  head/tail parts before the join and the joined output for both regions).
- Next, on the host (fasth3-cpu, one at a time): (1) `cmp` v6-asrun.yuv against job 432's control-s42.yuv (frame equal?);
  (2) `scratch/phase17.py <arm>.yuv --size 1344x768 --brief` for each arm (au-asrun and shift1 take `--frames`);
  (3) joins redone from `v6-asrun-clips.npy` (head = clip[3:20], tail = clip[23:28]): as run must reproduce the yuv;
  nearest; frame 17k from the new head; hard switch at 17k+5; (4) tail/head against neighbours at joins 17 and 34;
  (5) PSNR of au-asrun against the authors' export; (6) crops to the private folder + SHA256SUMS; (7) rows note in
  chat, `ttp obligation receipt o1133 "<evidence>" --milestone flicker-device-rows` (due 15:30 PST).
- Authors' VAE on yyz2-d26u08 still running (probe in the section above).

## State at 13:48 PST (chain waits its turn on blx04; t6 arm and the read script added)

- The chain `chain2075` (run 8447, `ttp detach`) is still refused at submit: task 2073's job 449 waits on
  blx04 (one FastH3 job at a time). It retries every 90 s for 90 min. Nothing to fix.
- New arm `t6-asrun` in dec1 (second in the order): t6's latents
  (`/home/smarton/fasth3/data/flash-fl-voice-packet/t6/dump/vae-latent.npy`, the twin WITHOUT the voice,
  first + last pictures, `fl2va_bf16`, same job chain as v6) through the same decoder and settings.
  With v6-asrun and au-asrun it gives the cheapest split: same decoder, three latent sets
  (voice form on ref2va_bf16; no-voice twin on fl2va_bf16; the authors' CPU latents).
- `tt-project/t2075/read2075.sh` (copy at `/home/smarton/fasth3/data/t2075/kit/read2075.sh`, measure
  scripts at `kit/scratch/`): all host reads in one call, each through fasth3-cpu, each kept in
  `/home/smarton/fasth3/data/t2075/out/reads/<read>.txt`, skipped when there; the rows are joined in
  `/home/smarton/fasth3/data/t2075/out/rows2075.txt`; crops of v6-asrun, t6-asrun, au-asrun, v6-ov32,
  v6-float go to `/home/smarton/fasth3/private/t2075-phase17/` and SHA256SUMS is rewritten.
  Next wake: run it (again, it only does what is missing), read rows2075.txt, LOOK at the crops,
  then the rows note and `ttp obligation receipt o1133 "<evidence>" --milestone flicker-device-rows`
  (due 15:30 PST).
- d26u08: the authors' VAE on v6's latents, 4 windows, ends about 14:18 PST; then pull
  `out/v6/regions.npz`, `scratch/cmp2075.py <regions.npz> /home/smarton/fasth3/data/t2075/out/dec1/v6-asrun.yuv`,
  remove `in/` and `out/` there.
- How to read the three asrun arms: if t6-asrun and au-asrun are steady (rail d2 other about 0.1-0.3 raw)
  and v6-asrun repeats job 432 (rail 1.03 / 1.95 at 17k), the decoder is cleared and the level comes with
  the latents of the voice form. Then the open split is ref2va_bf16 weights against the voice rows: a
  ref2va_bf16 render with no reference, latents kept (a pipeline job; not in the packet).

## State at 13:53 PST (hand-off as waiting)

- Wait probe: `/home/smarton/fasth3/data/t2075/kit/probe2075.sh` (passes on `out/dec1/complete-dec1` or
  `failed-dec1`, on the chain's rc file, or at 14:55 PST 12-17 so the rows due 15:30 PST are written
  from whatever is there).
- `read2075.sh` now also pulls the authors' VAE region crops from yyz2-d26u08 once its DONE file is
  there (`out/authors-v6-regions.npz`) and runs `cmp2075.py` on them (check the RGB scale of the npz on
  first use before trusting the PSNR rows). After that pull: remove `/home/smarton/fasth3-t2075/in` and
  `out` on yyz2-d26u08.
- Code read of job 432's tree (subagent, file:line in the hand-off): the voice goes on the audio stream
  only; the picture latents have the same length (72) and the same pinned first/last rows in both forms;
  the picture and sound rows start Na_ref later on the time axis (no change of spacing). Decode side:
  tile overlap is 32 only for listed fl2va first + last jobs, ref2va gets 64 (policy.py:567-593); only
  fl2va passes `keep_color` and `step_cache_default`; fl2va stretches the first picture, ref2va crops
  it to fill. So the steady no-voice clips of ours were decoded with overlap 32 and job 432 with 64:
  arm `v6-ov32` against `v6-asrun` tests exactly that, `t6-asrun` tests t6's latents at 64.

## State at 14:35 PST (run 8466): decoder cleared, the export decides what reaches the file

Rows are `peaks on 17k of 14, lag-17, d2 at 17k / elsewhere`, rail | reel, `phase17.py --brief`.
Raw frames and mp4-decoded frames are not comparable: say which one a row is.

- Device jobs done: blx04 453 (14:00-14:02 PST; v6, t6, au as run, ov32, hifi4, gather, neighbor, shift1)
  and 456 (14:04-14:05 PST; float). Box seconds recorded (120 + 90).
- Decoder cleared. Raw: v6-asrun 14, 0.949, 1.945/1.034 | 12, 0.853, 3.766/1.701 (byte-equal to job 432's
  control-s42.yuv); t6-asrun 14, 0.963, 1.341/0.708 | 9, 0.570, 1.725/1.019; au-asrun (107 f) 6, 0.924,
  1.433/0.788 | 6, 0.933, 2.473/1.145; the authors' own lossless frames of the same latents
  (`relay/ref-fl-s42-f4/frames/*.png`) 6, 0.934, 1.438/0.792 | 6, 0.886, 2.362/1.145; our device decode
  against those frames: luma PSNR mean 51.55 dB, min 50.70 dB. No decoder setting moves it (ov32, hifi4,
  gather, neighbor, float; host re-joins under 5%). `v6-shift1` breaks the decode (77.3 / 84.4): not an arm.
- Correction of the FIRST note: "the authors' CPU Flash clip is steady (0.067 | 0.068)" was its mp4 (crf 17,
  medium-like). Its lossless frames carry the step (1.438 / 0.792 on the rail).
- Latents (`scratch/lat2075.py`): the step into latent frame 5i is about 2x the other phases in all three
  sets (v6 2.15 rail / 1.98 reel; t6 2.00 / 1.84; authors' 2.01 / 1.77): the model's group layout.
- Other forms, raw, same picture: LightX2V 4 (t1460, reel only, its rail moves) reel 12, 0.889, 3.164/1.495;
  Flash start-only (t1445) 13, 0.950, 1.222/0.717 | 9, 0.393, 1.743/1.031. The voice form is 1.45x (rail)
  and 2.2x (reel) its no-voice twin at 17k.
- Export (`scratch/enc2075.sh`, ffmpeg libx264 on the raw frames; `out/enc/*.txt`), v6:
  ultrafast crf 20 (tree default) 12, 0.810, 1.121/0.432 | 8, 0.811, 2.820/1.127 (= the delivered mp4);
  veryfast + zerolatency crf 17 (the settings found in served clips: bframes 0, mbtree 0) 10, 0.804,
  0.826/0.363 | 10, 0.805, 2.609/1.068; same with nr=300 or nr=1000: unchanged (rejected);
  superfast crf 20 9, 0.468, 0.518/0.232 | 9, 0.697, 2.162/0.746; veryfast crf 17 5, 0.168, 0.290/0.203 |
  5, 0.379, 1.451/0.614; veryfast crf 20 2, 0.260, 0.110/0.112 | 2, -0.153, 0.528/0.376; veryfast crf 23
  1, 0.322, 0.045/0.068 | 2, -0.150, 0.201/0.217; medium crf 23 4, 0.218, 0.195/0.155 | 1, 0.420, 0.949/0.538.
  So the lookahead with mbtree (plain veryfast and slower) drops the small step on still areas; the
  zero-latency forms pass it whatever the preset.
  t6: ultrafast crf 20 11, 0.751, 0.529/0.139 | 7, 0.249, 0.721/0.348 (= its delivered mp4); veryfast +
  zerolatency crf 17 8, 0.636, 0.291/0.098 | 4, 0.038, 0.469/0.274; veryfast crf 23 0, -0.050, 0.008/0.024 |
  1, -0.059, 0.030/0.047. LightX2V 4 raw: ultrafast crf 20 reel 9, 0.822, 2.398/0.957; veryfast +
  zerolatency crf 17 reel 8, 0.735, 2.117/0.890; veryfast crf 23 reel 3, -0.088, 0.337/0.211.
- Before / after with the tree's own export (`scratch/export2075.py`: `export_video_audio_yuv` on
  v6-asrun.yuv + job 432's sound; `out/exp/v6-export.txt`, `v6-export-crf17.txt`, mp4s beside them):
  default (ultrafast crf 20, 6.09 MB) 13, 0.834, 1.136/0.435 | 10, 0.837, 2.861/1.136, luma PSNR to raw
  46.01 dB; `LTX_EXPORT_PRESET=veryfast` (crf 23, 1.02 MB) 1, 0.185, 0.048/0.067 | 3, -0.128, 0.234/0.223,
  41.86 dB; + `LTX_EXPORT_CRF=20` (1.64 MB) 2, 0.197, 0.107/0.110 | 4, 0.049, 0.650/0.386, 43.54 dB;
  + `LTX_EXPORT_CRF=17` (2.74 MB) 5, 0.218, 0.286/0.199 | 5, 0.265, 1.498/0.625, 45.12 dB.
  Sound packets sha256 1509ce0930d56607ba04060cf7697307d1805efd48769ca4d355a65dc4a863a0 in all four
  (decoded sound 92f5aba6495301c6...): the sound is byte-equal.
  The key exists on ltx-rt and is off by default; `test_ltx_export_latency.py` pins it (4 passed, run with
  `--noconftest`; the repo conftest needs a ttnn the shared build lacks: `ttnn.comparison`).
  So no code change and no device job for the fix: the frames are byte-equal to job 432's.
- Look (crops `export-{default,veryfast23,veryfast17}-{rail,reel}.png`): default shows block-shaped speckle
  along the rail's edges at f17, f18, f34, f35 and almost nothing at f15, f16; veryfast 23 is nearly black in
  all difference pictures; veryfast 17 still shows bright line-shaped changes on the reel at f17.
- Not known: whether serving encodes with the tree's export or its own (served files: x264 core 163,
  veryfast-like, zero latency, crf 17; the tree's export writes core 165); HyperFlow 8 raw frames on this
  picture (its served clip reads 3, 0.225, 0.158/0.137 | 4, 0.332, 0.814/0.470 after serving's encoder);
  why the voice form's latents step more than the twin's. No export time measured (not allowed here).

## State at 14:45 PST (run 8466): ROWS note sent, last proof cell in, hand-off

- ROWS note sent 14:40 PST (text: `tmp/rows-note.txt`; its first line says 14:50 PST by mistake, corrected by a note).
  Receipt for milestone flicker-device-rows and a progress entry recorded on o1133.
- Authors' fp32 VAE on CPU on v6's latents (frames 0-67, yyz2-d26u08): the 46.7 MB regions.npz did not cross the link
  (stalled at 27 MB), so the host reduced it to luma (`/tmp/t2075-reduce.py`, the same to_y as cmp2075.py; RGB scale
  0..1, min -0.028, max 0.958) and `scratch/cmpy2075.py` compares that with the device frames:
  rail d2 at 17k 2.155 / elsewhere 1.032 (device 2.146 / 1.060), PSNR device to authors at 17k 52.23 51.47 51.59 dB,
  other frames median 51.32, min 49.08; reel 3.252 / 1.627 (device 3.242 / 1.657), at 17k 50.38 50.77 50.85 dB, others
  median 50.22, min 45.42.  File `/home/smarton/fasth3/data/t2075/out/authors-v6-regions-y.npz`
  (sha256 1c483c866066afdf9572b4126c0e0b0909f8eb1fe30e276e8c70e6922959ed2e), rows `out/reads/authors-vae-on-v6.txt`.
  Crops `authors-vae-v6-{rail,reel}-diff.png` (`scratch/cropy2075.py`; top row authors, bottom row device, frames
  16 17 18 19 34 35): both rows look the same, quiet at 16 and 19, thin changes on the edges at 17, 18, 34, 35.
- `/home/smarton/fasth3-t2075` on yyz2-d26u08 removed (306 MB, all mine); no ledger entry existed for it.  The kit's
  `read2075.sh` step authors-vae-on-v6 can no longer pull regions.npz: use the luma file above.
- No code change: the opt-in key exists on ltx-rt (`LTX_EXPORT_PRESET=veryfast`, `LTX_EXPORT_CRF`), its test passes.
- Next step: none in this task.  Follow-ups in result.json (why the voice form steps more; HyperFlow 8 raw frames;
  a frames-side opt-in only with the owner's yes).
