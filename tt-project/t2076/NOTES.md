# t2076 notes (C2S coarse-only speech against dense, HyperFlow-Flash, hedgehog seed 42)

## Final state, 14:20 PST 12-17 (run 8463): all steps done, nothing running
- FIRST note sent about 13:10 PST (saved files of job 432). ROWS note sent 14:11 PST (per-forward table, cause, candidate).
- Device: one blx04 broker job, 451 (13:56:26-13:59:27 PST, exit 0, about 181 s; arms control, coarse, audio4; traced).
  Box hours recorded (`tt-project/harness/bin/fasth3-box-hours`), obligation o1132 progress recorded (not a receipt: the
  order belongs to the C2S code task #2069). No code of this task goes to ltx-rt (`no_push`).
- All rows are signal reads, one seed, not a listen. A recognizer's text judges no word. C2S stays off by default.

## Layout of the sound rows (found late; corrects the earlier word rows)
- 1320 sound rows = voice reference [left 255 | right 255] + target [left 405 | right 405], channel-major stereo
  (packing_ref2va.py `_fill_audio_positions`, packing.py `unpack_audio_tokens`). One row = 25 ms; row k of each half =
  clip time k x 0.025 s.
- WRONG before: rows2076.py took the 810 target rows as 810 frames of 12.5 ms (make 504-526, carrots 526-554,
  instantly 581-635: those are the right channel at 2.5-5.75 s). Its word columns are void; its all-rows, input and
  hand-off reads stand (analyze2076.py reads the waveform in 12.5 ms frames, which is right).
  words2076.py has the right mapping: rows(t0, t1) = [a:b] + [405+a:405+b], a = t0/0.025.
  Words: make 6.30-6.58 s, carrots 6.58-6.93 s, instantly 7.26-7.94 s; first speaker 0-4.0 s; rabbit line 4.2-8.65 s.

## Results (coarse against dense, same start noise; floor of two dense renders = 0)
- Validity: job 451's control and coarse wavs are byte-identical to job 432's; noise hashes equal; metas errors 0.
- (a) forward-1 sound inputs bit-identical across arms (start audio, audio input, prompt embeds, voice rows, timestep).
- (e) the return to the full grid leaves the sound rows untouched (max diff 0.0); full-stage layout equals control.
- Per forward: sound level | v rel all / 0-4 s / make / carrots / instantly | x0 corr make / carrots / instantly
  1 | 1.000 | 0.20 / 0.22 / 0.14 / 0.15 / 0.18 | 0.96 0.96 0.97
  2 | 0.934 | 0.52 / 0.75 / 0.14 / 0.21 / 0.21 | 0.97 0.96 0.95
  3 | 0.729 | 0.74 / 0.94 / 0.95 / 0.77 / 0.49 | -0.01 0.58 0.82
  4 | 0.342 | 0.69 / 0.80 / 0.95 / 0.80 / 0.52 | 0.07 0.51 0.84
  5 | 0.136 | 0.73 / 0.86 / 0.95 / 0.83 / 0.59 | 0.10 0.55 0.85
  6 | 0.045 | 0.75 / 0.91 / 0.97 / 0.84 / 0.61 | 0.11 0.56 0.85
- Earliest divergence: forward 1 (first coarse forward, 20% of the velocity, even over the clip). The first speaker's
  line (0-4 s) parts in forward 2. The rabbit's "make" and "carrots" part in forward 3, the first full-size forward.
- Width pin of the right-channel rows (36.158 dense, 35.654 coarse) excluded: forward 1 v rel left rows 0.2000, right
  rows 0.2000; forward 2 0.5150 against 0.5157.
- Forward 3: picture input differs 5.0% (corr 0.999, even over time), sound input over "make" 4.3%; dense puts the
  "make" syllable there in that forward, coarse keeps the pause. Not separated: picture after the return or changed sound.
- Cause: the sound rows are stepped in the two coarse forwards (level 1.0 to 0.729, 27% of the way) while attending to
  the coarse picture; nothing on the audio side is different or touched.
- Candidate audio4 (my driver's hook only): sound rows held in the 2 coarse forwards, stepped in the 4 full forwards on a
  4-forward grid (1.0, 0.8654, 0.4362, 0.1020). Wav reads: make -12.8 dBFS voiced, f0 257 Hz (coarse -29.8 dBFS
  unvoiced; control -12.5 dBFS, 258 Hz). Final latent corr with dense: make 0.48 (coarse 0.11), carrots 0.82 (0.56),
  instantly 0.94 (0.85), all 0.59 (0.56). Limits: a different render; last 2 s 0.72 where coarse has 0.96; the sound
  gets 4 forwards; picture Y-PSNR against coarse 24-48 dB; needs the owner's agent's listen and seeds 43-44.
- Baseline defects: dense's own speech is poor ("instantly" the same in all arms), peak 1.000 in all three wavs, sign
  text garbled in all three arms.

## Files
- Job output: /home/smarton/fasth3/data/t2076/out/dump1/ ({control,coarse,audio4}-s42.{json,mp4,wav}, dump/<arm>/).
- Saved reads: /home/smarton/fasth3/data/t2076/saved/ (words2076.txt and .json = the corrected word reads; rows2076.txt
  starts with a NOTE that its word columns are wrong; wav2076.txt; dump1.sha256).
- Listening copies and pictures: /home/smarton/fasth3/private/t2076-c2s-speech/ (SHA256SUMS, 24 files).
- Scripts here: drive2076.py, job2076.sh, chain2076.sh, blx04-submit.sh, env2076.yaml (device job); post2076.sh,
  rows2076.py, wav2076.py (post-job reads); words2076.py (corrected word reads), deep2076.py (time profile, positions,
  3-arm spectrogram, frames), pin2076.py (which rows carry the width pin); first2076.py, analyze2076.py, asr2076.py,
  remote2076.sh (saved-file reads of step 1).

## Left for others
- Candidate fix for the C2S code task #2069 (coordinator hands it over): an off-by-default option that holds the sound
  rows through the coarse forwards; renders on seeds 42-44 for the listen.
- Optional isolation arm: coarse picture path with dense's forward-3 sound input, and the mirror.
