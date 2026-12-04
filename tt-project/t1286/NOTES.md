# Task 1286: two-pass sound, where the full-scale samples sit and why

Read on CPU only, 2026-12-03 17:33-17:50 PST. No device job, no render, no code change, nothing pushed.
An AI reading numbers is not a listen: no person has heard these clips for this task.

## What was read

- The six pair clips (seed 44, ErosMax, hedgehog ex4 start picture) under
  `/home/smarton/fasth3/private/two-pass-shapes/clips/`: `erosmax-10s-1344x768-`, `erosmax-10s-768x1344-` and
  `erosmax-8s-768x768-`, each as `two-pass-f8-s44.mp4` and `one-pass-f6-s44.mp4`. Sound: AAC 192k, 32 kHz stereo.
- The waveform each clip was exported from, saved by task 1253's driver before export:
  `/home/smarton/fasth3/data/t1253/out/v1t/v1t-ex4s-<s>-<size>-<f8-2p|f6-eu>-s44.aud.npy` (float, 32 kHz stereo).
  TABLE-SHAPES.txt's "samples at full scale" were counted on these arrays (`tt-project/t1253/measure1253.py`
  lines 101-103), not on the mp4.
- Task 1236's 10 s 1344x768 two-pass clip `/home/smarton/fasth3/private/two-pass-erosmax/clips/v1t-ex4s-10-f8-2p-s44.mp4`.
- RULE-SHAPES.txt and TABLE-SHAPES.txt (not changed).

## Files of this task

- `snd1286.py`: the read (run: `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1286/snd1286.py`).
- `snd1286.json`: every figure, each full-scale sample with the 5 ms of samples on each side as numbers.
- `env1286.py`: loudness of the first second in both arms, and the fit at the two-sample top.
- Twelve 1 s wav cuts under `/home/smarton/fasth3/private/two-pass-shapes/sound/`: per clip
  `<clip name>-raw-before-export-1s.wav` and `<clip name>-as-exported-1s.wav`. Windows: both 1344x768 10 s and both
  768x1344 10 s clips 0.0-1.0 s; 768x768 8 s two-pass 1.59-2.59 s; its one-pass twin 6.45-7.45 s (its own peak).

## Figures (raw waveform before export | the mp4 decoded)

| clip | peak | true peak dBTP | LUFS | samples >= 0.999 |
| --- | --- | --- | --- | --- |
| 1344x768 10 s two-pass | 1.0 \| 0.9973 | +0.1 \| 0.0 | -12.5 \| -12.5 | 4 \| 0 |
| 1344x768 10 s one pass | 0.9973 \| 0.9935 | -0.0 \| -0.1 | -13.5 \| -13.5 | 0 \| 0 |
| 768x1344 10 s two-pass | 1.0 \| 0.9979 | 0.0 \| -0.0 | -12.9 \| -13.0 | 2 \| 0 |
| 768x1344 10 s one pass | 0.9611 \| 0.9611 | -0.3 \| -0.3 | -12.9 \| -12.9 | 0 \| 0 |
| 768x768 8 s two-pass | 1.0 \| 0.9995 | 0.0 \| 0.0 | -14.2 \| -14.3 | 2 \| 1 |
| 768x768 8 s one pass | 0.7978 \| 0.7964 | -1.9 \| -1.9 | -13.9 \| -13.9 | 0 \| 0 |

No sample is over 1.0 anywhere. The two timed and cold copies of the 1344x768 10 s two-pass waveform equal it
sample for sample.

## Where the samples sit (raw waveform; time, channel, the three samples before, the sample, the three after)

1344x768 10 s two-pass, all in video frame 7, inside the first loud sound of the clip:
- 0.31672 s right: -0.8091 -0.9121 -0.9773 **-0.9990** -0.9680 -0.8824 -0.7588; 0.19 dB over the larger neighbour.
- 0.31716 s right: 0.6741 0.8293 0.9509 **1.0** 0.9792 0.9136 0.8428; 0.18 dB; fit through the neighbours 1.0025.
- 0.32128 s left, 2 in a row: -0.6405 -0.8009 -0.9352 **-1.0 -0.9996** -0.9327 -0.8189 -0.6498; 0.58 dB; fit -1.0047.
- Level around them: -4.4 to -5.1 dBFS rms over 5 ms, -7.4 to -7.6 over 50 ms; 33-38 samples at 0.9 or more and
  270-324 at 0.7 or more within 50 ms. In the mp4 the same samples read 0.9947, 0.9973, 0.9965, 0.9957.

768x1344 10 s two-pass, both left, frame 10:
- 0.44369 s: 0.7731 0.8677 0.9613 **1.0** 0.9920 0.9453 0.8562; 0.07 dB; fit 1.0035.
- 0.44609 s: 0.7934 0.8910 0.9818 **1.0** 0.9733 0.8782 0.7830; 0.16 dB; fit 1.0169.

768x768 8 s two-pass:
- 0.23016 s left, frame 5: 0.8638 0.9483 0.9946 **1.0** 0.9704 0.9051 0.8144; 0.05 dB; fit 1.0017; mp4 0.9995.
- 2.08647 s right, frame 50: 0.6064 0.7279 0.8995 **1.0** 0.9484 0.8032 0.7077; 0.46 dB; fit 1.0007; mp4 0.9473.

Each is the top of an ordinary wave peak in a loud passage: the step to the next sample (0.03-0.10) sits at the
76th to 96th percentile of the steps in the second around it, below the 99th. None stands alone on a quiet passage.

## Cause

- The samples are in the waveform before export, so the export did not make them. The export (clip to int16, AAC
  192k) changes the peak by -0.04 to 0.0 dB on all six and adds no sample at 0.999 or more.
- The sound decoder's vocoder ends with clamp(-1, 1), as H3's reference decoder does
  (`models/tt_dit/models/audio_vae/minimax_h3/decoder_minimax_h3_audio.py` lines 5-16 and 133 at commit 68ead95632ea;
  `vocoder_ltx.py` line 638). A sample at exactly 1.0 is a wave top that reached past 1.0 and was cut there. The fit
  through the neighbours puts the cut at 0.0007 to 0.017 of full scale.
- The two-pass sound has more high tops than its twin at about the same loudness: samples at 0.9 or more over the whole
  clip, two-pass against one pass: 104 against 14 (1344x768 10 s), 66 against 12 (768x1344 10 s), 42 against 0
  (768x768 8 s); whole-clip rms -16.2 against -17.3, -16.4 against -16.4, -17.4 against -17.3 dBFS. The loudest 100 ms
  of the 1344x768 10 s clip (0.3-0.4 s) is -7.8 dBFS two-pass against -9.6 one pass.
- The two arms differ in sampler and steps for sound (two-pass: LCM, 8 steps then 3 refine steps; one pass: Euler, 6
  steps). Which of these makes the higher tops cannot be told from the files: the sound latents and the vocoder's
  output before its clamp are not saved.
- All 18 ErosMax shapes of task 1253: only these three two-pass waveforms reach 0.999. One-pass peaks reach 0.9973,
  0.9931, 0.9924 in three shapes.
- Task 1236's clip: its sound equals task 1253's 1344x768 10 s two-pass clip sample for sample (peak 0.9973 in the
  mp4, no sample at 0.999 or more there; the 4 samples are in the raw waveform).

## Rule ii c

RULE-SHAPES.txt lines 28-29: "c. the clip has the asked number of frames at the asked size, and sound that is present
and not clipped (peak below full scale, not silent);"

- By its letter on the raw waveform, 1344x768 10 s (4 samples, on the list) and 768x768 8 s (2 samples, left off for
  this alone) both fail. The list treats the same finding two ways.
- Proposal to the coordinator, one reading for all shapes: "not clipped" means no run of 3 or more samples in a row at
  full scale in one channel of the waveform. The longest run found is 2. Under it all three clips pass ii c:
  1344x768 10 s stays on the list, 768x768 8 s goes on it (its picture verdict was better), 768x1344 10 s stays off
  for its luma line.
- The other consistent reading is the letter: then 1344x768 10 s, the served shape, comes off the list too.
- Neither the rule nor the list was changed by this task.
