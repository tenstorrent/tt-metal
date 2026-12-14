#### State 08:14 PST 12-14: vr9's 15 served voice clips with the split off scored for voice likeness, beside vr7's split-on rows (task 1898; read only, no job of ours)

The serving project's driver vr9 (its run 34175) on d35u02 (yyz2-d35u02), finished 07:41 PST: its release
964b5b6884d4 and ltx-rt tree 33060df8d39f (both as vr7), first + last pictures, 10 s 1344x768, the voices of its
run 33347 (`vr/in`). 22 jobs, 0 hangs. **Every row is split off**: each row records its worker's
MINIMAX_H3_AUDIO_T_SHARD=0 (worker 070 for video_216 to video_221, worker 078 from video_222; the serving
project's note fb5537598cb6a678). 15 clips have a voice: 10 LightX2V (h3-fast-r2v, 4 dense forwards: a warm-up
at seed 41, then at seeds 42 to 44 a new male voice, the same male voice again and a new female voice) and
5 ErosMax (h3-10eros-max, weights r1-r2v by its PERF lines, 8 dense forwards: a male voice at seeds 42 to 44, a
female voice at seeds 42 and 43). 7 clips are plain twins with no voice (LightX2V seeds 42 to 44, ErosMax seeds 41
to 44), so vr9 has the plain twin vr7 lacked; it still has no second speaker of the same sex (the voices are two
speakers in 7 cuts each: voice file against voice file 0.71 to 1.00 inside a speaker, -0.02 to 0.06 across).
Clips and rows were read once from `.../ltx-server/tt-project/state/runs/34175/vr9` (read only). The seconds are
the serving project's own measure (its PERF lines and request walls), not timed by us.

Measure: unchanged from task 1894 (`tt-project/t1886/rows1886.py ecapa`, sha256 4bf353afa17e...; ECAPA cosine
against the reference voice, line 0.68, not moved; "span" the loud span of the track, "whole" the whole track;
the mp4's AAC track).

Likeness per voice clip (the column "split-on row of vr7" is task 1894's row for the same seed and voice):

| clip | model | leg | seed | voice | likeness, own voice (span / whole) | the same speaker's other cuts (span) | the other speaker's 7 cuts (span) | plain twin (no voice) against this voice (span) | follows its voice (0.68) | split-on row of vr7 (span) | off minus on | mp4 byte-equal to vr7's | worker / split |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| video_216 | LightX2V | lx-warm-voice-s41 | 41 | female6 | 0.464 / 0.469 | 0.42 to 0.46 | 0.05 to 0.06 | none | no | 0.458 (video_206) | +0.006 | no | 070 / 0 |
| video_217 | LightX2V | lx-male-new-s42 | 42 | male0 | 0.675 / 0.666 | 0.65 to 0.67 | -0.01 to 0.02 | -0.02 (video_226) | no | 0.692 (video_207), 0.692 (video_208) | -0.017, -0.017 | no, no | 070 / 0 |
| video_218 | LightX2V | lx-male-rep-s42 | 42 | male0 | 0.675 / 0.666 | 0.65 to 0.67 | -0.01 to 0.02 | -0.02 (video_226) | no (the mp4 is byte-equal to video_217's) | 0.692 (video_207), 0.692 (video_208) | -0.017, -0.017 | no, no | 070 / 0 |
| video_219 | LightX2V | lx-female-new-s42 | 42 | female0 | 0.511 / 0.519 | 0.50 to 0.53 | 0.02 to 0.03 | 0.06 (video_226) | no | 0.505 (video_209) | +0.006 | no | 070 / 0 |
| video_220 | LightX2V | lx-male-new-s43 | 43 | male1 | 0.690 / 0.686 | 0.67 to 0.69 | -0.01 to 0.03 | 0.12 (video_227) | yes (the serving project's picture check failed: hard cut) | none | n/a | n/a | 070 / 0 |
| video_221 | LightX2V | lx-male-rep-s43 | 43 | male1 | 0.690 / 0.686 | 0.67 to 0.69 | -0.01 to 0.03 | 0.12 (video_227) | yes (the mp4 is byte-equal to video_220's) (the serving project's picture check failed: hard cut) | none | n/a | n/a | 070 / 0 |
| video_222 | LightX2V | lx-female-new-s43 | 43 | female1 | 0.525 / 0.532 | 0.52 to 0.55 | 0.05 to 0.06 | 0.04 (video_227) | no | none | n/a | n/a | 078 / 0 |
| video_223 | LightX2V | lx-male-new-s44 | 44 | male2 | 0.628 / 0.638 | 0.60 to 0.62 | -0.05 to -0.01 | 0.15 (video_228) | no | none | n/a | n/a | 078 / 0 |
| video_224 | LightX2V | lx-male-rep-s44 | 44 | male2 | 0.628 / 0.638 | 0.60 to 0.62 | -0.05 to -0.01 | 0.15 (video_228) | no (the mp4 is byte-equal to video_223's) | none | n/a | n/a | 078 / 0 |
| video_225 | LightX2V | lx-female-new-s44 | 44 | female2 | 0.501 / 0.506 | 0.49 to 0.51 | 0.00 to 0.02 | 0.10 (video_228) | no | none | n/a | n/a | 078 / 0 |
| video_230 | ErosMax | em-male-new-s42 | 42 | male3 | -0.084 / -0.070 | -0.09 to -0.07 | 0.05 to 0.09 | -0.02 (video_235) | no | none | n/a | n/a | 078 / 0 |
| video_231 | ErosMax | em-male-new-s43 | 43 | male4 | 0.179 / 0.175 | 0.18 to 0.19 | 0.00 to 0.02 | 0.17 (video_236) | no | none | n/a | n/a | 078 / 0 |
| video_232 | ErosMax | em-male-new-s44 | 44 | male5 | 0.084 / 0.083 | 0.07 to 0.09 | 0.13 to 0.18 | -0.01 (video_237) | no | none | n/a | n/a | 078 / 0 |
| video_233 | ErosMax | em-female-new-s42 | 42 | female3 | 0.151 / 0.160 | 0.15 to 0.17 | -0.05 to -0.02 | 0.08 (video_235) | no | none | n/a | n/a | 078 / 0 |
| video_234 | ErosMax | em-female-new-s43 | 43 | female4 | 0.286 / 0.289 | 0.28 to 0.30 | -0.02 to -0.01 | 0.03 (video_236) | no | none | n/a | n/a | 078 / 0 |

The plain twins (no voice) against the voice files, as the control "a clip that never heard the voice":

| plain twin | model | seed | against the 7 female cuts (span) | against the 7 male cuts (span) |
| --- | --- | --- | --- | --- |
| video_226 | LightX2V | 42 | 0.02 to 0.06 | -0.03 to -0.01 |
| video_227 | LightX2V | 43 | 0.02 to 0.04 | 0.12 to 0.13 |
| video_228 | LightX2V | 44 | 0.09 to 0.12 | 0.14 to 0.15 |
| video_229 | ErosMax | 41 | 0.05 to 0.07 | 0.04 to 0.05 |
| video_235 | ErosMax | 42 | 0.06 to 0.09 | -0.02 to -0.00 |
| video_236 | ErosMax | 43 | 0.03 to 0.04 | 0.17 to 0.17 |
| video_237 | ErosMax | 44 | 0.06 to 0.10 | -0.03 to -0.01 |

Split on beside split off, same seed and voice, over the three served runs (vr6 scored here with the same call):

| seed | voice | vr6, split on (span / whole) | vr7, split on (span / whole) | vr9, split off (span / whole) |
| --- | --- | --- | --- | --- |
| 41 | female6 | 0.458 / 0.467 (video_189) | 0.458 / 0.467 (video_206) | 0.464 / 0.469 (video_216) |
| 42 | female0 | 0.491 / 0.498 (video_193) | 0.505 / 0.513 (video_209) | 0.511 / 0.519 (video_219) |
| 43 | male1 | 0.640 / 0.641 (video_194) | none | 0.690 / 0.686 (video_220), 0.690 / 0.686 (video_221) |

How far a vr9 clip is from the vr7 clip of the same seed and voice (the files themselves):

| vr9 clip | vr7 clip | seed | voice | mp4 byte-equal | sound: correlation of the two tracks | sound: difference below the signal dB | picture PSNR dB (Y / average / worst frame) | ECAPA clip against clip (span / whole) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| video_216 | video_206 | 41 | female6 | no | 0.4198 | -0.7 | 19.794189 / 21.518384 / 18.156440 | 0.980 / 0.980 |
| video_217 | video_207 | 42 | male0 | no | 0.4093 | -0.7 | 21.092969 / 22.812491 / 18.703604 | 0.929 / 0.930 |
| video_218 | video_207 | 42 | male0 | no | 0.4093 | -0.7 | 21.092969 / 22.812491 / 18.703604 | 0.929 / 0.930 |
| video_217 | video_208 | 42 | male0 | no | 0.4093 | -0.7 | 21.092969 / 22.812491 / 18.703604 | 0.929 / 0.930 |
| video_218 | video_208 | 42 | male0 | no | 0.4093 | -0.7 | 21.092969 / 22.812491 / 18.703604 | 0.929 / 0.930 |
| video_219 | video_209 | 42 | female0 | no | 0.3576 | -1.1 | 19.395708 / 21.122008 / 16.019629 | 0.966 / 0.969 |

The same comparison with vr6 (split on, the same tree, serving release 8497ddc90eac) as the control:

| clip a | clip b | seed | voice | split (a / b) | mp4 byte-equal | sound: correlation of the two tracks | sound: difference below the signal dB | picture PSNR dB (Y / average / worst frame) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vr6 video_189 | vr7 video_206 | 41 | female6 | on / on | yes | 1.0000 | 221.5 | inf / inf / inf |
| vr6 video_189 | vr9 video_216 | 41 | female6 | on / off | no | 0.4198 | -0.7 | 19.794189 / 21.518384 / 18.156440 |
| vr6 video_193 | vr7 video_209 | 42 | female0 | on / on | no | 0.3730 | -1.0 | 18.705499 / 20.433727 / 16.037174 |
| vr6 video_193 | vr9 video_219 | 42 | female0 | on / off | no | 0.3904 | -0.9 | 18.331144 / 20.059310 / 15.871448 |
| vr6 video_194 | vr9 video_220 | 43 | male1 | on / off | no | 0.5505 | 0.5 | 21.900938 / 23.553884 / 13.906705 |
| vr6 video_194 | vr9 video_221 | 43 | male1 | on / off | no | 0.5505 | 0.5 | 21.900938 / 23.553884 / 13.906705 |

Sound of each clip by its own quality (rows1886.py's `sound_stats` on the AAC track; no transcript read):

| clip | voice | RMS dBFS | peak dBFS | clipped samples | noise floor dB | sound active (share of 20 ms windows) | active span s | the voice file's floor dB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| video_216 | female6 | -18.41 | -1.99 | 0 | -70.3 | 79% | 0.75 to 9.85 | -180.0 |
| video_217 | male0 | -18.54 | -1.99 | 0 | -49.5 | 64% | 0.85 to 9.55 | -38.4 |
| video_218 | male0 | -18.54 | -1.99 | 0 | -49.5 | 64% | 0.85 to 9.55 | -38.4 |
| video_219 | female0 | -18.39 | -2.00 | 0 | -65.7 | 71% | 0.75 to 9.90 | -180.0 |
| video_220 | male1 | -18.76 | -1.92 | 0 | -54.5 | 69% | 1.70 to 9.45 | -38.2 |
| video_221 | male1 | -18.76 | -1.92 | 0 | -54.5 | 69% | 1.70 to 9.45 | -38.2 |
| video_222 | female1 | -18.38 | -1.93 | 0 | -65.9 | 72% | 1.25 to 9.90 | -180.0 |
| video_223 | male2 | -18.51 | -1.96 | 0 | -53.0 | 81% | 0.80 to 9.65 | -36.9 |
| video_224 | male2 | -18.51 | -1.96 | 0 | -53.0 | 81% | 0.80 to 9.65 | -36.9 |
| video_225 | female2 | -18.29 | -1.99 | 0 | -62.2 | 70% | 0.70 to 9.90 | -180.0 |
| video_226 | none (plain twin, LightX2V) | -14.67 | -1.76 | 0 | -51.5 | 83% | 1.75 to 10.10 | n/a |
| video_227 | none (plain twin, LightX2V) | -14.10 | -1.82 | 0 | -50.0 | 84% | 0.85 to 10.10 | n/a |
| video_228 | none (plain twin, LightX2V) | -13.19 | -1.84 | 0 | -58.0 | 85% | 1.80 to 10.10 | n/a |
| video_229 | none (plain twin, ErosMax) | -15.95 | -1.86 | 0 | -58.3 | 79% | 1.25 to 9.95 | n/a |
| video_230 | male3 | -15.35 | -1.97 | 0 | -56.2 | 74% | 1.30 to 9.65 | -37.0 |
| video_231 | male4 | -15.30 | -1.92 | 0 | -51.7 | 74% | 1.10 to 10.00 | -36.8 |
| video_232 | male5 | -14.84 | -1.86 | 0 | -53.6 | 75% | 0.50 to 9.55 | -36.9 |
| video_233 | female3 | -15.47 | -1.95 | 0 | -68.3 | 87% | 0.75 to 9.70 | -180.0 |
| video_234 | female4 | -14.78 | -1.94 | 0 | -52.1 | 75% | 0.50 to 10.00 | -180.0 |
| video_235 | none (plain twin, ErosMax) | -15.51 | -1.88 | 0 | -54.3 | 80% | 0.55 to 9.85 | n/a |
| video_236 | none (plain twin, ErosMax) | -14.84 | -1.98 | 0 | -51.2 | 72% | 1.25 to 10.00 | n/a |
| video_237 | none (plain twin, ErosMax) | -14.91 | -1.75 | 0 | -52.8 | 71% | 0.95 to 9.85 | n/a |

Seconds, the serving project's own figures from rows.jsonl (not a measurement of ours):

| clip | model | leg | seed | voice | generate s | forwards s | request wall s | worker |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| video_216 | LightX2V | lx-warm-voice-s41 | 41 | female6 | 19.727 | 5.23 / 2.55 / 2.55 / 2.55 | 26.1 | 070 |
| video_217 | LightX2V | lx-male-new-s42 | 42 | male0 | 13.564 | 2.88 / 2.55 / 2.55 / 2.55 | 14.5 | 070 |
| video_218 | LightX2V | lx-male-rep-s42 | 42 | male0 | 12.418 | 2.85 / 2.56 / 2.56 / 2.57 | 13.4 | 070 |
| video_219 | LightX2V | lx-female-new-s42 | 42 | female0 | 13.194 | 2.88 / 2.57 / 2.56 / 2.57 | 14.1 | 070 |
| video_220 | LightX2V | lx-male-new-s43 | 43 | male1 | 13.189 | 2.88 / 2.57 / 2.57 / 2.58 | 14.1 | 070 |
| video_221 | LightX2V | lx-male-rep-s43 | 43 | male1 | 12.507 | 2.88 / 2.56 / 2.56 / 2.58 | 23.0 | 070 |
| video_222 | LightX2V | lx-female-new-s43 | 43 | female1 | 27.426 | 6.42 / 2.55 / 2.55 / 2.56 | 217.4 | 078 |
| video_223 | LightX2V | lx-male-new-s44 | 44 | male2 | 13.499 | 2.86 / 2.56 / 2.55 / 2.56 | 14.4 | 078 |
| video_224 | LightX2V | lx-male-rep-s44 | 44 | male2 | 12.408 | 2.85 / 2.55 / 2.56 / 2.57 | 13.4 | 078 |
| video_225 | LightX2V | lx-female-new-s44 | 44 | female2 | 13.125 | 2.88 / 2.55 / 2.56 / 2.56 | 14.1 | 078 |
| video_226 | LightX2V | lx-plain-s42 | 42 | none | 16.111 | 5.83 / 2.52 / 2.52 / 2.52 | 25.2 | 078 |
| video_227 | LightX2V | lx-plain-s43 | 43 | none | 12.532 | 2.74 / 2.53 / 2.53 / 2.53 | 13.1 | 078 |
| video_228 | LightX2V | lx-plain-s44 | 44 | none | 12.149 | 2.73 / 2.52 / 2.52 / 2.53 | 12.6 | 078 |
| video_229 | ErosMax | em-warm-plain-s41 | 41 | none | 18.039 | 3.23 / 1.86 / 1.87 / 1.86 / 1.87 / 1.87 / 1.87 / 1.87 | 27.1 | 078 |
| video_230 | ErosMax | em-male-new-s42 | 42 | male3 | 22.186 | 6.31 / 1.91 / 1.91 / 1.92 / 1.92 / 1.91 / 1.92 / 1.92 | 23.2 | 078 |
| video_231 | ErosMax | em-male-new-s43 | 43 | male4 | 17.99 | 2.20 / 1.91 / 1.91 / 1.91 / 1.91 / 1.91 / 1.92 / 1.92 | 18.8 | 078 |
| video_232 | ErosMax | em-male-new-s44 | 44 | male5 | 18.006 | 2.17 / 1.91 / 1.91 / 1.91 / 1.91 / 1.91 / 1.92 / 1.91 | 19.1 | 078 |
| video_233 | ErosMax | em-female-new-s42 | 42 | female3 | 18.041 | 2.19 / 1.91 / 1.92 / 1.91 / 1.92 / 1.91 / 1.92 / 1.92 | 18.8 | 078 |
| video_234 | ErosMax | em-female-new-s43 | 43 | female4 | 18.025 | 2.19 / 1.91 / 1.91 / 1.91 / 1.91 / 1.92 / 1.91 / 1.93 | 18.9 | 078 |
| video_235 | ErosMax | em-plain-s42 | 42 | none | 16.979 | 2.07 / 1.88 / 1.89 / 1.88 / 1.89 / 1.89 / 1.89 / 1.89 | 17.8 | 078 |
| video_236 | ErosMax | em-plain-s43 | 43 | none | 16.986 | 2.05 / 1.89 / 1.89 / 1.89 / 1.89 / 1.90 / 1.90 / 1.89 | 17.6 | 078 |
| video_237 | ErosMax | em-plain-s44 | 44 | none | 17.043 | 2.05 / 1.90 / 1.90 / 1.90 / 1.90 / 1.90 / 1.90 / 1.90 | 22.0 | 078 |

Reading:
- **LightX2V with the split off follows its voice as it did with the split on.** The male voice sits at the line:
  0.675 (seed 42), 0.690 (seed 43), 0.628 (seed 44), so 1 of 3 seeds is over 0.68. The female voice is under it on
  all four clips (0.464, 0.511, 0.525, 0.501), as in vr7. Every clip is clearly its own speaker and not the other
  one: the other speaker reads -0.05 to 0.06 and the plain twins -0.03 to 0.15.
- **Off minus on at the same seed and voice is -0.017 to +0.050, in no one direction.** female6 seed 41 +0.006,
  female0 seed 42 +0.006 (against vr7) and +0.020 (against vr6), male0 seed 42 -0.017, male1 seed 43 +0.050
  (against vr6; vr7 has no row there). Two split-on runs differ by 0.014 at female0 seed 42. The two crossings of
  the line go opposite ways (male0 seed 42: on 0.692, off 0.675; male1 seed 43: on 0.640, off 0.690), so "follows:
  yes or no" for the male voice is spread between renders, not the split. With 4 cells of one clip each this
  rules out a change larger than about 0.05; it does not prove equality.
- **The split-off clips are not byte-equal to the split-on clips; they are different renders of the same scene with
  the same voice.** Sound correlation 0.36 to 0.55, picture PSNR 20 to 24 dB on average, ECAPA clip against clip
  0.93 to 0.98. **These files do not show the split as the cause**, because two split-on runs differ from each
  other just as much: female0 seed 42 (vr6's video_193 against vr7's video_209: sound correlation 0.37, PSNR
  20.4 dB). There the jobs before the clip differ (vr6 had two failed requests and an 11.88 s encoder reload before
  it). A weaker second case, from the workers' PERF lines only: male0 seed 42 as the second job after the same
  warm-up, mp4_md5 0dfc9edb in vr6's video_191 row (that request failed on the serving side and saved no clip)
  against ed16afba for vr7's video_207. The only
  byte-equal pair across runs is the first job of a fresh worker with the split on (vr6's video_189 = vr7's
  video_206, md5 6b0d1d7e). vr9's first job (video_216, the same seed and voice, the same release as vr7) differs
  from that pair, and its PERF lines show a voice-encoder reload (`h3_audio_enc ev=reload`, 1.18 s) that the two
  split-on first jobs do not show. So a served clip is not fixed by seed and voice from one run to the next with
  the split unchanged, and at the one cell where it was, the split-off job differs: the split, the reload that
  came with it or the worker's start may be behind that, and one clip cannot say which. Task 1891's bit-equal
  result is on the voice latents on yyz2-d30u08, not on a served clip.
- Inside vr9 a repeated voice gives the same bytes as its first use (video_217 = 218, 220 = 221, 223 = 224).
- **ErosMax as served does not follow the voice on this scene**: -0.084, 0.179, 0.084 for the male voice and 0.151,
  0.286 for the female voice, and for the male voice no higher than the plain twin of the same seed (-0.02, 0.17,
  -0.01). The jobs did take the reference path (`h3_ref2va_call refs=3`, weights r1-r2v). On record for ErosMax
  with a voice: 0.60 to 0.62 as served and 0.685 / 0.535 / 0.620 on our device, both with the man's pictures
  (the table "Voice match as served" above); this scene has no person in the pictures.
- Sound: no clipped sample in any of the 22 clips, peaks -2.0 to -1.75 dBFS. The LightX2V voice clips are about
  4 to 5 dB quieter than their plain twins (-18.8 to -18.3 against -14.7 to -13.2 dBFS RMS), as in vr7 (-18.4); the
  ErosMax voice clips are at their twins' level (-15.5 to -14.8). On LightX2V the male clips' floor (-55 to -50 dB) is
  higher than the female clips' (-70 to -62 dB), as in the voice files (male about -38 dB, female digital silence).
- Seconds, the serving project's figures, steady rows only: LightX2V generate 13.13 to 13.56 s with a new voice
  (5 rows), 12.41 to 12.51 s with the same voice again (3 rows), 12.15 and 12.53 s plain (video_227, 228). So with
  the split off a new voice costs 0.6 to 1.4 s over the plain twin and a repeated voice -0.1 to +0.4 s. vr7 with
  the split on read 12.45 and 12.60 s for a new voice and 12.52 s repeated: the split-off new voice is 0.5 to
  1.1 s slower than those two rows, all of it outside the forwards (generate minus forwards 2.6 to 3.0 s against
  1.9 to 2.0 s; the forwards are 2.55 to 2.58 s in both). ErosMax: 17.99 to 18.04 s with a new voice (4 rows)
  against 16.98 to 17.04 s plain (3 rows): +1.0 s. Not steady and left out: video_216, 222, 226, 229, 230 (a
  warm-up, a worker start or the first clip after a change of weights).
- The serving project's own picture check failed video_220 = video_221 (male1, seed 43: a hard cut at sampled
  frame 14). vr6's video_194 (the same seed and voice, split on) failed the same check, so the cut is not from the
  split; it is part 2 of task 1891.
- Not measured: a transcript and speech / lip sync (no Whisper in the ECAPA environment on the project host), LUFS.
  No plain twin for LightX2V seed 41. No second speaker of the same sex.

Calls (project root; `D=/home/smarton/fasth3/data/t1898`, `PY=/home/smarton/fasth3/data/ecapa/venv/bin/python`,
`S=/home/smarton/sulphur/ltx-server/tt-project/state/runs`, each under `tt-project/harness/bin/fasth3-cpu`):
- `$PY -I tt-project/t1898/prep1898.py prep $S/34175/vr9 $S/33347/vr/in $S/34134/vr7/clips $D`
- `$PY -I tt-project/t1898/prep1898.py control $S/34025/vr6/clips $S/34134/vr7/clips $S/34175/vr9 $S/33347/vr/in $D`
- `HF_HUB_OFFLINE=1 $PY -I tt-project/t1886/rows1886.py ecapa $D/rows /home/smarton/fasth3/data/ecapa/dl-ecapa`
- `$PY -I tt-project/t1898/prep1898.py table $D`

Files: `/home/smarton/fasth3/data/t1898/likeness1898.json` (sha256 995536041c75...), `rows/ecapa.json` (524 pairs,
sha256 d8933af6e03a...), `tables.md` (sha256 03756aea7ecb...), `jobs.json`, `vr7.json`, `ctl.json`, `snd/*.wav` (the
extracted tracks). Nothing was written into the serving project's folders; no device job ran.

The `clips` folders of vr6, vr7 and vr9 in the serving project's runs were emptied at 08:06:23 PST (all three in the
same second), not by this task: its reads of the clips ended at 08:01 PST and its only command at that time read
rows.jsonl. The scores, the file comparisons and the extracted sound tracks above were made before that; the picture
and byte comparisons cannot be redone from those folders.
