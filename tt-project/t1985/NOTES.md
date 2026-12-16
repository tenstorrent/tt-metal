# Task 1985: audio candidate fix as files only (side cut in the voice band, plain mono)

No tree change, nothing at serving, no device job, no render. Order: message id 6681 (owner's agent, 09:54 PST 12-16).

## Lines (the spec's, copied here at 10:12 PST 12-16 before any wav was written, listened to or read by Whisper; never rewritten)
(a) side against mid in 150 Hz-5 kHz at or below full H3's on the same seed.
(b) arm A: side against mid below 150 Hz and above 5 kHz within 0.5 dB of the input.
(c) no sample at or over full scale that the input did not have.
(d) the same words read as on the input.
(e) voice-band energy of the output within 1 dB of the mean of the input's two channels.
Said plainly: the first measure rows (meas1985.py: side/mid, energy, peaks) were printed at 10:08 PST by the command that made the
arms, before this file existed. The lines are the spec's own words, set before the run. A miss is reported with its number.

## Inputs (raw vocoder output, float32 (2, 324000), 32 kHz, 10.1 s; task 1981's FILES note, tt-project/state/runs/7966/progress.md)
- erosmax-fast-s44: /home/smarton/fasth3/data/t1981/out/v1t/audio-p31-s44.npy
- erosmax-fast-s42 (record of task 1422): /home/smarton/fasth3/data/t1422/out/srv/srv-ex4fl-10-f3r1-2e-s42.aud.npy
- erosmax-fast-s43 (extra; record of task 1422; no full H3 at seed 43): .../srv-ex4fl-10-f3r1-2e-s43.aud.npy
- old-10eros-s44 (the only old 10Eros seed): /home/smarton/fasth3/data/t1981/out/q7a/audio-q4-s44.npy
- full-h3-s44, full-h3-s42: /home/smarton/fasth3/data/t1981/out/base/audio-full50-s{44,42}.npy
Missing, reported, not rendered: old 10Eros at seed 42; full H3 at seed 43.

## Files
- arms1985.py: the two arms (make) and their timing (time). meas1985.py: rows in the order's bands. pairs1985.py: wavs + INDEX.txt.
- read1981.py: task 1981's reader, an unedited copy (import of its K-weighting and dB helpers).
- Arms as .npy: /home/smarton/fasth3/data/t1985/arms/<clip>--{raw,sidecut,mono}.npy (+ -left / -right for the per-channel reads).
- Rows: /home/smarton/fasth3/data/t1985/meas.jsonl; reader rows: /home/smarton/fasth3/data/t1981/reads/t1985-*/read.jsonl
- Wavs: /home/smarton/fasth3/private/audio-candidate-fix/ (INDEX.txt)

## Log
- 10:08 PST arms made, meas rows printed (see RESULTS below once filled).
- 10:12 PST wavs and INDEX.txt written; 10:13 PST timing (three repeats of 20 runs); 10:14-10:21 PST word reads on yyz2-c31u02 (18 rows: t1985-pilot, t1985-b1, t1985-b2).

## RESULTS (10:20 PST 12-16)
Old 10Eros has one seed (44). ErosMax fast: seeds 44 and 42 against full H3 of the same seed; seed 43 is an extra with no full H3 twin.
Side against mid in dB on speech frames (task 1981's frames and STFT), in the order's bands. Energy = voice-band (150 Hz-5 kHz) energy
of the output against the mean of the input's two channels. LUFS = BS.1770 over both channels (what a listener gets); the mono-mix
LUFS of task 1981's reader cannot move, since neither arm touches (L+R)/2.

| clip | arm | side/mid 150 Hz-5 kHz | below 150 Hz | above 5 kHz | energy dB | LUFS (change) | peak dBFS | at full scale (new) | flatness 0.3-8 kHz | word error |
|---|---|---|---|---|---|---|---|---|---|---|
| ErosMax fast s44 | raw | -12.5 | -7.3 | -8.0 | 0 | -13.76 | -0.11 | 0 | 0.0014 | 0 |
| | A side cut | -36.5 | -7.3 | -8.0 | -0.24 | -14.09 (-0.33) | -0.39 | 0 (0) | 0.0014 (left, right 0.0016) | 0 (left 0, right 0) |
| | B mono | no side | no side | no side | -0.24 | -14.12 (-0.36) | -0.41 | 0 (0) | 0.0014 | 0 |
| | full H3 s44 | -21.8 | -31.2 | -15.1 | | -15.38 | -2.73 | 0 | 0.0046 | 0 |
| ErosMax fast s42 | raw | -12.5 | -17.3 | -6.9 | 0 | -14.61 | -0.31 | 0 | 0.0017 | 0.043 |
| | A side cut | -33.7 | -17.3 | -6.9 | -0.24 | -14.92 (-0.31) | -1.10 | 0 (0) | 0.0017 (left, right 0.0019) | 0.043 (left 0.043, right 0.043) |
| | B mono | no side | no side | no side | -0.24 | -14.95 (-0.34) | -1.13 | 0 (0) | 0.0017 | 0.043 |
| | full H3 s42 | -22.4 | -25.2 | -9.9 | | -17.58 | -3.54 | 0 | 0.0029 | 0 |
| ErosMax fast s43 (extra) | raw | -13.3 | -8.3 | -8.8 | 0 | -13.50 | 0.00 | 1 | not read | not read |
| | A side cut | -37.3 | -8.3 | -8.8 | -0.20 | -13.77 (-0.27) | -0.17 | 0 (0) | not read | not read |
| | B mono | no side | no side | no side | -0.20 | -13.80 (-0.30) | -0.24 | 0 (0) | not read | not read |
| old 10Eros s44 | raw | -16.5 | -11.2 | -11.5 | 0 | -14.23 | -1.40 | 0 | 0.0024 | 0 |
| | A side cut | -38.6 | -11.2 | -11.5 | -0.10 | -14.36 (-0.13) | -1.63 | 0 (0) | 0.0024 (left, right 0.0025) | 0 (left 0, right 0) |
| | B mono | no side | no side | no side | -0.10 | -14.37 (-0.14) | -1.69 | 0 (0) | 0.0024 | 0 |
| | full H3 s44 | -21.8 | -31.2 | -15.1 | | -15.38 | -2.73 | 0 | 0.0046 | 0 |

Word error is against the 23 spoken words, Whisper on yyz2-c31u02 through task 1981's stage script, unchanged. The reader reads the
mono mix, which is the same signal for raw, arm A and arm B (checked on s44: raw and arm A give the same text and probabilities), so
the row that tests arm A is the read of its left and of its right channel alone. Seed 42's one error is an added word ('we have had
the best'), the same on the raw clip and on both channels of arm A.
The raw clip's own left and right channel read the same text too (s44 0 / 0, s42 0.043 / 0.043, old 10Eros 0 / 0), so on these
clips Whisper does not hear the left/right disagreement in the first place: line (d) shows the arms do no harm to the words, not that
they repair anything. Flatness of one channel: raw 0.0016 (s44), 0.0020-0.0021 (s42), 0.0025-0.0026 (old 10Eros); arm A 0.0016, 0.0019, 0.0025.
Checks: chk1985.py reads the 23 wavs back (rate, channels, length, the silence between a and b, each single wav against its arm to
one 16-bit step): all ok. words1985.py prints the reader rows of the arms.

### The five lines
(a) pass. Arm A: -36.5 against full H3's -21.8 (s44), -33.7 against -22.4 (s42), old 10Eros -38.6 against -21.8. Arm B has no side.
(b) pass. Arm A below 150 Hz: -7.29 against -7.27, -17.32 against -17.27, -11.20 against -11.19 dB; above 5 kHz the same to 0.01 dB.
(c) pass. No new sample at or over full scale on any clip and arm; peaks fall 0.2 to 0.8 dB; s43's one full-scale sample goes.
(d) pass. The same text on the raw clip, on arm A's left and right channel and on the mono mix (arm B), on all three clips.
(e) pass. -0.24 dB (ErosMax s44, s42), -0.20 (s43), -0.10 (old 10Eros), both arms alike. Beside it: the worst third-octave band loses
    1.3 dB at 3.15 kHz on ErosMax (0.6 dB on old 10Eros), the worst 5 % of speech frames 0.6 to 1.2 dB.
No third arm: line (e) passes, and a side scaled to full H3's level would give back only about 0.15 dB in that worst band. Whether an
arm sounds hollow needs ears; this run has none, and says so.

### What the rows do not show
- Both arms leave the mono mix as it is: its flatness (0.0014 to 0.0024 against full H3's 0.0029 to 0.0046), spectrum and words do
  not move. The arms remove the left/right disagreement and nothing else. If the mono mix itself still sounds underwater, neither arm fixes that.
- Arm A's upper edge is 5 kHz as ordered. Above it ErosMax keeps its side: -8.0 dB against full H3's -15.1 (s44), -6.9 against -9.9
  (s42). On speech that range is the s and sh sounds.
- Music or room sound inside 150 Hz-5 kHz narrows as well: the cut takes all side there (to -34 to -39 dB, below full H3's -22), so
  whatever plays in that band is mono; stereo is left only below 150 Hz and above 5 kHz. These clips are speech only, so no row on music.

### Export cost (blx04, one thread through fasth3-cpu, 324000 samples float32 in-process, before the encode; three repeats of 20 runs)
- Arm A: median 11.6 / 14.6 / 12.4 ms (min 10.0, max 22.5). Arm B: 0.19 / 0.19 / 0.17 ms. 1-minute host load 37.9 at the time.
- Beside the export stage of a 10 s clip from records (task 1971, /home/smarton/fasth3/private/gap-table/index.html): 0.27 s.
  Arm A adds about 12 ms to the export of a 10 s clip (0.27 -> 0.28 s, about 4 %); arm B about 0.2 ms. Not a cut.
- reconcile (task 1971's fast stream form, 3 small + 1 full Euler, first + last, 6 clips): text encode 0.04 + picture encode 0.29 +
  denoise 4.32 (set-up 0.12 + 3 small forwards x 0.627 + upscale 0.32 + full forward with its set-up 1.98 = 4.30, residue 0.02) +
  audio 0.06 + decode 1.21 = 5.92; unsplit 0.05; 5.97 s on the device, 2.03 s under the 8.0 s target; export 0.27 on top = 6.24 s.
  With arm A: 6.25 s; the device time does not move.

### Proposal line (no code)
Serving's H3 path does not use our export function (models/tt_dit/utils/video.py:116 _encode_audio): it turns the waveform into PCM
in /home/sulphur/ltx-server/ltx_server/h3.py _pcm (line 1951), where the level lift and limiter already sit (lines 1969-1970), keyed
per mode by AUDIO_LEVEL_DB (line 466). The step would sit there before the lift, as one more per-mode field beside level_db on
H3Audio, on for the distilled modes; about 15 lines for the filter, 5 for the key, plus a CPU test. In our tree it would be a
function beside the pipeline's audio output with a switch in the style of MINIMAX_H3_AUDIO_T_FACTOR (say MINIMAX_H3_AUDIO_SIDE_CUT,
off by default), about the same size.

### Recommendation
Arm A, if Steve's ears confirm it on the pairs. Both arms pass the five lines and are the same inside the voice band; arm A keeps the
stereo outside it for 12 ms. If the s sounds still swish in arm A but not in arm B, raise arm A's upper edge rather than go mono.
If arm B (the mono mix) still sounds underwater, neither arm is the fix: the rest sits in the mono mix, which both leave alone.
