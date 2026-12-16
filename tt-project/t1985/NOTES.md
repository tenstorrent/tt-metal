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
