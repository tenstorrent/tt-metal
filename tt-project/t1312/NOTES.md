# t1312: Mystic 0.25 at 10 s 1344x768 on the two-pass list (user's answer A to ask 3053, message id 3135)

Done 02:04 PST 2026-12-05. CPU only, no device job, no tree change.

- Reading file: /home/smarton/fasth3/private/two-pass-shapes/RULE-SHAPES-READING.txt (sha256 70296f531a87...).
  RULE-SHAPES.txt unchanged (sha256 3448eefafb49...).
- Check (runs1312.py through fasth3-cpu, python_env python -I; output runs1312.jsonl), on the sound saved before
  export, /home/smarton/fasth3/data/t1302/out/v1tm025/v1tm025-ex4s-10-1344x768-f8-2p-s44.aud.npy:
  channel 0 longest run 1 sample (1 sample at 1.0, 2 at 0.999 or more), channel 1 longest run 0. Exported mp4: peak
  0.972, no sample at 0.99 or more. Passes the reading (no run of 3 or more).
- TABLE-SHAPES.txt: dated section appended (lines 724-761; first 723 lines unchanged; sha256 now 2c60dc467cf7...).
- Note to sulphur: 6d6af080cecd4e60 (text: note-sulphur.txt).
- List now, 15 shapes: ErosMax 1344x768 4, 5, 6, 8, 10, 15 s; Mystic 0.25 1344x768 5, 10 s; ErosMax 768x1344 4, 5,
  6, 8 s; ErosMax 768x768 4, 10, 15 s.
- Not done here: ErosMax 768x768 8 s was left off for the sound line alone (task 1286: 2 samples; the longest run in its three clips is 2); under
  the reading it would pass (ii) c too. No order covers moving it; named in the hand-off.
- Kept copy of the checked sound (the t1302 data folder is due for removal 2026-12-11):
  /home/smarton/fasth3/private/two-pass-shapes/sound/mystic-10s-1344x768-two-pass-f8-s44-raw-before-export.aud.npy.
- Machine change ledger: the new result files recorded for blx04 (undo none, kept).
