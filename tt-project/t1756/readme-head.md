# ErosMax reference jobs with sound: the card's ref2va orthfix file against the served v1t file

Task 1756 (https://github.com/tenstorrent/tt-metal/tree/fasth3-opt/tt-project/t1756), 2026-12-13.

- Files compared: `v1t.safetensors` (served for ErosMax today) and the card's
  `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix.safetensors` (40222934056 bytes, sha256 de05ba91...9c3b, from
  https://huggingface.co/TenStrip/10Eros-Max).
- Jobs: reference jobs with sound as served (6 forwards, one pass, 10 s, 1344x768), seeds 42, 43, 44, the same start
  noise for both files, ltx-rt tree 3dba04a274bc, box yyz2-d30u08, two device jobs (man-1, woman-1).
- Pairs: `pairs/<picture>-<arm>-s<seed>.mp4`, 18 files. Left half: v1t. Right half: the card's file.
  picture: `man`, `woman`. arm: `anc` no sound reference, `va` voice A (male), `vb` voice B (female).
  Each pair plays twice (20 s): first with the sound of the LEFT clip, then with the sound of the RIGHT clip.
  The yellow line at the bottom says whose sound plays. sha256 of the pairs: `pairs.sha256`.
- Reference recordings to compare the voices by ear: `../set/voiceA-ref.wav` (male), `../set/voiceB-ref.wav`
  (female); the spoken line: `../set/line.txt`.
- The four combinations: man-male `man-va-*`, man-female `man-vb-*`, woman-female `woman-vb-*`,
  woman-male `woman-va-*`. `*-anc-*` are the clips without a sound reference (picture and seconds lines only).
- Single clips, sound arrays and measure rows: /home/smarton/fasth3/data/voice-cardfile/ (`out/<picture>-<file>/`,
  `read/`, `vbench/`, `table-all.md`, `verdict.json`).

The per-seed table follows (made by `tt-project/t1756/table1756.py`, no model in the loop).

