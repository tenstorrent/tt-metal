# t1808 notes (Flash with a voice: alone and with a start picture only; why the sound is loud; marked sheet)

Measure and read only; no code for ltx-rt (`no_push`). Times are PST of 12-13. Run 7125.

## State at 18:50 PST (final of run 7125)

- Rules, each committed before its clips: `RULE.txt` (commit c4597c438c59, 18:02 PST; its head line says 18:06, the
  commit time is the true one) and `RULE-a2.txt` (commit 29766ab0c201, 18:20 PST; head line says 18:26).
- All four device jobs ran on yyz2-d30u08 under the box lock, rc 0: t1808-vref-1 (18:09-18:11), t1808-vfl-1
  (18:11:33-18:14:38), t1808-vpic-1 (18:20:49-18:23), t1808-sheet-1 (18:25:05-18:27:36). 511 s of device time, recorded
  with `bin/fasth3-box-hours`. No device job is left.
- Sound reads (likeness, words, LUFS) ran on yyz2-c31u02: labels t1808-v1 (b, at, bt) and t1808-v2 (a2), rc 0.
- Picture reads `read1808v` and `read1808s` ended rc 0 (18:35 PST), pulled to `read/{voice,sheet}/`.
- Coordinator update 18:25 PST: the box is ours until 20:40 PST (spec said 19:10); `read1808.sh` stops itself at 20:38.
- Ledger: 10125 (yyz2-d30u08: out/t1808, in/t1808, bin/*1808*, jobs/job-t1808-* under /mnt/raid/smarton/fasth3-t1793),
  10136 (yyz2-c31u02: clips/t1808-*, work/measure-t1808-*, work/measures-t1808-* under the same folder name).
- Notes posted: FIRST (18:09), WHY (18:34), ROWS flash + voice alone, ROWS flash sheet marked, PATHS (18:39-18:40).
- Page: dated section "task 1808" appended to `/home/smarton/fasth3/private/flash-ref-weights/ROWS.md`.
- Hand-off: `mkresult1808.py <result.json>` writes it from the rows on record.
- Sheet cell's flicker against its twin (RULE.txt:57): reader set `sheetf` (commit 07852f4f3204), detached as
  `read1808f` (`tt-project/state/runs/7125/read1808f.{log,rc}`), ran 18:44 PST after task #1809's device job, rc 0; pulled to
  `read/sheetf/`. Its line went out as a note (18:47 PST) and into ROWS.md.

## Results

Same noise on every arm and seed as task 1793 (hooked true; video / audio hash s42 86f4a49f / 0373310f, s43 bf2f6280 /
a3d9e75b, s44 66c38c4a / 71125d39). Line for the voice: likeness >= 0.68.

| arm | what | likeness s42/43/44 | held | wer | LUFS | peak | seconds | padded |
|---|---|---|---|---|---|---|---|---|
| a | voice only | refused before any forward | - | - | - | - | - | - |
| a2 | voice + the speaker's picture as plain reference | 0.518 / 0.579 / 0.563 | 0 of 3 | 0.0 / 2.64 / 2.36 | -12.46 / -12.70 / -12.23 | 1.0 | 15.63 / 15.35 / 15.38 | 76001 -> 76800 |
| b | voice + start picture | 0.525 / 0.557 / 0.583 | 0 of 3 | 0.0 / 2.0 / 3.09 | -11.02 / -11.72 / -13.4 | 1.0 | 15.70 / 15.40 / 15.34 | 76001 -> 76800 |
| c (1793) | voice + start + last | 0.614 / 0.589 / 0.508 | 0 of 3 | 1.45 / 0.27 / 3.0 | -12.3 / -10.6 / -12.4 | 1.0 | 17.06 | 78025 -> 79872 |
| at | prompt only (twin of a, a2) | -0.129 / 0.026 / -0.027 | - | 0.0 / 1.18 / 1.55 | -16.56 / -15.85 / -16.43 | 0.82 / 1.0 / 0.82 | 14.13 / 14.05 / 14.03 | 73462 -> 73728 |
| bt | prompt + start picture (twin of b) | 0.028 / -0.042 / 0.032 | - | 0.0 / 0.18 / 0.09 | -18.16 / -17.95 / -14.0 | 0.71 / 1.0 / 0.96 | 14.94 / 14.59 / 14.57 | 75486 -> 75776 |
| ct (1793) | prompt + start + last | 0.130 / -0.081 / 0.042 | - | | | | 14.91 | 77510 -> 77824 |
| sm | marked sheet + start + last | - | sheet held 3 of 3 | - | - | 0.27 / 0.81 / 0.83 | 17.69 / 17.26 / 17.33 | 79700 -> 79872 |

- Arm a: the tree refuses a voice with no picture or video reference (`check_reference_kinds`,
  `models/tt_dit/pipelines/minimax_h3/packing_ref2va.py:206`), and so does the authors' code
  (`src/hyperflow_h3_flash/cli.py:103`). a2 stands in.
- Seconds against the twin: a2 +1.38 s, b +0.78 s, c +2.15 s. All over the 0.5 s line.
- Time split (means of seeds 42-44, `times1808.py` over the run logs; ms per steady forward in brackets):
  at 14.07 = 0.1 preamble + 2.03 first + 10.27 steady (2059) + 1.37 VAE + 0.30 rest;
  bt 14.70 = 0.1 + 2.10 + 10.60 (2129) + 1.37 + 0.53;
  a2 15.45 = 0.2 + 2.20 + 11.23 (2245) + 1.36 + 0.46;
  b 15.48 = 0.2 + 2.23 + 11.27 (2252) + 1.38 + 0.40;
  sm 17.43 = 0.2 + 2.57 + 12.80 (2565) + 1.37 + 0.01 reference encode + 0.48.
  Rest = sound decode, text and picture encode, hand-over: no line of their own in the log. The reference encode ran
  once, on the warm clip (3.95 s b, 4.16 s a2, 1.54 s sm, first use in a new process), then came from the cache
  (0.00-0.01 s): a new voice or sheet in serving pays it once.
- Sheet arm sm: video / audio / cond_anchor hashes equal 1793's twin on all three seeds, so 1793's `out/pics/fl`
  is the twin (77676 -> 77824).
- Why loud: there is no loudness step in the tree. -18.0 LUFS / -6 dBFS is the level of the reference voice file
  (`voiceA-ref-l18.wav`, t1756), not a setting. The level is the model's: twins sit at -14 to -18 LUFS, a voice
  reference adds 4-5 dB. Peaks at 1.0 come from the vocoder's clamp (`models/tt_dit/models/audio_vae/vocoder_ltx.py:657`).
  Path: `pipeline_minimax_h3_flash.py:404-407` -> base `pipeline_minimax_h3.py:3428-3435` (decode, `on_audio`),
  `:5427` `_decode_audio`. Fix sketch: host helper of 40-60 lines (gated loudness, gain to a target, peak cap), called
  at `pipeline_minimax_h3.py:3432` behind a switch that is off by default, CPU test on synthetic sound
  (`tests/models/minimax_h3/test_audio_loudness.py`); nearest check today `tests/models/minimax_h3/common_av.py:83-92`.

## Picture rows of the voice arms (raw frames; luma lines are read on raw clips; the serving host corrects them for users)

- Flicker line: the arm against its twin of the same seed at equal encode (both raw frames).
- b vs bt, own still area: 1.109 vs 1.067; 1.186 vs 0.617; 0.523 vs 0.331 (still share 0.17/0.14, 0.26/0.26, 0.44/0.50).
  On pixels still in both clips (shared of union 0.23 / 0.29 / 0.47): b 0.876 / 0.870 / 0.373, bt 0.742 / 0.326 / 0.241:
  b above its twin on 3 of 3 (1.2x, 2.7x, 1.5x).
- a2 vs at, own still area: 0.607 vs 0.479; 0.480 vs 0.427; 0.471 vs 0.461. Shared of union 0.84 / 0.81 / 0.80; on shared
  still pixels a2 0.508 / 0.385 / 0.397, at 0.364 / 0.283 / 0.319: a2 above its twin on 3 of 3 (1.2-1.4x). The scenes
  differ (another person and room), as RULE-a2 foresaw; the number is given, the verdict is weak.
- Luma against the start picture (level 34.75) at frames 0 / 8 / 24 / 120: s42 b -2.33 / +2.11 / +6.20 / +4.95,
  bt -1.92 / +1.83 / +4.55 / +4.24; s43 b -2.10 / -0.48 / +2.59 / +6.51, bt -1.82 / -1.21 / +2.35 / +2.66;
  s44 b -2.21 / -2.46 / -3.15 / -1.88, bt -1.82 / -0.74 / -3.21 / -1.66.
- Clipped share of samples (|x| >= 0.999, `clip1808.py`): a2 0.0153 / 0.0085 / 0.0179 %; b 0.036 / 0.0073 / 0.009 %;
  at 0; bt 0 / 0.0012 / 0.0002 %; sm 0 (peak 0.27 / 0.81 / 0.83).
- Look grids: `read/voice/look-s4{2,3,4}.jpg`. s43: b and bt keep the start picture's man; a2 draws the reference
  picture's man in the same room; at draws another man and room (prompt only).

## Marked sheet (job t1808-sheet-1): held 3 of 3

- Rule (RULE.txt:51-52): held when the cell shows a cat with M1 (the blue coat) and the twin shows no blue-coated cat;
  M2 (white paws) is reported beside it and does not decide alone.
- Blue-fur share of the frame at frames 8 / 24 / 60 / 120 / 180 / 235 (`read/sheet/rows.jsonl`):
  s42 0.012 / 0.045 / 0.073 / 0.073 / 0.065 / 0.012 (best 240x180 window up to 0.88);
  s43 0.012 / 0.056 / 0.086 / 0.091 / 0.012 / 0.012 (window up to 0.96);
  s44 0.011 / 0.017 / 0.041 / 0.043 / 0.046 / 0.011 (window up to 0.65).
  Twin (smt, 1793's `out/pics/fl`) 0.012-0.013 at every frame (window 0.28-0.29); 1793's ginger-sheet cell 0.011-0.013.
- By the look (`read/sheet/crops.jpg`, `look-sm-s4x.jpg`): a blue cat walks through the cell on every seed; the twin
  draws a grey tabby (42) or a ginger cat (43, 44), never a blue one. Paws light, white to cream, on all three. Frames 8
  and 235 keep the start and last pictures; on s43 the cat has left by frame 180.
- Seconds 17.69 / 17.26 / 17.33 (mean 17.43; twin 14.91, +2.52 s). Sound peak 0.27 / 0.81 / 0.83, not clipped.
- 1793's ginger cell against its twin, flicker: 1.66 vs 1.75; 1.86 vs 1.86; 1.29 vs 1.45.
- Flicker of the cell against its twin (line: the arm against its twin of the same seed at equal encode, raw frames, pixels still in both; shared of union 0.88 / 0.80 / 0.72): sm 1.57 / 1.49 / 1.14, twin 1.64 / 1.46 / 1.36, above the twin on 1 of 3 (seed 43, by 3 %).
  Own still area: sm 1.67 / 1.54 / 1.18, twin 1.75 / 1.86 / 1.45.
  The marked sheet adds no flicker of its own.
  Read `read1808f`, 18:44 PST, rc 0; rows `read/sheetf/rows.jsonl`.

## Where results are

- `/home/smarton/fasth3/data/flash-voice-arms/`: `jobs/`, `out/<set>/<arm>/results.jsonl`, `out/<set>/run-*.log`,
  `out/<set>/<arm>/s<seed>/audio.npy`, `snd/t1808-v{1,2}/{measures,lufs}.jsonl`, `read/{voice,sheet}/` (after the reads),
  `in/sheet-marked.png`.
- On the box: `/mnt/raid/smarton/fasth3-t1793/out/t1808/{vref/b,vfl/at,vfl/bt,vpic/a2,sheet/sm}/s<seed>/frames.yuv`.
- 1793's rows: `/home/smarton/fasth3/data/flash-ref-weights/out/{voice,pics}/read/`.

## Left open

- Nothing of the spec is left open.
- Follow-ups named in result.json: loudness step behind a switch (code, needs a yes), the voice against the authors'
  code on CPU, the table line for the sheet cell.
