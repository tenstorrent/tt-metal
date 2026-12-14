# t1808 notes (Flash with a voice: alone and with a start picture only; why the sound is loud; marked sheet)

Measure and read only; no code for ltx-rt (`no_push`). Times are PST of 12-13. Run 7125.

## State at 18:40 PST

- Rules, each committed before its clips: `RULE.txt` (commit c4597c438c59, 18:02 PST; its head line says 18:06, the
  commit time is the true one) and `RULE-a2.txt` (commit 29766ab0c201, 18:20 PST; head line says 18:26).
- All four device jobs ran on yyz2-d30u08 under the box lock, rc 0: t1808-vref-1 (18:09-18:11), t1808-vfl-1
  (18:11:33-18:14:38), t1808-vpic-1 (18:20:49-18:23), t1808-sheet-1 (18:25:05-18:27:36). No device job is left.
- Sound reads (likeness, words, LUFS) ran on yyz2-c31u02: labels t1808-v1 (b, at, bt) and t1808-v2 (a2), rc 0.
- Picture reads (flicker, luma, sheet marks, crops): `read1808v` then `read1808s`, detached, wait for the box lock
  behind other FastH3 tasks' jobs (`tt-project/state/runs/7125/read1808{v,s}.{log,rc}`). Coordinator update 18:25 PST:
  the box is ours until 20:40 PST (spec said 19:10); `read1808.sh` limit moved to 20:38 PST.
- Ledger: 10125 (yyz2-d30u08: out/t1808, in/t1808, bin/*1808*, jobs/job-t1808-* under /mnt/raid/smarton/fasth3-t1793),
  10136 (yyz2-c31u02: clips/t1808-*, work/measure-t1808-*, work/measures-t1808-* under the same folder name).
- Notes posted: FIRST (18:09). Open: ROWS voice, WHY, ROWS sheet, PATHS.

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
| sm | marked sheet + start + last | - | open | - | - | - | 17.69 / 17.26 / 17.33 | 79700 -> 79872 |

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
  is the twin (77676 -> 77824). Held verdict needs the picture read.
- Why loud: there is no loudness step in the tree. -18.0 LUFS / -6 dBFS is the level of the reference voice file
  (`voiceA-ref-l18.wav`, t1756), not a setting. The level is the model's: twins sit at -14 to -18 LUFS, a voice
  reference adds 4-5 dB. Peaks at 1.0 come from the vocoder's clamp (`models/tt_dit/models/audio_vae/vocoder_ltx.py:657`).
  Path: `pipeline_minimax_h3_flash.py:404-407` -> base `pipeline_minimax_h3.py:3428-3435` (decode, `on_audio`),
  `:5427` `_decode_audio`. Fix sketch: host helper of 40-60 lines (gated loudness, gain to a target, peak cap), called
  at `pipeline_minimax_h3.py:3432` behind a switch that is off by default, CPU test on synthetic sound
  (`tests/models/minimax_h3/test_audio_loudness.py`); nearest check today `tests/models/minimax_h3/common_av.py:83-92`.

## Where results are

- `/home/smarton/fasth3/data/flash-voice-arms/`: `jobs/`, `out/<set>/<arm>/results.jsonl`, `out/<set>/run-*.log`,
  `out/<set>/<arm>/s<seed>/audio.npy`, `snd/t1808-v{1,2}/{measures,lufs}.jsonl`, `read/{voice,sheet}/` (after the reads),
  `in/sheet-marked.png`.
- On the box: `/mnt/raid/smarton/fasth3-t1793/out/t1808/{vref/b,vfl/at,vfl/bt,vpic/a2,sheet/sm}/s<seed>/frames.yuv`.
- 1793's rows: `/home/smarton/fasth3/data/flash-ref-weights/out/{voice,pics}/read/`.

## Next steps, in order

1. `ttp detach --check tt-project/state/runs/7125/read1808v.rc` and `read1808s.rc`; when over, read
   `read/voice/rows.jsonl` (pair rows: flicker of b against bt, a2 against at on shared still pixels; luma rows of
   b, bt) and `read/sheet/rows.jsonl`, look at `read/sheet/crops.jpg` and `look-sm-s*.jpg`: held k of 3 by marks M1, M2.
2. Clipped share of each track (|x| >= 0.999) through `fasth3-cpu`.
3. Notes ROWS voice, WHY, ROWS sheet, PATHS; dated section in `/home/smarton/fasth3/private/flash-ref-weights/ROWS.md`.
4. `tp-commit --check`, result.json (`no_push`, cells, cells_unrunnable: voice-alone).
