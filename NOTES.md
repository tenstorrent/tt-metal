# Task 2049: Flash opt-in small first forward (state at 21:35 PST 2026-12-16)

## Done
- Pass line: tt-project/t2049/PASSLINE.md, commit 25c1208a0ca5 (fasth3-opt), written before any clip. Never rewrite.
- Code (this branch, on task 2040's size switch 8147c9bed5a3, d6bd9cd803a3, b4aecc31cfea):
  b1ae88c7d595 key MINIMAX_H3_FLASH_LOWRES_JOB (off by default), fe6eb6c56007 tests (12 pass on build 91b739f8f40b).
  Committed with SKIP=check-models-do-not-import-tests (the hook fails on diffvae_bench.py:756, same on origin/ltx-rt).
- Hand-off sigma is the SHIFTED second sigma: video 0.982656, audio 0.934055 (raw grid 0.825217). Tests and driver use it.
- Kit in the project root tt-project/t2049/ (fasth3-opt: 1a27e5fe81ff, 771e9c55fba9, 9ba1c71b810f, 6f8f717aa6a3):
  drive2049.py, job2049.sh, chain2049.sh, blx04-submit.sh, env2049.yaml. Build /home/smarton/fasth3/data/builds/91b739f8f40b
  (`fasth3-build --key $(git rev-parse HEAD)`; `--key HEAD` reads the root's HEAD and is wrong).
- Box: blx04 through its broker (lane yyz2-c21u08 has no ref2va weights or room). Ledger entry #11301 for /home/smarton/fasth3/data/t2049.
- Update 8296.2 acked.

## Running / results so far (state at 21:40 PST 2026-12-16)
- Pair job 302 on blx04 (broker, 21:30:53-21:35:20 PST, exit 0, 270 s booked): form = start picture anchored "first"
  + voice (arm b of t1808/drive1808.py), 10 s 1344x768, seeds 52, 42, 43, 44. D = dense 6 forwards; S = key
  MINIMAX_H3_FLASH_LOWRES_JOB=1 + MINIMAX_H3_LOWRES_STEPS=1 + MINIMAX_H3_LOWRES_SIZE=736x416 + ..._UPSCALE=learned.
  All 8 clips kept: noise hashes equal per seed, no fall-back, hand-off 26x46 -> 48x84 at sigma 0.982656.
  Outputs /home/smarton/fasth3/data/t2049/out-pair/{D,S}/s<seed>/{frames.yuv,audio.wav,audio.npy}, {D,S}/results.jsonl.
- Single-clip seconds, NOT clean (1-min load 17-22 on 32 cores; arms alternated, not blocks):
  D wall 15.618 / 15.395 / 15.393 / 15.369 (denoise 13.613 / 13.791 / 13.796 / 13.789, decode 1.42);
  S wall 13.928 / 14.053 / 14.294 / 14.116 (denoise 12.331 / 12.456 / 12.688 / 12.508, of it upscale 0.37-0.39).
  Seeds 42-44 mean: 15.386 against 14.154 = 1.23 s a clip (estimate 1.0-1.4 s, ceiling 2.370). D seed 52 carries 0.38 s
  extra prompt encode. AICLK 1350 MHz before every clip; lowest chip after: D 1212-1243, S 1331-1350.
- Reads launched 21:37 PST: `ttp detach t2049-reads -- bash tt-project/t2049/reads2049.sh` (log/rc
  tt-project/state/runs/8292/t2049-reads.{log,rc}); it first waited on blx04's live stream (ttp occupancy). Parts:
  after2049.sh bg -> read/bgstab.jsonl; after2049.sh pic -> read/rows-small1.jsonl, read/table-small1.md, sheets with
  difference panes in /home/smarton/fasth3/private/flash-small-first; judge2049.py -> read/judge.txt (BAR lines for
  bars 1, 2, 4, 7); after2049.sh voice -> read/voice.jsonl (bars 5, 6; quoting untested: on rc != 0 read
  read/voice.log and rerun only that part). read/ = /home/smarton/fasth3/data/t2049/read.
- Done besides: test proof (ttp checks --tests ... --base b4aecc31cfea: all three new tests "base fail, head pass",
  tt-project/state/runs/8292/compare/tmpdl21g15t/checks-compare.json); ttp slop --diff clean; ponytail lane pass on
  fe6eb6c56007 (tt-project/state/runs/8292/ponytail.json; notes: test line 966 uses 8 forwards, a count Flash refuses,
  delete it; the first_stage stub at 978-980 repeats 586-588, share it). Ledger entry #11301 for the data folder.

## Verdict of pair job 302 (read 21:55-22:10 PST 12-16): MISS, and the arm's clips are broken renders
- Job 302, blx04 broker, 21:30:53-21:35:20 PST, rc 0, 270 s booked. Seeds 52, 42, 43, 44. Load1 17-24 and arms
  alternated: seconds not clean. trace_denoise False (denoise untraced on both arms; the one trace is the audio's).
- Seconds single clip: D 15.618 / 15.395 / 15.393 / 15.369; S 13.928 / 14.053 / 14.294 / 14.116 (upscale 0.37-0.41 s).
  Seeds 42-44: 15.386 vs 14.154 = 1.23 s saved (estimate 1.0-1.4 s). Gap to 8.0 s: dense 7.39 s, arm 6.15 s.
- Missed bars 1, 2, 4, 7 (read/judge.txt): bg ratio 4.195 / 1.574 / 1.784 / 3.216 against 1.10; luma f120 s42 178.94,
  s44 168.92; f8 lap s52 28.0 vs 32.2, s42 26.3 vs 32.9, s44 20.0 vs 25.9; LUFS s52 -17.53 vs -14.8, s42 -16.36 vs -14.31.
  PSNR vs dense 14.72 / 6.15 / 17.02 / 9.17 dB. Bar 3, VBench and cell b10 not done (stop rule).
- Every-frame map (tmp/corrupt_map.py -> read/corrupt_map.json): bad frames s52 51, s42 209, s43 27, s44 162 of 243.
  Period 17 pixel frames = one VAE decode chunk (5 latent frames); bad pairs at chunk phases 3-4, 7-8, 11-12, 15-16
  on every seed; starts mid-clip, grows with time, takes the rest of the clip on s42 and s44. Sound is finite.
- Source read (hand-off math, scheduler windows, Flash endpoints, ref2va stage layout, stage-2 call): no fault found.
  Open causes: (1) learned upscaler's device output out of range at 26x46 -> 48x84; (2) a full-size rung table held by
  shape key overwritten between a dense clip and the arm's stage 2; (3) stage 1's own output bad at later frames.

## Diagnostic job (stage "diag"): NOT SENT (coordinator update 22:13 PST: no more renders after a confirmed background miss)
- Kit is committed on fasth3-opt as 7d5750655c55 (drive2049.py stage diag, arms S, D, S2, SB; CPU check passed).
  It is a follow-up for the coordinator to decide: `chain2049.sh diag S:42 D:42 S2:42 SB:42 SB:44`.
- Arms: S (first, no dense before it), D, S2 (same env as S: repeat after a dense clip), SB (MINIMAX_H3_LOWRES_UPSCALE
  =bicubic, no device upscaler). Seed 42. drive2049.py `_small()` gains per-latent-frame abs max / std of the stage-1
  rows and of the upscaled rows. Then tmp/corrupt_map.py against out-pair/D/s42.
- Reading: S clean but S2 broken -> (2); SB clean, S broken -> (1); stage-1 stats bad at late frames -> (3);
  S and S2 frames_sha differ -> nondeterministic memory corruption.

## State at 22:25 PST 12-16 and next step
- 22:13 update: ltx-rt-mac read background ratio 2.150 / 1.603 / 1.312 / 2.589 (s52/42/43/44); mine 4.195 / 1.574 /
  1.784 / 3.216: both a miss on every seed against 1.10. Stop: no renders, no scoring, no 10-at-once job. Acked.
- ROWS note posted 22:10 PST. Left, in order:
  1. Record edits in the root, tp-commit each: t2050/EXACT-CUTS.md (line 18 row "reference pins on the voice form
     (row 5)", line 86 "pins-record"), t2046/FLASH-GAP.md (line 103 row 5, lines 115-121 gap line back to 7.0-7.25 s).
     Facts: task 2052 job 305 on blx04, 21:41-21:48 PST 12-16, seeds 42/43/44/52, saves 0.48 s (15.99 to 15.51 s),
     background ratio 1.027 / 1.073 / 1.123 / 0.990 against 1.10, miss on seed 44, nothing landed, lever closed;
     rows /home/smarton/fasth3/private/flash-pins-voice/TABLE.md.
  2. `ttp note --reply 780c68b11037966f` to ltx-rt-mac (once; check the note log first).
  3. `tp-commit --check`; result.json in the run dir: done, no_push, outcome rejected, `message`, followups (the diag
     job; cell flash6-voice-b10 not run); say the box-hours tally of 12-16 counts job 305 twice (392 s and 390 s).
