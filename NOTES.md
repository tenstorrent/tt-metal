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

## Diagnostic job (stage "diag"): SENT 22:18 PST 12-16 (coordinator update 22:17 PST approves it; replaces the stop of 22:13)
- Bounds of the 22:17 update: one FastH3 job at a time on blx04 behind task 2055 (rows due 00:45 PST), never 1200 s;
  (a) cause named and the fix is a few lines in my own key's path -> fix + CPU test + ONE same-noise re-pair (same seeds,
  same written lines, pass line unchanged; run arms as blocks); (b) 10-at-once only on a pass of every written line; a
  background miss on any seed ends the task, nothing lands; (c) cause not named -> hand off with what it ruled out, no
  further job; (d) at most 2 more device jobs before a 10-at-once job (the diag job is the 1st); no scoring of broken
  clips. ROWS note after each job. Budget raised to $70.
- Launched: `ttp detach t2049-diag --idle-ok ... -- env T2049_DUE=01:30 T2049_MAX_JOBS=1 tt-project/t2049/chain2049.sh diag
  S:42 D:42 S2:42 SB:42 SB:44` (chain pid 880397; log and rc: tt-project/state/runs/8310/t2049-diag.{log,rc}; state
  $Q/diag.state; steps $Q/chain-steps.log). Kit 7d5750655c55 + chain cap 78a20c47b0e5 on fasth3-opt. At 22:18 the submit
  was refused (another owner's job waits on blx04); the chain retries every 30 s for up to 5 h.
- Read it: `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python $Q/tmp/read_diag.py`
  (one block per clip: bad frames against dense s42, latent stats at decode, stage-1 / upscaled / hand-off stats).
  After the job: `bin/fasth3-box-hours add blx04 2049 <seconds> "t2049 diag job <id>"` and a ROWS note.
- Arms: S (first, no dense before it), D, S2 (same env as S: repeat after a dense clip), SB (MINIMAX_H3_LOWRES_UPSCALE
  =bicubic, no device upscaler). Seed 42. drive2049.py `_small()` gains per-latent-frame abs max / std of the stage-1
  rows and of the upscaled rows. Then tmp/corrupt_map.py against out-pair/D/s42.
- Reading: S clean but S2 broken -> (2); SB clean, S broken -> (1); stage-1 stats bad at late frames -> (3);
  S and S2 frames_sha differ -> nondeterministic memory corruption.

## State at 22:20 PST 12-16 and next step
- Record edits of the 22:13 update are committed on fasth3-opt: t2050/EXACT-CUTS.md 7b761b79f976, t2046/FLASH-GAP.md
  3aa10e652ea6 (pins measured and closed; gap line back to 7.0-7.25 s; small first forward "miss as built, diagnostic
  approved"). At the final hand-off set their small-first-forward wording to the final verdict (tp-commit).
- NOT yet sent: `ttp note --reply 780c68b11037966f` to ltx-rt-mac (one note, at the final verdict; under 4,000 chars).
- Final hand-off also says: the box-hours tally of 12-16 counts job 305 twice (392 s and 390 s), not edited by me;
  for order 7046 I changed only the due time (01:30 PST, behind task 2055).
- Next: when the chain ends, read_diag.py, judge by the reading rules above, then (a) or (c) of the bounds.

## FINAL (22:55 PST 2026-12-16): MISS, lever closed, nothing landed, no further job
- Diagnostic job 310 (blx04 broker, 22:27:46-22:31:29 PST, exit 0, 250 s booked) named the cause: the learned upscaler's
  output goes out of range on the one-forward estimate (input abs max about 10, output up to 185.62 at latent frame 8 on
  s42, 191.72 on s41). Stage 1 sane; S and S2 byte-equal (deterministic); D s42 byte-equal to job 302's.
- Bicubic hand-off (SB) renders clean (0 bad frames on s42 and s44), about 1.6 s under dense single clip (15.30 ->
  13.69-13.70 s, not clean, load 21-28). Background (t990/bgstab.py) against dense from the same noise: s42 0.721,
  **s44 1.257** against 1.10 -> miss. A re-pair would reproduce s44 byte for byte, so none was sent (bound (b)).
- No gate fix was written, no 10-at-once job, no first + last, no VBench, no voice rows on the bicubic clips.
- Records: tt-project/t2049/RESULT.md, t2046/FLASH-GAP.md, t2050/EXACT-CUTS.md at 4980cfb251e2 (fasth3-opt);
  table copy /home/smarton/fasth3/private/flash-small-first/TABLE.md; reads in /home/smarton/fasth3/data/t2049/read
  (diag.txt, bgstab-sb.jsonl, sb-quick.txt).
- Branch stays local (no_push). Code b1ae88c7d595 + tests fe6eb6c56007 are unlanded.
- Nothing is left to do on this task. Reopening (trilinear hand-off, another size) is the coordinator's call.
