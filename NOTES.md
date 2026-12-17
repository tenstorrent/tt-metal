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

## Next step
1. `grep -a "after2049\|reads2049\|^BAR" tt-project/state/runs/8292/t2049-reads.log`; `cat read/judge.txt`.
   Read frame-0 detail (bar 1) and the background ratio (bar 2) first; stop rule: first missed bar closes the lever.
2. Bars 1, 2 hold: bar 3 (t2011/analyze2011.py; needs boxes-s<seed>.json drawn from the dense sheet), voice rows
   against PASSLINE bars 5-7, the look (sheets in the private folder), VBench via fasth3-score (bar 9).
3. Miss: nothing lands, no_push; cell flash6-voice-b10: dense 10-at-once row only if blx04 has room (one FastH3 job at
   a time; task 2052's pins pair goes there too, order o1125), else name it unrunnable. Pass of 1-8: timing job
   (10 at once / 10, arms as blocks, first clip dropped), then the landing per the spec (land branch off origin/ltx-rt:
   8147c9bed5a3, d6bd9cd803a3, b4aecc31cfea, b1ae88c7d595, fe6eb6c56007; apply the two ponytail notes first; sa3).
4. `ttp note "ROWS ..."`; reply to ltx-rt-mac: `ttp note --reply 780c68b11037966f` (base b4aecc31cfea, head
   fe6eb6c56007, key, config, rows; ends [Authored by AI]; under 4,000 chars).
5. Hand-off: tp-commit --check, result.json with `message` for chat c3897f6 (plain words), self_check, cells.
