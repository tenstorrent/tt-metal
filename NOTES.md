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

## Running
- Pair chain launched 21:35 PST: `ttp detach t2049-pair ... chain2049.sh pair D:52 S:52 D:42 S:42 D:43 S:43 D:44 S:44`
  log/rc: tt-project/state/runs/8292/t2049-pair.{log,rc}; chain log /home/smarton/fasth3/data/t2049/chain.log;
  outputs /home/smarton/fasth3/data/t2049/out-pair/{D,S}/s<seed>/{frames.yuv,audio.wav,audio.npy}, {D,S}/results.jsonl,
  run-pair-*.log, done file out-pair/done-pair (failed: out-pair/failed; S warm clip rejected: S/failed).
- Form: arm b of t1808/drive1808.py = start picture anchored "first" + voice, 10 s 1344x768. D = dense 6 forwards,
  S = key + MINIMAX_H3_LOWRES_STEPS=1 + MINIMAX_H3_LOWRES_SIZE=736x416 + MINIMAX_H3_LOWRES_UPSCALE=learned.

## Next step
1. When the chain ends: check results.jsonl rows (equal noise hashes, fell_back false), book seconds
   (`bin/fasth3-box-hours add blx04 2049 <s> "Flash small-first pair"`), note the job ids.
2. Read rows in PASSLINE order, stop at the first miss: (1) t2040/pic2040.py detail at frames 0, 8, 24, 120;
   (2) t990/bgstab.py background ratio (bar x1.10); (3) t2011/analyze2011.py flicker; (4) luma; (5)-(7) words, likeness,
   loudness (t2047/run2047.sh on yyz2-c31u02, t2037/metrics2037.py); (8) look with difference video under
   /home/smarton/fasth3/private/flash-small-first/; (9) VBench via fasth3-score.
3. Miss: nothing lands, no_push, dense 10-at-once row only if a job has room (cell flash6-voice-b10 else unrunnable).
   Pass of 1-8: timing job (10 at once / 10, arms as blocks), then landing per the spec.
4. Reply to ltx-rt-mac: `ttp note --reply 780c68b11037966f` (base b4aecc31cfea, head fe6eb6c56007, key, config, rows).
5. Before hand-off: ttp checks --tests (prove), ponytail lane, ttp slop, ttp checks --target origin/ltx-rt, tp-commit --check, result.json.
