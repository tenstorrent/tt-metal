# task 1388 notes (times PST)

## Done (checkpoint 21:55 12-05)
- Code LANDED: 8f7435b42188 is the tip of origin/ltx-rt (ttp push, about 21:40). `ttp note "landed: ..."` records
  "not landed" because it reads the task branch head 092bc6572c8f (notes commit): harness quirk, in result.json.
- Checks: 5 CPU tests pass (state/runs/4994/out/clip-4.log); new test fails on base (old ValueError);
  ttp checks --target origin/ltx-rt passed; ponytail pass; slop clean.
- Landing evidence: ErosMax 2p4 seed 42 same latent (6699c2100db89b2c) and frames crc (fbce8df2) on base
  (job 183) and head (job 185); old Eros two passes ran in job 179 (refine nodes [31, 32], sigma 0.279).
- Job 179: arms a31 (3 small + 1 full), b41 (4 small + 1 full), tx (text-only prompt, one pass 4), sv (served),
  seeds 42/43/44, same full-size start noise by hash.
- Tables (rerun by hand 21:42 with look lines, as-served rows, background rows):
  /home/smarton/fasth3/private/blur-olderos/twopass/TABLE-{a31,b41,tx}.txt, CHEST-{a31,b41,tx}.txt, verdict-<arm>.json.
- Verdicts on 3 seeds: a31 misses a1 a2 b c1 d f h j; b41 misses a1 b c1 d f h j; tx misses d (frame 24, -0.04).
  Seconds: sv 9.33, a31 6.75, b41 7.09, tx 9.12. Both two-pass arms miss RULE-2P line 2 -> NO 10-seed job.
- Notes posted: FIRST, ROWS olderos-2p-3seeds, ROWS olderos-textonly (with a correction on task 1315's 8 steps).
- Obligation progress o496, o497 recorded 21:48 (next due by 23:48).

## Running (detached, run dir state/runs/4994)
- post1388 loop (pid 643671/643678) waits on fasth3-score --list (pid 1012472; 36 rows; exabox batch
  tt-project/state/fasth3-score/exabox/261206-052708-ef142a, clip upload running since 21:27). When scores are in,
  the loop reruns the tables with the (g) lines and writes twopass/log/post-q3.done.

## Next (at the wake)
1. grep the (g) lines and the rule/outcome lines of TABLE-{a31,b41,tx}.txt (capped); if a table failed, rerun:
   cd twopass && T1388_ARM=<arm> T1388_SEEDS="42 43 44" fasth3-cpu python_env/bin/python -I tt-project/t1388/measure1388.py table
2. One LINE note with the VBench reading; obligation progress, then receipts o496 and o497.
3. result.json (status done): fill HANDOFF-DRAFT.md's message with the (g) lines. tp-commit --check first.
4. Ledger #7481 (data/t1388) stays open until 2026-12-20.

## Recipe keys (old Eros two passes; not for serving: rule lines miss)
request: MINIMAX_H3_LOWRES_STEPS=3|4 MINIMAX_H3_LOWRES_SCALE=2/3 MINIMAX_H3_LOWRES_UPSCALE=learned
MINIMAX_H3_REFINE_STEPS=1 MINIMAX_H3_REFINE_DENOISE=0.1; load: MINIMAX_H3_LOWRES_UPSCALER=<upscaler file>.
