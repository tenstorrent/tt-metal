# Task 1739 notes (as-served rows on seeds 45, 46, 47; measure only, nothing for ltx-rt)

Written 2026-12-13 00:20 PST, before any clip of this task exists. Times are PST.

## Plan
- Rule: `tt-project/t1712/RULE.txt` unchanged (sha256 90219719...020bf); addendum `RULE-ADDENDUM.md` here names seeds 45, 46, 47.
- Lane yyz2-c21u08 (folder /mnt/raid/smarton/fasth3-c21u08, task 1712's staged tree tree-2714361fe8e8, build a29b7b89691c),
  jobs through task 1712's `job1712.sh flash <tag> 570 <label> <plan> <env> <first model>`, each under `ttp lock yyz2-c21u08`.
- Labels and plans (one model per label, as task 1712 ran them; `w...` is an untimed warm-up clip):
  - `t1739hf-served` (hyperflow, served env): whmos-n243-f8-t-s44, hmos-n243-f8-t-s44, ...-s45, -s46, -s47
  - `t1739fl-served` (flash, served env): wmos-n243-f6-t-s44, mos-n243-f6-t-s44, ...-s45, -s46, -s47
  - `t1739lx-served` (lightx2v, servedbuild env): wlmos-n243-f4-t-s44, lmos-n243-f4-t-s44..s47, wlex4s-n243-f4-e-s44, lex4s-n243-f4-e-s44..s47
- First clip of the chain: HyperFlow text seed 44 again. It must equal task 1712's record by bytes, else the chain stops.
  Twins on record (task 1712 outC results.jsonl: latent_sha256 / frames_sha256 prefix):
  - hf text s44: 2a7c852cb3318873 / 9b934177c64e119e
  - flash text s44: 73e4c51f503360d3 / c126f1c4565da800
  - lx text s44: 24ad7b0e709079d3 / f780e3e4b0a07376
  - lx first+last s44: faa7256947b0f124 / 8a14aa444058b6cb
- Line C references (the spec's step 3): no tt-metal main tree or build is on the lane and none may be built on the box,
  so HyperFlow 8 text is read on the clip's own still area (`bgstab.py --one`), at all six seeds (42, 43, 44 from task
  1712's clips in /home/smarton/fasth3/data/t1712/enc/). Flash text and LightX2V text at 45, 46, 47: reference = this
  task's HyperFlow 8 text clip of the same seed, as RULE.txt's line C names it.
- Line A: /home/smarton/chat-run/first.py (never edited) through `A1712_D=/home/smarton/fasth3/data/t1739 ruleB1712.sh`.
- Verdict per row per seed over six seeds, never on a mean. No person watches the clips.

## State
- 00:20 addendum written. Nothing rendered yet.
