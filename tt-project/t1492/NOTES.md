# Task 1492 notes (Sol-Attn on Flash for text requests: seeds 45, 46, 47 of the moving-camera scene)

## Done
- Rule addendum written before any clip: /home/smarton/fasth3/private/flash/RULE-add-1492.txt
  (2026-12-08 00:37 PST, sha256 3d829ecb...9a572). Verdict follows it exactly. Six-seed mean of ratio_own
  at most 1.100: the three new ratios must sum to at most 3.283 (1474's are 1.146, 1.011, 1.160).
- Scripts here are name-changed copies of task 1474's (run/chain/seq/post/qual, blx04-submit.sh from the
  harness template). One real change: drive_flash1492.py takes seeds 42-47 in a plan token.
- Data folder /home/smarton/fasth3/data/t1492: tree-5335e68f5e7e (reflink copy of 1474's tree), cases.json,
  tmp, out. Tree sha 5335e68f5e7e52bb6e56464bd7038272416e010c, build of t1442, dit_cache of t1444 (read-only).

## Arms and plan
- P = label flashp1 (H3_SOL_ATTN=1, forwards 1-2 dense), D = label flashd1 (dense).
- Plan per arm (one 600 s job each): wcams-n243-f6-t-s45,cams-n243-f6-t-s45,cams-n243-f6-t-s46,cams-n243-f6-t-s47

## Next step (in order)
1. jit copy: fasth3-cpu cp -a --reflink=auto data/t1474/jit data/t1492/jit ; write data/t1492/jit.copied
2. rows1492.py (six-seed background line, static_frac, hair/edge detail), lane1492.sh (seq -> qual -> rows -> post),
   wait1492.sh (probe).
3. run1492.sh <sha> flashp1 check <plan> - (and flashd1); box health and gates; ttp detach the lane.
4. After renders: stop condition first, look (pairs, difference videos, crops) before numbers, rows, verdict,
   note "ROWS flash sol text", result.json (no_push).
