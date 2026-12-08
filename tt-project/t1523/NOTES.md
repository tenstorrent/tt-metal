# Task 1523 notes (run 5691 started 10:58 EST 12-08)

## Done
- Facts gathered by three read-only subagents: FACTS-served.md, FACTS-recipe.md, FACTS-pan.md (this folder).
- RULE.txt written 11:22 EST before any clip was opened; sha256 in RULE.sha256. Never rewrite it.

## Findings so far
- Served two-pass rows (head dip 15/0/9 px; colour bands) are on request ex4s (start picture alone).
  All of task 1508's 2pLs3 clips are on ex4fl. So 2pLs3 must be rendered on ex4s: job A.
- Colour trims (15bb9b9ec960, e1004b93bcb6) are on the ltx-rt head only and list v1t 8+3 start-picture jobs
  only. Tree 74d30a3909cd has no trim code. 2pLs3's row is untrimmed. Spec step 5: follow-up, not built.

## Jobs (blx04 broker, preemptable, -t 600, budget 570, one model load each)
- Job A: `bash tt-project/t1508/run1508.sh 2pLs3 570 ex4s-10-f4r3-2e-s44-w,ex4s-10-f4r3-2e-s44,ex4s-10-f4r3-2e-s42,ex4s-10-f4r3-2e-s43`
  (first `run1508.sh 2pLs3 check <plan> -`). Clips land in /home/smarton/fasth3/data/t1508/out/2pLs3/.
- Job B: L on the pan scene, three seeds, S left / L right pairs to /home/smarton/fasth3/private/eros-adapters/round3/.

## Next step
See the bottom of this file (updated as the run goes).
