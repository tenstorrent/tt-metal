# Task 1656 notes (Flash factored weights: layer choice, scatter rule, landing)

State 2026-12-09 ~11:00 EST (run 6312)
- Read: 1634's notes (branch ttp/t1634-flash-low-rank-weights-kept-factored-hos, tt-project/t1634/), its land commit
  312cd588a078 (tag archive/t1634-factored-312cd588a078), its rule files, the lanes file.
- origin/ltx-rt tip a3bcb6465a02 (was e6b750851e27 when 1634 ran). Task 1633 (balanced pins) is queued, not landed:
  base arm = the tip as it is.
- 1634 data: /home/smarton/fasth3/data/t1634 (out/<label>/ clips, post/QUAL-*.txt). First + last bal-vs-base table
  was never made there; made here under /home/smarton/fasth3/data/t1656 (out/ links to 1634's clips, read-only).

Plan
1. Rule: tt-project/t1656/PICTURE-RULE.txt, committed before any new clip (scatter numbers from bal-vs-base).
2. Cheap checks on the 1634 base (e6b750851e27 + 312cd588a078 + exp keys) so base seed 44 is the twin of
   fl1634eh1-base seed 44 on yyz2-c21u08: arms wide (float32 z), ff1, qkv; seeds 44 42 43; fac clips of 1634 reused
   if the twin matches. Exp code worktree: /home/smarton/fasth3/data/t1656/exp.
3. Six seeds (44 42 43 46 47 48), both cells, base against the chosen arm, on the land head.
4. Land from a branch off the ltx-rt tip.

Layout
- drivers and notes: tt-project/t1656/ (this branch); data: /home/smarton/fasth3/data/t1656
- labels: fl1656c-{base,wide,ff1,qkv} (step 2), fl1656e-* first + last and fl1656a-* text (step 3)
