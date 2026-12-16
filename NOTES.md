# Task 1996 notes
Premise (step 1): resident AdaLN tables with LRU eviction are landed; two-pass 8+3 uses 72+27=99 rows (<128), so no table write on warm clips. Left: host preamble ~0.1 s/stage + first-step excess.
Instrumentation: commit 39a8aa5818e2 (measure only, never landed): MINIMAX_H3_STEP_PARTS=1 host-clock buckets, =2 syncs after forward and after step ops.
Driver/data: /home/smarton/fasth3/data/t1996 (job/drive1996.py, run1996.sh, chain1996.sh, tree-39a8aa5818e2). Jobs: a1 (LCM parts on + sync), a2 (Euler 8+3 + LCM parts again).
Run: ttp detach t1996-a --idle-ok "waits on the blx04 broker" -- bash data/t1996/job/chain1996.sh ca a1:2:1600 a2:2:1600
Rows: out/<job>/rows.jsonl (clip rows carry "parts").
Next: read rows, fill buckets, decide Cut A / Cut B.
