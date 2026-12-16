# Task 1996 notes
Premise (step 1): resident AdaLN tables with LRU eviction are landed; two-pass 8+3 uses 72+27=99 rows (<128), so no table write on warm clips. Left: host preamble ~0.1 s/stage + first-step excess.
Instrumentation: commit 39a8aa5818e2 (measure only, never landed): MINIMAX_H3_STEP_PARTS=1 host-clock buckets, =2 syncs after forward and after step ops.
Driver/data: /home/smarton/fasth3/data/t1996 (job/drive1996.py, run1996.sh, chain1996.sh, tree-39a8aa5818e2). Jobs: a1 (LCM parts on + sync), a2 (Euler 8+3 + LCM parts again).
Run: ttp detach t1996-a --idle-ok "waits on the blx04 broker" -- bash data/t1996/job/chain1996.sh ca a1:2:1600 a2:2:1600
Rows: out/<job>/rows.jsonl (clip rows carry "parts").
Next: read rows, fill buckets, decide Cut A / Cut B.

## State 2026-12-16 11:36 PST
- Ledger entry recorded (#11154, until task 1996 ends).
- Chain detached: `ttp detach t1996-a` running `chain1996.sh ca a1:2:1600 a2:2:1600` (log tt-project/state/runs/8026/t1996-a.log, rc t1996-a.rc). It waits at `ttp occupancy` (sulphur serving) before submitting to the blx04 broker.
- Next: when the rc exists, read /home/smarton/fasth3/data/t1996/out/a1/rows.jsonl and out/a2/rows.jsonl (clip rows: parts, sections_s, step_end_s, wall_s, upscale_s, host load). Build bucket table (first vs steady step per stage; LCM extra: draw/upload/ops/sync vs Euler; 0.08 s residue). Then decide Cut A (only if saving > ~0.05 s) and Cut B; each its own commit from origin/ltx-rt, not including 39a8aa5818e2.
- Book box hours: bin/fasth3-box-hours add blx04 1996 <s> <what> if chainlib does not.

## State 2026-12-16 12:00 PST
- Chain (pid 702589) still retrying the blx04 submit (try 34 at 11:58 PST): one other owner's job waits there and another FastH3 job holds the one-job slot. No device seconds spent yet. Spec updates (c21u08 scoring note, 1995 goes first) change no plan: CPU scoring for quality rows if Cut B changes clips.
- Next: when /home/smarton/fasth3/tt-metal/tt-project/state/runs/8026/t1996-a.rc exists, read out/a1/rows.jsonl and out/a2/rows.jsonl and decide Cut A / Cut B.

## State 2026-12-16 12:40 PST
- First chain (ca) failed both jobs (173 and the a1 job, exit 6, 40 s, no device time of value): driver assert read pme._LCM_DEVICE_STEP_ENV, which lives in policy.LCM_DEVICE_STEP_ENV on this tree. Fixed in data/t1996/job/drive1996.py (not in git; driver is outside the repo).
- Chain relaunched as cb (t1996-b, run 8058 log): `chain1996.sh cb a1:2:1600 a2:2:1600`; rc file state/runs/8058/t1996-b.rc. Rows: out/a1, out/a2 (their old rows.jsonl hold only a load row).
- Next: when the rc exists, read rows, build the bucket table, decide Cut A / Cut B.
