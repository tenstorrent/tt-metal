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

## State 2026-12-16 15:35 PST (a1 read; a2 waiting at blx04)
- a1 = job 177 (12:38-12:42 PST, exit 0, aiclk 1350, host load1 ~40): arms p83-on (STEP_PARTS=1) and p83-sync (=2). Clip sha256 equal between arms (seed 42 ce732bc9912bd48c, 43 3e8ffcc092b37ee2, 44 d1cf36a163befd26). Wall p83-on 13.65-13.72 s; p83-sync ~14.3-14.5 s (the extra syncs take the host/device overlap away: that mode only splits device time, it is not the cost).
- Steady 10 s clip, p83-on, seed 42 r1 (s): small step 0.667 = fwd_call 0.136 + draw 0.0095 + upload 0.074 + ops 0.0006 + levels 0.001-0.003 + sync_wait 0.444 (sum 0.665). Full step 1.92 = fwd_call 0.300 + draw 0.021 + upload 0.17 + ops 0.0008 + sync_wait 1.43. Last step of a stage has no draw/upload; its sync_wait is 0.51 / 1.61.
- First step vs steady: small 0.772 vs 0.667 = +0.105 = host preamble 0.099 (static 0.023 of it, device-synced; rope 0, segment 0.0002, upload0 0.0007 on a warm clip). Full stage first step ends at 2.43 after the small stage's 5.431: 2.43 = upscale 0.306 + preamble 0.105 + step buckets 1.928 + ~0.09 residue (outside the preamble and the step buckets: this is the "0.08 s residue"; not yet located).
- Set-up total per clip so far: preamble 0.10 + 0.105 + residue 0.09 = ~0.29 s, device idle (host serial). Held rows already resident (99 rows < 128): no table write.
- LCM extra on host (draw + upload): small 0.084 s, full 0.19 s a step, overlapped with the device forward (sync_wait absorbs it). It costs time only if it outlasts the device forward; at 8+3 sync_wait stays 0.44 / 1.43 so the device is not idle for it. Euler comparison (same job) is a2.
- a2 (Euler 8+3 beside LCM, tree-39a8aa5818e2 + commit ffcf6989: finer preamble marks m_head/m_rope_end/m_cond_end/m_static_end/m_tables_end/m_index_end and the stage's enter_pc beside the driver's step_abs_pc, to locate the 0.09 s residue and the other preamble 0.077 s) waits for blx04's one-job rule (job 217 of task 2016 queued first). f201 does not count (stream hold). ETA 16:17 PST.

## State 2026-12-16 16:10 PST (a2 read; done, nothing landed)
a2 = job 226 (blx04, exit 0): Euler 8+3 beside LCM from the same noise. Rows and table: tt-project/t1996/RESULT.md. LCM extra is 0.07-0.08 s a clip (not 0.6 s); set-up is host preamble ~0.2 s plus 0.06 s after the upscale, no table write. No cut landed: each is under ~0.13 s and needs a host/device overlap restructure.
