# t2010 notes (13:36 PST 12-16)
Done: code read of the defaults (FIRST note). Timing driver drive2010.py, run2010.sh, blx04-submit.sh, chain2010.sh (copies in /home/smarton/fasth3/data/t2010/job).
State: chain2010 detached (run 8086, rc file chain2010.rc). It submits J1 (hf8 x4 seeds, v1t p4 x4, hfx hf8 x3) to the blx04 broker when no other owner's job waits; a refusal is retried every 30 s (log /home/smarton/fasth3/data/t2010/chain.log). Then J2 (v1p vs v1t) if time.
Rows: /home/smarton/fasth3/data/t2010/out/<model>/ done-*.json and rows.jsonl.
Next: when chain2010.rc exists, read rows, make the table (s/forward median and spread, sampler apart, stages, AICLK, load1), the answer with causes and residue, ROWS note, box-hours, result.json (no_push, cells hf8 and em-full).

## 15:22 PST 12-16 (run 8138): two-arm HyperFlow job on yyz2-c21u08 (coordinator's update of 15:00 PST)
- Box body run2010-box.sh (models hf, hfx only; env -i; free-space guard 205 GiB, exit 75), staged with stage2010-box.sh to /mnt/raid/smarton/fasth3-c21u08/t2010 (job/, in/prompt.txt, job.env copied from t2003). No weights copied: base H3, the HyperFlow adapter and its DiT cache leaf were there.
- drive2010.py: quiet marks (QUIET_SH; no-op without it) and it now adds its own folder to sys.path. Cause: job 321 (tag hf2a) ended in 12 s at collection, `ModuleNotFoundError: No module named 'fasth3_ab'` (the tree's pytest.ini sets --import-mode=importlib). No device opened. The blx04 copy /home/smarton/fasth3/data/t2010/job/drive2010.py had the same fault and is replaced (collect-only passes on both boxes).
- Sent again: detached c21-2010b (run 8138), broker job 323, tag hf2b, 570 s, BROKER_BOX_QUIET=1: `hf:hf8:42,43,44,45 hfx:hf8:42,43,44,45` (first clip of each arm dropped). Queued behind job 322 (task 1999).
  rc: tt-project/state/runs/8138/c21-2010b.rc (0 done; 7 out of time: send the same command again, same tag; 75 nothing started: the log says why, e.g. /mnt/raid under 205 GiB free; 6 failed: read out/<model>/run-*.log).
- Rows on the box: /mnt/raid/smarton/fasth3-c21u08/t2010/out/{hf,hfx}/rows.jsonl; QUIET row in /mnt/raid/smarton/fasth3-c21u08/quiet/rows.log and the job log.
- Table: copy both rows.jsonl here (scratch) and `python3 tt-project/t2010/analyze2010.py <hf rows> <hfx rows>` (clips with n > 1; s a step from DenoiseStep ends; first step apart; reconcile line).
- Next: ROWS note with the two-arm table (seconds per full-size forward of each arm, how much of the 0.3-0.45 s gap to ErosMax's 1.79-1.92 s on record the settings explain, "the ErosMax row from the same job is still to come"; seconds from different boxes never side by side), `ttp obligation progress o1081`, result.json with `message`.
- The three-arm job (with ErosMax one pass 4) stays in blx04's line: chain2010 (run 8086) still refused there at 15:17 PST (one FastH3 job at a time).

## 15:26 PST 12-16: job 323 (hf2b) exited 75 in 2 s on the free-space guard (209915 MiB free, 5 MiB under 205 GiB; task 1999's leaf filled the box to the line)
- Pick (noted to the coordinator at 15:25 PST): the job stages nothing, so the guard is now 201 GiB (the user's 200 G floor of message id 6345 + 1 GiB); the job prints the MiB free at start and end and the count of new jit files.
- Sent again: detached c21-2010c (run 8138), tag hf2c, same stages. rc: tt-project/state/runs/8138/c21-2010c.rc; log c21-2010c.log beside it.
