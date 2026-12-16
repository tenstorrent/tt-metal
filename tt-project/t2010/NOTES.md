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

## 15:50 PST 12-16 (run 8150): the one three-arm same-box job is done (blx04 broker job 220, label J1); nothing left to run
- Job 220: 15:34:08-15:41:42 PST, 453.6 s, exit 0, chip clock 1350 MHz at start and end in every arm, trace misses 0, 10 s 1344x768 text clips, same noise per seed, first clip of each arm dropped. Not clean: host 1-minute load 38-67 (hf 38-52, v1t 47-53, hfx 64-67).
- Table: /home/smarton/fasth3/data/t2010/out/table-J1.txt (rows out/{hf,v1t,hfx}/rows.jsonl, logs out/*/run-1216-*.log).
  - hf (HyperFlow 8 as served, four switches unset = HiFi2, accurate pins): 2.197 s a forward (2.183-2.202, n 21), first step 2.27-2.31, clip 19.09 s (denoise 17.72, decode 1.23, audio 0.07).
  - v1t (ErosMax one pass of 4 as served: qkv hifi2, FF-up lofi, SDPA lofi, pins balanced): 1.740 s a forward (1.732-1.747, n 9), first step 1.84-1.86, clip 8.48 s (denoise 7.12, decode 1.24, audio 0.07).
  - hfx (HyperFlow 8 with ErosMax's four settings): 1.742 s a forward (1.729-1.747, n 14), first step 1.85, clip 15.48 s (denoise 14.05, decode 1.23, audio 0.07).
  - hf - v1t +0.457 s a forward; hf - hfx +0.455 s (clip +3.61 s); hfx - v1t +0.002 s (residue, inside the spread). Not the resolution, weights or adapter: the three matmul settings.
  - Reconcile, seed 44: hf 2.30 + 15.40 + 0.04 + 0.00 + 0.07 + 1.23 + 0.06 = 19.09; v1t 1.86 + 5.23 + 0.03 + 0.00 + 0.07 + 1.24 + 0.04 = 8.48; hfx 1.85 + 12.21 + 0.02 + 0.00 + 0.07 + 1.23 + 0.05 = 15.44 (first step, later steps, denoise other, encoder, audio, decode, outside).
  - Sampler: plain Euler in every arm, inside the per-step figure (no "sampler:" line, no LCM in any log); task 1996's LCM cost does not apply.
  - ab-check: task 1150 (12-02, ErosMax 8 forwards): SDPA 0.35 + FF-up 0.04 + pins 0.05 = 0.44 s a forward on record against 0.455 s here (fasth3-reconcile bucket: rc 0) and 0.479 s on yyz2-c21u08 (job 325). No profiler used.
- J2 (v1p arm) dropped: a second blx04 job beyond the one the order covers (update of 15:38 PST). The chain was stopped right after J1 by the detached watcher stopj2 (`ttp detach --stop chain2010`; job/stopj2.sh, rc 0, 15:42:11 PST). No ErosMax job went to yyz2-c21u08.
- Box-hours: logged (yyz2-c21u08 jobs 321, 323, 325; blx04 job 220).
- Records read for the 15:38 update (no device job): HyperFlow 8 was never judged with LoFi SDPA, LoFi FF-up or balanced pins (t1150/NOTES.md:19-23 has ErosMax pairs only; private/four-defaults/TABLE.txt has no HyperFlow row). Nearest: t1122 (tree defaults against all switched back, "d looks like c"), t1420 (HiFi2 against HiFi4, 4 s clips), t1200 (accurate pins alone bit-identical on Sulphur 3 + HyperFlow), t1586 (LightX2V with LoFi ring matmuls fails on flicker, 2.58x / 3.28x). A quality test of the faster settings on HyperFlow is new work; none started.
- Next step: none on a device. Left at this point: final ROWS note, obligation receipt o1081, result.json.
