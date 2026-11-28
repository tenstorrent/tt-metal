# t890 notes (A/B at 10 s: Sol, held masks, host-delay control; held clips scored; obligation o93)

State at the waiting hand-off of run 3257 (2026-11-27 about 17:50 PST).

## What runs (both detached from run 3257, both resume if relaunched)
- `chain890` (tt-project/t890/chain890.sh): submits the blx04 broker jobs (spec tt-project/t890/spec-ab.txt, 600 s each,
  preemptable, plan 2 jobs, about 20 box-minutes). Log tt-project/t890/chain890.log, job results
  tt-project/t890/chain890.results, end marker tt-project/t890/chain890.done (its exit code), rc file
  tt-project/state/runs/3257/chain890.rc. It submits only when at most one FastH3 job waits on blx04
  (tt-project/t890/blx04-submit.sh, relaxed from the usual "none waits": said in the hand-off).
- `post890b` (tt-project/t890/post890.sh; a first start named post890 was stopped at once to add result reports): no device work. Scores clips through fasth3-score (exabox while the chain
  runs, then `--list`), then audio890.py, frames890.py, speech890.py (fasth3-cpu), then vbsum890.py, time890.py,
  sheet890.py. Log tt-project/state/runs/3257/post890b.log, rc file .../post890b.rc, end marker
  /home/smarton/fasth3/data/t890/post.done ("<rc> <score lines left>"). At the chain's end it records o93 progress.

## Outputs (under /home/smarton/fasth3/data/t890 unless said)
- out/results.jsonl: one record a generation (arm, kind, seed, step ends, sections, host ms a call, counts, md5).
- out/batch/run.log: the job's log. out/<arm>/<prompt>_s<seed>.mp4|.npy: saved clips (dense, sol, held, maskheld).
- post/time.txt and time890.json: arms' ms a step, whole clip in parts, host ms a call, synced stage times, md5,
  buckets beside their A/B (fasth3-reconcile bucket; rc 1 = a gap to reconcile in the hand-off).
- post/vbsum.txt and vbsum890.json: VBench, arm against dense and against Sol. vb/<key>.<fast|ms|dd>.log: raw scores.
- audio890.json, speech890.json, psnr890.json; sheet /home/smarton/fasth3/private/held-masks-sheet/index.html.

## Arms (drive_t890.py)
sol; held (#773's: mask and pooled K/V of forward 1 reused); hostdelay (0.6 ms busy-wait before every sparse call);
pre2x (pre-pass twice); heldpre (held, pre-pass still run, result thrown away); maskheld (built-in mask_reuse: only
the mask held, what a plan cache needs); solsync, heldsync (stage times between device syncs); dense.
What the arms separate: (a) host on the critical path: hostdelay about +30 ms a step; (b) device-bound, the removed
pre-pass time moves into the sparse op's wait: heldpre about sol about held, hostdelay about 0; (c) a side effect of
frozen inputs inside the op: heldpre above sol.

## Next step (the wake: read and judge, no new device job unless a job failed)
1. `cat /home/smarton/fasth3/data/t890/post/time.txt` (if stale: `python_env/bin/python -I tt-project/t890/time890.py`).
   Answer or bound the 0 against 30 ms; reconcile each bucket with rc 1 in words.
2. `cat .../post/vbsum.txt`, audio890.json, speech890.json, psnr890.json; look at
   /home/smarton/fasth3/private/held-masks-sheet/png/*_strip.jpg and the full frames (tile seams, artifacts).
3. Write tt-project/t890/look890.json ({"result": ..., "clips": {"<prompt>_s<seed>": ...}, "notes": ...}), rerun
   sheet890.py, tp-commit it.
4. `ttp obligation receipt o93 "<evidence>"`, then result.json with the chat-ready `message` (answer first, PST times,
   clip time against 3.7 s, gap table /home/smarton/fasth3/private/gap-table/index.html), cells sol-10s, held-10s,
   hostdelay-10s, held-vbench, held-look, the plan-cache go or no-go as a proposal with numbers, no_push.
5. If scoring is not complete at the wake (10 s clips: dynamic_degree is slow), report what is in, say what is
   missing, and wait again on post890b's rc file.
Wait probe of the hand-off: tt-project/t890/probe890.sh (post-processing ended, or the chain ended badly, or 20:15 PST).
A failed device job: quote the last 20 lines of out/batch/run.log and its first error line before naming a cause.
Change ledger entry on blx04: 6480 (data folder, worktree, sheet folder).
