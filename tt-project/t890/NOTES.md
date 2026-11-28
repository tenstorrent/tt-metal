# t890 notes (A/B at 10 s: Sol, held masks, host-delay control; held clips scored; obligation o93)

State at the waiting hand-off of run 3257 (2026-11-27 about 17:50 PST).

## State at run 3331 (20:45 PST 11-27)
- Device jobs: done (919 at 18:01 PST, 929 at 19:10 PST, exit 0). No device job is left or planned.
- Timing: answered. Table `/home/smarton/fasth3/data/t890/post/time.txt`; interim answer `ANSWER.md` beside this file.
- post890.sh (run 3257) was stopped at 20:25 PST: it sat in an exabox submit loop. Two detached jobs of run 3331 replace it:
  - post890c (`post890c.sh`; rc `tt-project/state/runs/3331/post890c.rc`, log beside it): 5 fast lines (dense x4,
    maskheld ex5) on blx04's 4 places, the CPU steps (audio, frames, speech: rc 0), tables and sheet. It ends with
    rc 1 while exabox lines are open: expected.
  - score890x (`fasth3-score --exabox --list /home/smarton/fasth3/data/t890/vb/list-exabox.txt`; rc
    `tt-project/state/runs/3331/score890x.rc`): the other 24 lines (4 fast, 5 motion_smoothness, 15 dynamic_degree).
  - `vblist890.py` leaves score890x's lines out of post890c's loop while score890x runs (no second exabox submit).
- In: 20 score lines (fast + motion for sol x4, held x4, maskheld x2), audio, PSNR/PCC, speech (WER 0.0 in all 4
  arms), the look (`look890.json`: held and mask-held pass).
- Missing for the held verdict: dense VBench (fast, motion) and dynamic_degree for every clip.
  - score890x could not submit its exabox job by 20:40 PST (sbatch "Unspecified error" behind other tasks' score
    jobs; it keeps trying). So score890m (`score890m.sh`; rc `tt-project/state/runs/3331/score890m.rc`) runs after
    post890c: the dense fast and motion lines still open, on blx04's places (`--local`), then vbsum and the sheet.
- Wait probe: `probe890c.sh` (score890m ended, or 23:30 PST 11-27). dynamic_degree comes only from exabox.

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

## Next step (the wake: read and judge; no device job)
1. `python_env/bin/python -I tt-project/t890/vblist890.py --count`: 0 = all scores in. Lines left with both jobs
   ended: `ttp detach --step none --idle-ok "waits on exabox Slurm jobs" post890e -- bash tt-project/t890/post890c.sh`
   (it resumes) and wait on its rc.
2. Rebuild (R=/home/smarton/fasth3/data/t890): `python_env/bin/python -I tt-project/t890/vbsum890.py > $R/post/vbsum.txt`,
   then `python_env/bin/python -I tt-project/t890/sheet890.py`.
3. Judge held (and maskheld) by the spec's verdict line: VBench not worse than dense (each dimension's gap beside
   Sol's own spread), the look (done: passes), audio (done: no clipping, speech WER 0; ambience 0.7-2.5 LU quieter
   than Sol). Update the "result" of `look890.json` and `ANSWER.md`, rerun sheet890.py.
4. Hand off done with the full answer as `message`; `ttp obligation receipt o93`. Follow-ups: #901's plan cache A/B
   against these numbers; the default-on change only if held passes.
