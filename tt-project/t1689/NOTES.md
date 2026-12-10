# Task 1689 notes (continues task 1682): H3 ref2va 4x8 memory check of ltx-rt 54bc1bd94258

State at 00:10 EST 12-10 (run 6499): scripts copied from t1682 with 1682 -> 1689 renames, NOT yet adapted. 0 of 2 device jobs used.
Nothing staged on yyz2-d30u08 yet, no ledger entry yet.

## Orders (coordinator update 23:50 EST 12-09, wins over the spec)
- At most 2 device jobs on yyz2-d30u08, each under `ttp lock yyz2-d30u08`, at most 600 s (budget 570), never 1200.
- Job 1 (arm TOP): 69 tables bound in one process under the served keys, then one 8-forward clip that pads to rung 326,656.
  CPU proof with the plan script first. Fallback (said as such): `_run_forced` to the top rung.
- Job 2 (arm WARM), only after job 1: 18 tables + the tree's prompt encoder warm to its end + the trace capture
  (video and audio decoder warms skipped: they passed in task 1682).
- Report a bank: free and largest free block after the bind and after each step; the peak inside a forward is not read.
  An out-of-memory is a result, not a retry: rung, table count, step.
- One note reply to sulphur's 5a62a5ea3786809c with the top-rung result. `FIRST:` progress line when job 1 ends.
- Obligation o569: `ttp obligation progress o569 "<evidence>"` at least every 2 h; receipt once checked.

## Found (CPU only)
- Real top-rung request: num_frames=362, 1344x768, the t1667 prompt, three video+sound references cut from ref.mp4 of
  123, 174 and 242 frames: condition video 32,256 + 47,376 + 67,536 = 147,168 (cap 149,632), condition audio 1,798 (cap 2,432),
  prompt 25,618 (cap 61,440), target video 107,856, target audio 1,206; packed 283,646 -> rung 326,656 (next rung below: 283,136,
  margin 510 rows). Proof scripts: pack/ (packlib.py, confirm.py; from the tree's own prepare and packing functions, VAE stubbed by shape).
- Build the references: `frames, fps, (wav, sr) = decode_reference_video(path)`; `MiniMaxH3Reference(video=frames[a:a+n], fps=fps,
  audio=wav[:, a*sr//24:(a+n)*sr//24], sample_rate=sr)` (both names in packing_ref2va.py).
- Default Turbo call = 9 grid points = 8 forwards.
- Prompt warm (`_warm_prompt_encoder` -> `_warm_ref2va_prompt_encoder_envelope`, pipeline line 3895) = 46 `encode_prompt` calls,
  one per entry of MINIMAX_H3_VISION_PATCH_LADDER, no per-item log, no resume across processes except the kernel cache.
- Trace capture with trace_denoise False = `_capture_audio(True)`: 12 lengths, each traced then replayed. It needs the audio
  decoder warm of the same process (vocoder_ltx.py 485-517): without it the second length raises "audio CCL is not prepared".
- Task 1682 times on this box: 18 tables bound by about 88 s, 69 by 136 s; a rung 212,992 step 14.1 s; top-rung step estimate 22 s.

## Next step
1. Adapt drive1689.py (arms TOP, WARM), plan1689.py, chain1689.sh (MAXJOBS=2, FIRST: line), job1689.sh, stage1689.sh, probe1689.sh.
2. Run pack/confirm.py through fasth3-cpu, record its line here.
3. Ledger entry, `ttp detach --step none --idle-ok ... t1689-chain -- bash tt-project/t1689/chain1689.sh 54bc1bd94258...`.
4. Hand off waiting with `bash tt-project/t1689/probe1689.sh <n>`.

## State at 00:45 EST 12-10
- Scripts adapted (arms TOP then WARM, MAXJOBS=2), reviewed by a second reader and exercised on CPU with a stub (12 scenarios).
- CPU proof (pack/confirm.py A X through fasth3-cpu, lines in pack/confirm-A-X.txt): the request 123+174+242 with sound is
  accepted by the caps (over []) and packs to 283646 -> rung 326656; 243 frames on the longest reference is refused
  (cond_video 152208 > 149632).
- Box check 00:30 EST: lane READY, base tree, build a29b7b89691c, venv, models, cache/jit and cache/dit are there;
  the lock was held (ttproject task and FastH3 task 1678's chain), host load 9.3.
- Next: ledger entry, launch chain t1689-chain, hand off waiting on `bash tt-project/t1689/probe1689.sh 0`.
- On wake: read /home/smarton/fasth3/data/t1689/out/{TOP,WARM}/ (arm.json, rungs.jsonl, setup.jsonl, prompt.jsonl,
  log-lines.txt) and /home/smarton/fasth3/data/t1689/chain/*.log; report; reply to sulphur note 5a62a5ea3786809c;
  obligation o569 progress; undo the ledger entry and close it.

## State at 00:42 EST 12-10 (hand-off: waiting)
- Ledger entry 8836 on yyz2-d30u08 (the staged tree, in/, out/, jobs/, bin/job1689.sh); undo it after the read, then
  `ttp machines change close 8836`.
- Chain launched 00:40 EST: `ttp detach --step none --idle-ok ... t1689-chain -- bash tt-project/t1689/chain1689.sh 54bc1bd94258...`;
  its log is tt-project/state/runs/6499/t1689-chain.log. Stage ended ok (STAGE1689 OK 54bc1bd94258). Job TOP-1 waits
  for the box lock (held by a ttproject task and FastH3 task 1678's chain). 0 of 2 device jobs have run.
- Wake check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/6499/t1689-chain.rc`
  (or `bash tt-project/t1689/probe1689.sh 1`).
- The chain writes the `FIRST:` line itself (progress key `first`) when job 1 ends.
- Exact next step on wake: read /home/smarton/fasth3/data/t1689/out/TOP/{arm.json,done,stopped,rungs.jsonl,setup.jsonl,log-lines.txt}
  and out/WARM/ (plus prompt.jsonl), and chain/*.log. Report per cell: out of memory or not (rung, table count, step),
  free and largest free block a bank after the bind and after each step, the tightest, seconds a step with box and
  1-minute load, whether the `_force_bucket` fallback was used; the peak inside a forward is not read.
  Then one reply to sulphur: `ttp note --reply 5a62a5ea3786809c "... [Authored by AI]"`; `ttp obligation progress o569`
  (receipt once both cells are reported); undo and close ledger entry 8836; result.json with cells caseB-top, caseA-warmup.
- A failed job: quote its last 20 log lines and its first error line. An out of memory is the result, not a retry.

## State at 03:20 EST 12-10 (run 6528, hand-off: waiting)
- Why 0 jobs ran from 00:41 to 03:14 EST: the chain's `wait_free` polled `ttp lock --probe yyz2-d30u08` each 60 s and
  called `ttp lock --timeout 20` only on a free answer with nobody queued. A free look is no place in the queue, so the
  chains of tasks 1690, 1691 and Quad (which queue) took every turn. Not the soak state, not a marker.
- Fix, commit 80642556726e: `wait_free` keeps the ssh and occupancy checks only; `locked` queues under
  `ttp lock --timeout 3000 yyz2-d30u08` (24 turns at most). A job asked off after its `start <tag>:` line returns 7
  (a started job, counted), so the 2-job limit holds.
- Old chain (run 6499, pid 1119833) stopped with `ttp detach --stop`; it had started no job. Stage and ledger entry 8836 kept.
- Relaunched 03:16 EST in run 6528: log tt-project/state/runs/6528/t1689-chain.log, rc file beside it.
  TOP-1 got the lock at 03:16 EST after 0.1 min; job log /home/smarton/fasth3/data/t1689/chain/TOP-1.log.
- Wake check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/6528/t1689-chain.rc`.
- Next step on wake: as in the 00:42 block above (read out/TOP and out/WARM, report both cells, one reply to
  sulphur's note 5a62a5ea3786809c, obligation o569 receipt, undo and close ledger entry 8836).

## Result, 03:46 EST 12-10 (run 6533, hand-off: done, no_push)
Both cells are read. 2 of 2 device jobs ran on yyz2-d30u08 (4x8), ltx-rt 54bc1bd94258, served ref2va keys. No out of memory
in either job (0 lines matching out of memory, OOM or bad_alloc in the two run logs; device closed cleanly both times).
- caseB-top (job TOP-1, 03:16-03:27 EST, pytest 1 passed in 434.8 s): a real request inside the arena caps (362 frames,
  1344x768, seed 44, three video+sound references of 123, 174 and 242 frames; no `_run_forced` fallback) packed to
  283,646 rows and ran 8 of 8 forwards on rung 326,656 with 69 of 69 tables bound in one process.
  Free / largest free block a bank, of 4074.4 MiB: 2609.1 / 2603.4 after the bind; 1953.1 / 1793.8 after each step (the
  tightest); 2535.3 / 2421.1 after the clip. The peak inside a forward is not read.
  Steps 30.71, then 28.87-28.90 s; clip 287.0 s (denoise 243.5 s, sound 13.2 s, video decode 3.0 s). Host 1-minute load
  7.6 at the clip's start, 50.5 at its end. Not a speed row: no clip time against the 3.7 s target is claimed.
- caseA-warmup (job WARM-2, 03:31-03:41 EST, pytest 1 passed in 452.1 s, job 476 s): with the tree's 18 tables the tree's
  own warm-up ended: prompt encoder warm 46 of 46 items in 63.6 s (the lane's kernel cache was kept from the earlier
  jobs; cold, in task 1682, it compiled for over 295 s without an error and without ending), sound decoder warm 270.3 s,
  trace capture 35.2 s; the video decoder warm was skipped (passed in task 1682).
  Free / largest free block a bank: 2688.8 / 2600.1 after the bind, 2685.6 / 2597.0 after the prompt warm,
  2537.1 / 2528.7 after the sound warm, 2468.0 / 2467.8 after the trace capture (the tightest). Host load 3.8 at the
  start, 7.7 at the end, 13-15 during the prompt items.
- The chain's `TOP-1 rc=255` is the chain's ssh session ending, not the job: the box's own run log
  (copied to /home/smarton/fasth3/data/t1689/joblogs/TOP-1.run.log) shows 1 passed and the out/TOP files are complete.
- Reply to sulphur's note 5a62a5ea3786809c: note 1ea66af19cfd0242 (text in tt-project/state/runs/6533/sulphur-note.txt).
- Box cleaned: tree1689-54bc1bd94258, in/t1689, out/t1689, jobs/1689-*, bin/job1689.sh removed from
  /mnt/raid/smarton/fasth3-d30u08 (no process of ours was using them; job.lock free); ledger entry 8836 closed.
  Nothing of ours runs there. The serve file was not touched.
- Records: /home/smarton/fasth3/data/t1689/out/TOP/arm.json (sha256 65db61f1...), out/WARM/arm.json (e06aa1c7...),
  joblogs/TOP-1.run.log (da503c8e6ab1...), joblogs/WARM-2.run.log (f45319ecfc9c...), chain log
  tt-project/state/runs/6528/t1689-chain.log.
- Nothing is left to do in this task.
