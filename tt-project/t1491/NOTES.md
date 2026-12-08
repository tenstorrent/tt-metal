# Task 1491 notes (Flash dense forwards: LoFi attention matmuls arm, streaming-profiler split at 10 s and 15 s)

Exception: user message id 3970 ('did you match parshwa's timings on flash yet?'), also 3774. no_push: measurements and
drivers only. Obligation o569 (progress after each job, receipt once the split and the cut list exist).

## Done
- 00:44 PST 12-08 rule addendum before any clip: /home/smarton/fasth3/private/flash/RULE-add-1491.txt
  (sha256 ceb0ec47...; note posted). Baseline Dn = task 1474's flashlb config (fit512 + MINIMAX_H3_AGMM_TABLE_FLOOR=1).
  Stop condition: fur (line 4) or flicker (line 1) missing on 2 of 3 seeds for arm L at 10 s first + last -> no other
  L cell, no Q, no F; the profile jobs still run.
- Data folder /home/smarton/fasth3/data/t1491: tree-a918af9bf47e (copy of task 1474's tree), jit (copy of its kernel
  cache, jit.copied), out/, tmp/. Nothing is written under data/t1474.
- Scripts here: run1491.sh (blocks <label>=<plan>, one process a block; labels dn/lo/qk/ff/dd/dl/pr), chain1491.sh
  (one broker job a call, cap 7 over *.ran), blx04-submit.sh (template copy), drive_flash1491.py (copy of task 1474's
  driver), post1491.py (timing rows; D=dn1 L=lo1).

## Plan (at most 7 jobs of 600 s)
1. job lofi1: blocks dn1 and lo1, each plan wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,ex4s-n243-f6-e-s42,ex4s-n243-f6-e-s43
   (1 warm + 3 timed). Then: post1491.py D=dn1 L=lo1; stop condition (fur, flicker per seed) first; picture rows
   (adapt tt-project/t1474/qual1474.sh); note `ROWS flash lofi`.
2. if L holds: first keyframe (-a-) and text (-t-, scene mo) cells; then qk and ff arms.
3. profile: pr1 at 243 frames, pr2 at 362 frames (TT_METAL_STREAMING_PROFILER=1, ops CSV, jit_prof cache needs a
   first compile: design still open, see tt-project/t697/run697.sh and test_t697_drive.py); note `ROWS flash forward split`.
4. cut list + result.json (message for the chat, cells, cells_unrunnable, followups for arms that hold).

## State
- (updated below after each step)
- 00:47 PST: job 1 of 7 = blx04 job 014 (chain `lofi1`, blocks dn1 and lo1, each 1 warm + seeds 44 42 43 at
  10 s first + last). Detach rc file: tt-project/state/runs/5526/lofi1.rc; chain marker tt-project/t1491/lofi1.done.
  Clips in /home/smarton/fasth3/data/t1491/out/{dn1,lo1}/. Start proof: lofi1.collect.log.
  Next: `python3 tt-project/t1491/post1491.py --out /home/smarton/fasth3/data/t1491/rows D=dn1 L=lo1`, then the
  stop condition (fur line 4, flicker line 1 per seed), picture rows with qual1491.sh (a sed copy of
  t1474/qual1474.sh: /data/t1474/ -> /data/t1491/, TAB under data/t1491/post, QUAL_ONLY='ex4s-n243-f6-e-*'),
  bgstab by hand (qual runs it only for mos/cams), note `ROWS flash lofi`, `ttp obligation progress o569`.
- Profile facts (t697): the ops CSV is written only at mesh close; no op names in it (names need a Tracy run with
  TTNN_OP_PROFILER=1, or the known program order); profiled kernels need their own cache (jit_prof, cold 227 s in
  t697); teardown about 13 s per 1,000 ops; a silent teardown is ended by the broker (print every 30 s);
  driver must record ttnn._ttnn.get_device_operation_id() at each step for the step boundaries.
- 00:52 PST job 014 (job 1 of 7) ended clean (exit 0, both blocks kept all clips). Rows: /home/smarton/fasth3/data/t1491/rows/ROWS-time-1491.txt.
  Flash 10 s first + last, median of 3 timed calls after 1 warm, same noise as task 1474's dense clips:
  D (dense, floor) call 15.10 s (15.51 with text encode), forwards 2.31 2.23 2.23 2.22 2.23 2.22, denoise 13.46, decode 1.29, pic enc 0.16.
  L (SDPA matmuls LoFi) call 13.04 s (13.36 with text encode), forwards 1.95 1.88 x5, denoise 11.34, decode 1.31. Saving 2.06 s a clip (0.345 s a forward).
  His table: dense 15.22, sparse 12.87. Host load 25-27 (1 min) during the job.
- 00:57 PST picture rows done (qual1491a rc 0): table /home/smarton/fasth3/data/t1491/post/QUAL-lo1-vs-dn1.txt, look files post/lo1-vs-dn1/look/.
  Scripts: tt-project/t1491/qual1491.sh <arm> <dense> (sed copy of qual1474.sh; bgstab must be run by hand for ex4s clips:
  fasth3-cpu python tt-project/t990/bgstab.py --pairs <label dense.mp4 arm.mp4> --out rows.jsonl --viz dir; ratio_own line 1.10), same1491.py.
- NEXT (in order): (1) look at the 2x crop sheets, then the table; apply the stop condition; bgstab; note "ROWS flash lofi"; obligation progress.
  (2) if L holds: one job for L's other cells (dn2/lo2 with -a- and -t- plans), one job for dn+qk+ff; (3) profile mode (not written yet):
  driver copy records module op-id ranges (patch tt_dit Module.__call__, ttnn._ttnn.get_device_operation_id() before/after) on the capture
  forward, pr* block needs a 30 s heartbeat during teardown, mkdir /home/smarton/fasth3/data/t1491/jit_prof, device-lint --cold, skip decode
  if safe; analysis maps replay rows by GLOBAL CALL COUNT + EXECUTION to buckets. One length a job (pr1 243 frames, pr2 362 frames).
  Jobs used: 1 of 7.

## 01:07 PST 12-08: step 2 closed, step 3 (profile) design
- Picture verdict of L (SDPA matmuls LoFi) against Dn, 10 s first + last, seeds 44 42 43: flicker line 1 MISS on 3 of 3 seeds
  (static_text 0.304 against 0.166, static_leaves 0.304 against 0.164), pulse MISS (0.0863 against 0.0356), fur/eyes/luma/last
  frame HOLD. Background stability (bg1491a, rows post/lo1-vs-dn1/bgstab/rows.jsonl): ratio_own 1.307 | 1.029 | 1.229,
  mean 1.19 against the line 1.10: MISS. VBench not run (both Beanfield scoring hosts rc 255).
  STOP CONDITION TRIGGERED: lofi-other-cells and qkv-ff-arms do not run (cells_unrunnable). Note `ROWS flash lofi` posted 01:03 PST.
- Seconds: Dn call 15.10 s (forward 2.23 s), L 13.04 s (forward 1.88 s), -2.06 s a clip. His dense 15.22, sparse 12.87.
- Jobs used: 1 of 7 (job 014). The stop frees the fidelity jobs: up to 2 jobs a length for the profile.
- Profile design (pr<k> blocks of run1491.sh, env T1491_PROF=1 → drive_flash1491.py imports prof1491.py):
  * traces are captured at pipeline warm-up (load), so the op-id hooks go in BEFORE create_pipeline: class patches of tt_dit
    Module.__call__ and ttnn FastOperation.__call__ recording (name, op id before/after); dump JSON after load and per clip.
  * profiled clips skip the decode: the driver's decode wrapper raises prof1491.Stop, caught around _render (teardown writes
    the ops CSV only at mesh close, about 13 s per 1,000 ops; a silent teardown is ended as hung → 30 s heartbeat in pr*).
  * own kernel cache /home/smarton/fasth3/data/t1491/jit_prof (mkdir first; cold: device-lint --cold).
  * analysis split1491.py: ids with >1 EXECUTION are trace replays; per id median over replays of the device mean of
    DEVICE KERNEL DURATION [ns]; id → module path / op name from the hook records; buckets sum beside the unprofiled
    forward (2.23 s at 10 s); overhead = profiled forward - unprofiled forward; fasth3-reconcile bucket against the measured
    LoFi saving (0.345 s a forward) and tasks 702/847/1474.
- NEXT: write prof1491.py + driver hooks + pr* heartbeat, CPU collect proof, device-lint --cold, submit
  `ttp detach prof1 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1491/chain1491.sh prof1 pr1=<plan>`;
  then pr2 at 362 frames; table + note `ROWS flash forward split`; cut list; result.json; obligation receipt o569.

## 01:13 PST 12-08: profile mode written, job A submitted
- Code committed 448829be5787: prof1491.py (op-id hooks on tt_dit Module.__call__ and ttnn FastOperation/Operation.__call__,
  Stop before the VAE decode, mark, dump), drive_flash1491.py (T1491_PROF install at import, dump per clip, PROF_NEED gate),
  run1491.sh (pr* labels: jit_prof cache, streaming profiler + ops CSV named by job, 30 s heartbeat).
- The driver builds the pipeline with warmup=False: programs compile and traces are captured in the warm (w) clip; replays
  repeat the capture-time GLOBAL CALL COUNT ids. TTNN_OP_PROFILER is left off (t697 used it only for the Tracy names pass);
  op names come from my hooks (records in out/pr<k>/prof.<job>.json).
- CPU proof (collect-only, 1 test, rc 0) for pr1 (243 frames) and pr3 (362 frames) at 01:08 PST; box checks at 01:09 PST fine.
- Coordinator update 01:10 PST: next note carries one line on what the 2x crop sheets and the played pair with the 8x
  difference video (seed 44, sign text, leaves) show by eye. Commit chain log and state files after each chain step.
- Job plan (cap 7, 1 used by lofi1): A prof1 pr1 243 cold (submitted 01:12 PST, detach rc file state/runs/5526/prof1.rc),
  B prof2 pr2 243 warm cache, C prof3 pr3 362 cold, D prof4 pr4 362 warm. One job in the line at a time.
- NEXT: while A runs, the by-eye line and split1491.py (analysis: section "profile design" above). After A: check
  out/pr1/ops.<job>.csv (non-empty), prof.<job>.json, run.last.log; tp-commit prof1.{log,state,spec,ran,done,refused}; run
  split1491.py through fasth3-cpu; then B (or C when A's CSV already holds a steady forward).
