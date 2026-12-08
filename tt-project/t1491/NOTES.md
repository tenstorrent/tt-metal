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

## 01:22 PST 12-08: job A running (blx04 job 022), prof3 chained, split script written, hand-off waiting

- Job A = `prof1` = blx04 job 022 (pr1, 243 frames, cold profiled kernel cache), submitted 01:12 PST. Its first
  clip (`pr1-wex4s-n243-f6-e-s44`, programs compile and traces are captured in it) ended at 01:19 PST with Stop
  before the decode: 21,573 hook records, op id 18,063; denoising ended at 186 s of the clip, the audio section took
  106 s (compile). The second clip did NOT run: `out/pr1/stopped` says 106 s left, 350 s needed. So job A's data is
  the first clip only: forward 1 = compile + capture, the later forwards = trace replays (executions >= 1 in the
  CSV, if the capture clip replays; the CSV tells). At 01:21 PST the job was still writing `out/pr1/ops.022.csv`
  (0 bytes until mesh close); `out/pr1/prof.022.json` (1.36 MB) and `out/pr1/progress.jsonl` are there.
- `seq1491.sh` (detached as `seq3`, rc file `tt-project/state/runs/5526/seq3.rc`, log `seq3.log` beside it) waits
  for `prof1.done`; on exit 0 or 7 with a non-empty ops CSV and prof json in out/pr1 it submits `prof3` =
  `pr3=wex4s-n362-f6-e-s44,ex4s-n362-f6-e-s44` (362 frames, job 3 of 7). Exit 3 or 4 of seq3: prof3 not started.
- `split1491.py` is written and compiles, NOT yet run on real data. Run:
  `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I tt-project/t1491/split1491.py
  /home/smarton/fasth3/data/t1491/out/pr1/prof.022.json /home/smarton/fasth3/data/t1491/out/pr1/ops.022.csv
  --unprofiled-ms 2230 --out /home/smarton/fasth3/data/t1491/rows/split-10s > /dev/null`, then read
  `rows/split-10s.txt` in pieces (head -30, then `grep -A 16 BUCKETS`). Expect to refine: the shift (0 or 1) of the
  op-id ranges, the forward group (`--nexec`), and the RULES regexes after reading the top (path, op) rows.
- By-eye line of the 01:10 PST update: posted at 01:20 PST (note `ROWS flash lofi by eye`): colour video NO, 8x
  difference video YES faint (sign text, leaves stronger; outlines on banner, price tag, poster, shelf edges, hose
  reel in a 30-frame average); shimmer at playback speed not judged (stills).
- Jobs used: 2 of 7 (014 lofi1, 022 prof1); prof3 will be the 3rd. Job B (`prof2`, pr2 243 warm cache) only if
  job A's CSV has no complete replay of the forward; job D (`prof4`, pr4 362 warm cache) the same for C.

NEXT (the wake, standard tier): 1) `cat tt-project/t1491/prof1.done tt-project/t1491/prof3.done`; tail of
`state/runs/5526/seq3.log`; tp-commit the changed chain files (`prof1.*`, `prof3.*`). A failed job: quote the first
error line and the last 20 lines of `out/<label>/run.last.log`. 2) run split1491.py on pr1 (and pr3 with
`--out rows/split-15s`; the unprofiled 15 s forward: task 1474's rows, else marked an estimate), refine the rules,
tp-commit. 3) table: buckets + device gaps + host outside the trace = profiled forward (wall s per forward from the
marks); profiler overhead = profiled - unprofiled (2.23 s at 10 s, job 014) as its own bucket. 4)
`fasth3-reconcile bucket` beside: this task's LoFi saving 345 ms a forward (SDPA matmuls), tasks 702/847 (10Eros
step table), 721 (ff1/to_qkv LoFi), 791 (to_out), 648 (AdaLN), 1474 (floor 2.40 -> 2.23 s). 5) notes
`ROWS flash forward split` (10 s, 15 s), `ttp obligation progress o569`. 6) cut list + result.json `message`
(gap: dense 15.10 s vs his dense 15.22 matched; vs his sparse 12.87; vs 8.0 s), cells, cells_unrunnable
(lofi-other-cells, qkv-ff-arms: stop condition), `ttp obligation receipt o569`, `tp-commit --check`.

## 01:42 PST 12-08 (run 5540): job 022 left no CSV, drivers fixed, job 030 (10 s) run, 15 s job sequenced
- Job 022 (prof1, 10 s, whole clip profiled): `ops.022.csv` 0 bytes, `prof.022.json` fine. Cause: the ops CSV is
  written only at mesh close, after one `ops-csv` thread decodes what the 288 host FIFOs (32 chips x 9 streams) still
  hold: up to 7/8 x 128 MiB x 288 = 34 GB at about 63 MB/s (job 702's numbers), about 500 s. The 600 s limit cut the
  close after 155 s; the broker's health gate then found the chips at the busy clock and reset the box itself.
- Fix, commit 1a6a5f86165f: a profiled clip raises `PROF.Stop` at `SectionStart audio` (right after forward 6;
  `T1491_PROF_STOP`), and `run1491.sh` sets `TT_METAL_STREAMING_PROFILER_FIFO_MB=32` for `pr*` labels (close bounded
  at about 130 s, about 4 s per MiB). The JIT cache `jit_prof` is warm for 243 frames (job 030: denoise starts at 8 s).
- Op ids (job 022 marks): DenoiseStep k is marked at the END of step k. Step 1 = ids 5010..8899 (set-up, compile,
  capture; its last 1,125 ids 7774..8899 are the first full forward), steps 2-6 advance 1,125 ids each (8899, 10024,
  11149, 12274, 13399, 14524). So forward k = ids [opid(step k-1), opid(step k)), NOT a replay of the same ids. The
  hook records in `prof.<job>.json` (`recs`: [kind m|o, name, object id, id before, id after, depth, seq]) cover every
  id of every forward (1,117 op records a forward), so names come straight from the records of that forward.
- Profiled forward 2.19-2.21 s (jobs 022 and 030) against 2.225 s unprofiled: profiler overhead a forward is about 0.
- Job 030 (prof2, `pr2=ex4s-n243-f6-e-s44`), submitted 01:38 PST: Stop at 01:40:12 PST with 17,472 records, op id
  14524; then the mesh close writes `/home/smarton/fasth3/data/t1491/out/pr2/ops.030.csv`.
- `seq3b` (detached, run 5540) waits for `prof2.done` and starts chain `prof3` (`pr3=ex4s-n362-f6-e-s44`, the 15 s
  job, cold denoise programs) only if prof2 left a non-empty CSV. Jobs used: 014, 022, 030 (3 of 7).
- Next: 1) check `ops.030.csv` is non-empty, read the `missed` / `capture:` lines of `out/pr2/run.last.log`, how
  many forwards have rows on all 32 chips (32 MiB FIFOs keep only the newest frames; under one full forward: one
  more job at 64 MiB). 2) rewrite `split1491.py` for forwards by op-id range from the DenoiseStep marks (median over
  the complete forwards), run via `fasth3-cpu` with `python -I`, `--out /home/smarton/fasth3/data/t1491/rows/split-10s`.
  3) same for the 15 s job. 4) reconcile, notes `ROWS flash forward split`, cut list, result.json.

## 01:50 PST 12-08 (run 5540): job 030 (10 s) split done; job 032 (15 s) running

Job 030 (chain prof2, label pr2, 243 frames, seed 44, first + last): CSV written (`/home/smarton/fasth3/data/t1491/out/pr2/ops.030.csv`,
35.7 MB, 343,605 rows; marks in `prof.030.json`). Mesh close with 32 MiB FIFOs took 130 s (01:40:13 to 01:42:23 PST); the consumer
missed 9.78 GB of frames, so forwards 1-3 are partial and forwards 4, 5, 6 have every row (1,125 ids x 32 chips = 36,000 rows each).

`split1491.py` rewritten: a forward = the 1,125 op ids before each DenoiseStep mark (op ids 8899, 10024, ... 14524; CSV id = hook id,
shift 0), names from the hook records, median over the complete forwards. Run:
`tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I tt-project/t1491/split1491.py <prof.json> <ops.csv> --unprofiled-ms N --out <prefix>`
Output of 10 s: `/home/smarton/fasth3/data/t1491/rows/split-10s.{txt,json,ids.csv}`.

10 s, ms a forward (mean chip, forwards 4-6; profiled wall 2,206.5; unprofiled 2,225 from task 1474):
| bucket | programs | ms | share | fastest chip | slowest chip |
| attention SDPA op (ring matmuls, softmax, ring gather) | 47 | 1,476.4 | 66.9% | 1,382.1 | 1,528.0 |
| ff1 (gather + matmul) | 47 | 230.9 | 10.5% | 225.8 | 238.8 |
| to_qkv (gather + matmul) | 47 | 170.7 | 7.7% | 160.2 | 190.3 |
| to_out (gather + matmul) | 47 | 118.1 | 5.4% | 85.7 | 198.9 |
| ff2 (matmul + reduce-scatter) | 47 | 99.8 | 4.5% | 95.6 | 107.3 |
| norms (norm1, norm2, norm_q, norm_k, norm_out) | 189 | 50.1 | 2.3% | 48.0 | 53.6 |
| in and out (projections, embeddings, AdaLN-out, sampler step) | 43 | 18.3 | 0.8% | | |
| scale, shift and gate matmuls (12 a block) | 564 | 17.9 | 0.8% | | |
| heads split and join | 94 | 16.8 | 0.8% | | |
| sum of op buckets | 1,125 | 2,199.0 | 99.7% | | |
| device gaps between kernels | | 5.9 | 0.3% | | |
| host outside the device span | | 1.5 | 0.1% | | |
| profiler overhead (profiled - unprofiled) | | -18.5 | (inside run-to-run spread) | | |

Finding: the chips' cycle counters do not run at one rate (1.35 cycles per ns idle, 1.12-1.21 inside a forward), so the split uses
the CSV's ns column; cycles only size the gaps, at each chip's own rate over the forward. Kernels do not overlap on a chip.
The forward is device-bound: 99.7% is kernel time, host gaps about 7 ms.

State: chain prof2 done (`prof2.done`). `seq3b` started chain prof3 = `pr3=ex4s-n362-f6-e-s44` (15 s): blx04 job 032 submitted
01:43:19 PST, running at 01:47 PST (out dir `/home/smarton/fasth3/data/t1491/out/pr3/`, `ops.032.csv` 0 bytes until mesh close).
Jobs used: 014, 022, 030, 032 (4 of 7).

Next step: when `seq3b.rc` exists (`ttp detach --check tt-project/state/runs/5540/seq3b.rc`): run split1491.py on
`out/pr3/prof.032.json` + `ops.032.csv` with `--out /home/smarton/fasth3/data/t1491/rows/split-15s` and the 15 s unprofiled
forward of task 1474; if under one complete forward, one more job at 64 MiB FIFOs (`run1491.sh`). Then note
`ROWS flash forward split` (15 s), `fasth3-reconcile bucket` lines, obligation receipt o569, result.json with the ranked cuts.

## 01:54 PST 12-08 (run 5540): 15 s split done (job 032); unprofiled 15 s twin submitted (chain dn15, job 036)

Job 032 (chain prof3, label pr3, 362 frames, seed 44, first + last): `out/pr3/ops.032.csv` 41.3 MB, close as before; forwards 5, 6
complete. Split: `/home/smarton/fasth3/data/t1491/rows/split-15s.{txt,json,ids.csv,stdout}` (run with `--unprofiled-ms 4400`, a
placeholder: 4.40 s is HIS branch's forward on blx04, not ours; task 1474 never ran this cell with fit512 + floor).
15 s, ms a forward (mean chip, forwards 5-6; profiled wall 4,399.1):
SDPA 3,355.1 (76.3%; fastest chip 3,210.3, slowest 3,441.4) | ff1 327.4 | to_qkv 239.8 | to_out 181.4 (124.3-317.9) | ff2 138.9 |
norms 74.0 | scale/shift/gate 28.2 | heads 24.1 | in and out 23.4 | sum 4,392.2 (99.8%) | device gaps 5.0 | host outside 1.9.

Chain dn15 = `dn3=wex4s-n362-f6-e-s44,ex4s-n362-f6-e-s44` (unprofiled warm-up + timed clip, same cell): blx04 job 036 submitted
01:51:32 PST. It gives the unprofiled 15 s forward (profiler overhead bucket) and the call seconds of 15 s first + last with
task 1474's fixes (his table 27.77 s; as served 29.63-30.02 s). Out dir `/home/smarton/fasth3/data/t1491/out/dn3/`
(`progress.jsonl`: DenoiseStep t per forward; `run.last.log`). Jobs used: 014, 022, 030, 032, 036 (5 of 7).

Notes posted: `ROWS flash forward split` 10 s (2 parts), 15 s (2 parts, the second with the checks against tasks 697, 702, 721,
791, 1474). Reconcile lines: `/home/smarton/fasth3/data/t1491/rows/reconcile-10s.txt` (each A/B cut a part of its bucket, none
removed a stage; no saving exceeds its bucket; task 697's profile of 10Eros-Max at the same shape is within 8% a bucket).

Next step: when `dn15.rc` exists: read the timed clip's forwards and call from `out/dn3/progress.jsonl` / `run.last.log`
(grep T1205 or the call line as in job 014), rerun split1491.py on job 032 with the true `--unprofiled-ms`, tp-commit
`dn15.*`, note the 15 s overhead row and the cell's seconds, `ttp obligation receipt o569`, write result.json (ranked cuts).
Cut list inputs at 10 s first + last (call 15.10 s = forwards 13.46 + decode 1.29 + picture encode 0.16 + rest 0.19):
attention op 1.476 s a forward = 8.86 s a clip; ff1 1.39; to_qkv 1.02; to_out 0.71; ff2 0.60; norms 0.30; other ops 0.32;
host gaps 0.04; outside the forwards 1.64. 8.0 s needs the attention op at 2.0 s a clip or less (-77%) with nothing else cut.

## 02:35 PST 12-08 (run 5549): cut list for the 02:00 PST update

Done this run:
- job 036 (dn15 chain, 15 s first + last, seed 44, unprofiled): call 29.32 s with text encode; forwards 4.468, 4.387,
  4.406, 4.416, 4.416, 4.410 s (sum 26.50); text 0.50, picture encode 0.16, audio 0.07, decode 1.90, rest 0.14.
  Unprofiled forward 4,413 ms -> split-15s rerun with `--unprofiled-ms 4413`: profiled wall 4,399.1, overhead -13.9 ms.
- `chips1491.py` (commit 83d62d128847) -> `/home/smarton/fasth3/data/t1491/rows/chips-10s.txt`, `chips-15s.txt`.
- The ops CSV cannot split the attention op into phases (one span a program a chip; every RISC column = the span).
  What it gives (mean chip; fastest / slowest), ms a forward:
  10 s: fixed cycles 1,658.2 M at 1.35 GHz = 1,228.3; clock under load (1.12-1.21 GHz) +183.0 (144 / 254);
        extra cycles on 24 of 32 chips +65.1 (0 / 110); sum 1,476.4. In-kernel share of a core 0.950.
  15 s: 3,878.8 M = 2,873.2; clock +404.0 (304 / 520); extra +78.5 (0 / 163); sum 3,355.7. In-kernel share 0.883.
- Chips run in lockstep: the to_out spread (86-199 ms) is waiting for the slowest chip's attention.
- Cut list (10 s first + last, 15.10 s without text encode): see `/home/smarton/fasth3/data/t1491/post/notes/cut-{1,2,3}.txt`
  (the note `ROWS flash cut list`, 3 parts, each under 1,100 characters).
- Floor: every cut that holds its picture lines is in; gap to 8.0 s is 7.1 s; attention would have to go from
  1,476 to 293 ms a forward.
- Jobs used: 014, 022, 030, 032, 036 (5 of 7). No job is running or queued.

Not run: the phase-split job (kernel patch with per-phase cycle sums + zone CSV; needs a CPU proof and its own
TT_METAL_HOME copy of the kernel source): follow-up. No QKV / FF fidelity arm, no other cell of arm L (end condition).

Next step: post the three note parts with `ttp note`, `ttp obligation receipt o569`, `tp-commit --check`,
write result.json (status done, no_push).
