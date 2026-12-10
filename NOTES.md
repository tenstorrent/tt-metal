# t1667 notes (ref2va 4x8 rung at 212,992 rows; resize on a thread pool)

## Done
- Stop rule (a) holds: 13 s 1344x768 + one full-length video + audio reference packs at most 212,887 rows
  (3,008-token prompt cap, all 95 match-mode reference sizes) <= 212,992. 14 s tops at 223,616 and 15 s at 233,711:
  both stay on 240,640, no rung needed (rows.py in the root's tt-project/t1667/).
- Rule committed before any clip: root commit ee2aed273702 (tt-project/t1667/RULE-1667.txt, rows.py).
- Rung + its selection test: f70f9cc2bc0e on this branch (pipeline_minimax_h3.py ladder, test_policy_minimax_h3.py
  ::test_ref2va_4x8_rung_for_a_13s_clip_with_a_full_length_reference). Committed with
  SKIP=check-models-do-not-import-tests (hook fails on an untouched LTX tool file, models/tt_dit/tools/diffvae_bench.py).
  The test is NOT yet run (CPU tests go to yyz2-c31u02, checks stage /mnt/raid/smarton/fasth3-checks, wrap
  bin/fasth3-checks-wrap); it must also run on base 1eb139608025 (2 of 4 cases fail there).

## Boxes at 14:18 EST 12-09
- yyz2-d30u08: has tree-c1c2bd5c8ad3, build a29b7b89691c, transformer_ref, HyperFlow adapter. Lock held by FastH3
  task 1661 with 5 waiting; spec: use it only when no other FastH3 task's job waits for its lock.
- f201: gate1597.sh says BUSY (task 15534 of another project); no transformer_ref there.
- c21u08, d26u08 banned; cs04, f202, om-f3-gbh01/02 and the project host frozen.

## Next
1. Rung test on yyz2-c31u02 (head and base).
2. Pair: driver/job/chain in root tt-project/t1667/ from the t1663 precedent (job1663.sh, chain1663.sh,
   drive1663.py, stage1663.sh) for yyz2-d30u08; OLD arm = bucket_ladder without 212992; chain takes the lock only
   when nobody waits; detached; then `waiting`.
3. Cell 2: thread pool in packing_ref2va.prepare_reference_frames (492-523), test in
   test_references_minimax_h3.py, timing on yyz2-c31u02, own commit.

## State at hand-off of run 6361 (2026-12-09 14:55 EST): nothing landed, no device job ran

Done:
- Rung: f70f9cc2bc0e (code + test). Test on yyz2-c31u02 through fasth3-checks-wrap: head 4 passed; base 1eb139608025
  with the head's test file 2 failed (211183 and 212887 select 240640), 2 passed.
- Resize: 0fb9fdc8bf9c (thread pool, cap MINIMAX_H3_REFERENCE_RESIZE_THREADS, default 8, 1 = old loop; one log line
  `ref2va: reference prepare N s` in the pipeline). Timing on yyz2-c31u02 (8 of 64 CPUs, nice 19, load 6-15),
  328 frames 1920x1080 -> 1344x768: one thread min 11.5 s / median 12.2 s; 8 threads min 2.23 s / median 2.43 s;
  same array (sha256 equal). Its test file is SKIPPED as shipped there (importorskip of the minimax-h3 diffusers
  branch); with stand-in modules (tt-project/t1667/t1667_ref_stubs.py, run only) the 8 new cases pass on head and base.
- Root commit 372e7961c7cb: tt-project/t1667/ pair scripts (drive1667.py, job1667.sh, stage1667.sh, chain1667.sh,
  mkref1667.sh, prompt.txt, README-pair.md), measure1667.py + mktest1667.py (tested on synthetic arms on
  yyz2-c31u02: 46 s for 328 frames 1344x768), time_resize.py, run_tests.sh. Written by subagents; syntax-checked
  and killscan-clean, NOT reviewed line by line by me and never launched.
- origin/ltx-rt was 29a433ebbce3; build key of the head a29b7b89691c (staged on yyz2-d30u08 already).

Left (in order):
1. Review job1667.sh / drive1667.py / chain1667.sh against t1663's precedent (stop path, flock, holders, 570 s
   budget, `packed sequence N -> bucket R` check, OLD arm = bucket_ladder without 212992).
2. Reference clip: no own clip with sound was found; make one (1920x1080, 24 fps, >= 14 s, with sound) with
   mkref1667.sh from an own H3 clip with audio, fit prompt.txt to it.
3. Box: yyz2-d30u08 only when `ttp lock --probe yyz2-d30u08` exits 0 and `ttp occupancy yyz2-d30u08 --step test`
   is free. The box has no HyperFlow `transformer_ref` weight leaf at 13 s: job old-1 builds it (about 6.5 min)
   and exits 7; old-2 renders. Launch: see README-pair.md (`ttp detach t1667-chain --idle-ok ...`).
4. Read the pair by RULE-1667.txt (measure.json, pair.mp4, crops), `FIRST:` note, verdict.
5. Land: rung alone (only if saving >= 1.5 s a step and the rule passes), resize alone, each from a land branch off
   origin/ltx-rt; ttp checks, ponytail review, ttp push detached; landed note, sulphur note, LTX-RT-SERVE.txt line 1.
   The resize's own test needs an environment where test_references_minimax_h3.py is not skipped.

## Run 6381 (12-09, from 14:40 EST)
- Pair scripts reviewed against tt-project/t1663: three fixes in chain1667.sh (stop path waits for the box job, lock take
  with `--timeout 20`, last line on a stop), root commit 1b2a1d23ac6b. Open notes of the review: ttp ends a detached chain
  by SIGKILL, so a box job then runs on to its own deadline (at most 570 s) without the lock; stage1667.sh holds the lock
  during its local work; measure1667.py marks an N or noise mismatch as a miss but exits 0 (read `verdict`).
- Own reference source with sound: /home/smarton/fasth3/data/t1573/lane-yyz2-c21u08/out/flashon-f1c/flashon-f1c-ex4s-n362-f6-a-s42.mp4
  (1344x768, 24 fps, 15.08 s, aac; hedgehog and rabbit at a counter, speech). Make ref.mp4 from it:
  `tt-project/t1667/mkref1667.sh <that file> 14.5`, then fit /home/smarton/fasth3/data/t1667/in/prompt.txt to the scene.
- Coordinator update 14:53 EST: stop rule first, as a timing-only job (a few denoise steps of rung 240,640 and of 212,992
  in one job) on f201 if it can be done there; the picture pair stays on a Beanfield box. c21u08 and d26u08 are with Quad
  until about 17:00-17:30 EST; d30u08 has three Flash tasks ahead of this one.
- f201 at 15:10 EST: gate1597.sh GO, lock free, occupancy free. Its folder has the tip build (build-a29b7b89691c), base H3
  and the HyperFlow adapter, no `transformer_ref` (62 G) and no leaf. The copy from blx04 runs at about 1 MB/s, so the
  62 G can only come from Hugging Face on the box (MiniMaxAI/MiniMax-H3, no token, as box1597.sh does for `transformer`).
  submit1597.sh sends only the Flash body (`job1597.sh flash`), so a ref2va timing job needs a body and a submit of its own.
- Landing order unchanged: resize alone (0fb9fdc8bf9c) from a land branch off origin/ltx-rt (29a433ebbce3); rung
  (f70f9cc2bc0e) only after the pair passes RULE-1667.txt.

### Run 6381, 15:20 EST: f201 timing job (coordinator's order of 14:53 EST), state
- `transformer_ref` (62 G, 16 files) is on f201 from Hugging Face by `tt-project/t1667/box1667.sh` (root commit after 1b2a1d23ac6b);
  the sha256 check against blx04's list runs there; marker `/home/smarton/fasth3-f201/DONE-transformer-ref`, log
  `/home/smarton/fasth3-f201/tmp/box1667.log` (`SHA_OK transformer_ref: 16 files ...`, `BOX1667_END rc 0`). Ledger #8760.
- Reference clip made: `/home/smarton/fasth3/data/t1667/in/ref.mp4` (1920x1080, 24 fps, aac, 14.5 s). Prompt not yet fitted.
- Left for the timing job: driver timing mode (both arms in one process, a few denoise steps each), an f201 body
  (job1667.sh with f201 paths, hostname om-f2-gbh01, the stop path of 610bb9728a6a as job1597.sh has it), a submit (same gate
  and broker call as tt-project/t1597/submit1597.sh), the rung head's tree on f201 (`stage1597.sh tree <commit>`), `in/t1667/`.
- Nothing sent to a device yet. No land branch yet.

## Run 6381, 15:37 EST: resize landed; f201 timing job being built

- Cell 2 (resize) LANDED: ltx-rt f45ee407c95dc6400ca714e15b36277108b3f2db (cherry-pick of 0fb9fdc8bf9c on 29a433ebbce3).
  `ttp checks` 4 passed, ponytail pass (run 6381 ponytail.json), exact-id tests on yyz2-c31u02 (8 cases pass).
  Done after it: `landed:` note, note to sulphur cd734e5052ff4256, LTX-RT-SERVE.txt line 1 (backup .bak-1209m),
  off key added to its line 2 (MINIMAX_H3_REFERENCE_RESIZE_THREADS=1).
- Stop rule first, on f201 (coordinator update 14:53 EST): root files `tt-project/t1667/drive1667.py`
  (new arm `T1667_ARM=timing`: one process, OLD then NEW ladder, `T1667_TIMING_STEPS` steps each, the step event
  raises to end the call; writes `$T1667_ROOT/timing/{rows.jsonl,done,stopped}`) and `tt-project/t1667/job1667f.sh`
  (job1597.sh for this driver; args `flash <tag> <budget> <label> timing <tasks file>`). Untested on a device.
- Still to do for the f201 job: `submit1667f.sh` (submit1597.sh calling bin/job1667f.sh), `chain1667f.sh`
  (occupancy, `ttp lock --timeout 1500 f201 --` around submit + verdict wait, new tag on STOPPED), stage on f201:
  `in/t1667/{drive1667.py,ref.mp4,prompt.txt}`, `bin/job1667f.sh`, `tree-f70f9cc2bc0e` (copy of tree-2b2e9aef9905 +
  files that differ), `tasks/t1667.env` (T1597_TREE=tree-f70f9cc2bc0e, T1597_BUILD=build-a29b7b89691c,
  T1667_TIMING_STEPS=4); ledger entry; then `ttp detach t1667-f201 --idle-ok "waits on the f201 broker" -- bash chain1667f.sh`.
- Then: `FIRST:` note with OLD/NEW seconds a step; under 1.5 s saved: nothing lands. Else the picture pair on a
  Beanfield box (chain1667.sh) and the rung landing from its own land branch (cherry-pick f70f9cc2bc0e).

## Run 6381, 15:50 EST: f201 timing chain launched

- Rung land branch `ttp/t1667-h3-ref2va-4x8-ladder-a-rung-at-the-full--land-rung`, head
  88aa69b23bb02b1d58d4e553064782b46ffa4a54 (= ltx-rt f45ee407c95d + cherry-pick of f70f9cc2bc0e; +17/-1; build key a29b7b89691c).
  Not checked, reviewed or pushed yet: it lands only after the timing row and the picture pair pass RULE-1667.txt.
- f201 staged (ledger #8761; #8760 for transformer_ref): `tree-88aa69b23bb0`, `bin/job1667f.sh`, `tasks/t1667.env`
  (T1597_TREE=tree-88aa69b23bb0, T1597_BUILD=build-a29b7b89691c, T1667_TIMING_STEPS=4), `in/t1667/{drive1667.py,ref.mp4,prompt.txt}`.
- Chain: `ttp detach t1667-f201 ... bash tt-project/t1667/chain1667f.sh` (pid 1807908), log
  `tt-project/state/runs/6381/t1667-f201.log`, rc file beside it; per-job logs and the copied `done` / `rows.jsonl` in
  `/home/smarton/fasth3/data/t1667/f201/`. Last line: `CHAIN1667F DONE job <tag>: {done json}` (saving_s_a_step,
  old/new steady_mean_s, load1), `CHAIN1667F FAILED: <why>` or `CHAIN1667F HELD: ...` (box busy, nothing ran: relaunch
  with T1667_GEN=<next letter>). A relaunch with the same T1667_GEN adopts the jobs its state file names.
- Prompt fitted to the hedgehog/rabbit counter scene: `/home/smarton/fasth3/data/t1667/in/prompt.txt` (829 chars),
  same text in `tt-project/t1667/prompt.txt`.
- Next: read `done`; `ttp note "FIRST: OLD <s> / NEW <s> a step (steps 2-4), saving <s>, load <l>"`. Under 1.5 s a
  step: nothing lands (stop rule b), hand off the row as a proposal, undo ledger #8761 and #8760 if no further f201 job.
  At or over 1.5 s: picture pair on a Beanfield box (`ttp detach t1667-chain ... chain1667.sh 88aa69b23bb0...` when
  d30u08's lock is free and no Flash job waits; c21u08/d26u08 only after Quad's back-note), read by RULE-1667.txt
  (a dated addendum if the head's tip differs from 1eb139608025), then tests by id on yyz2-c31u02, `ttp checks`,
  opus ponytail review, `ttp push --detach` from the land-rung branch, `landed:` note, sulphur note (one more warm-up
  shape), LTX-RT-SERVE.txt line 1.

## State at the hand-off of run 6381 (15:42 EST, 2026-12-09)

- Resize cell: landed, f45ee407c95dc6400ca714e15b36277108b3f2db on ltx-rt; landed note, sulphur note cd734e5052ff4256 and LTX-RT-SERVE.txt line 1 done.
- Rung cell: land head 88aa69b23bb02b1d58d4e553064782b46ffa4a54 (f45ee407c95d + f70f9cc2bc0e), 21 policy tests pass on yyz2-c31u02; no `ttp checks`, no review, no push yet.
- f201 timing chain (`ttp detach t1667-f201`, pid 1807908) runs: job 604 (tag t1667-tm-a1) submitted 15:36 EST; at 15:40 EST the device was open and the reference read, no result file yet, f201 load 20.8.
  The chain prints its last line (`CHAIN1667F DONE|FAILED|HELD`) into tt-project/state/runs/6381/t1667-f201.log only when it ends; per-job lines are in /home/smarton/fasth3/data/t1667/f201/<tag>.log.
- Next step on wake: `tail -n 3 /home/smarton/fasth3/tt-metal/tt-project/state/runs/6381/t1667-f201.log`, then `cat /home/smarton/fasth3/data/t1667/f201/done`.
  DONE: `ttp note "FIRST: ..."`, stop rule (saving under 1.5 s a step: nothing lands, undo and close ledger #8761 and #8760).
  At or over 1.5 s: picture pair on a Beanfield box by chain1667.sh with head 88aa69b23bb0 (dated addendum to RULE-1667.txt for the tip f45ee407c95d), then the rung landing.
  FAILED: read the job's flash.log on f201, fix drive1667.py, rsync to f201 in/t1667/, tp-commit, relaunch with T1667_GEN=b.

## Run 6393 (15:45-16:05 EST, 2026-12-09): the f201 timing job failed, fixed, sent again behind the Flash sweep

- Chain `t1667-f201` (run 6381) ended rc=6. Job a1 built the HyperFlow weight leaf on f201 (457 s, RESULT STOPPED by
  design). Jobs a2 (broker job 605) and a3 (610) failed in 60-70 s: `ModuleNotFoundError: No module named 'torchaudio'`
  at models/tt_dit/pipelines/minimax_h3/packing_ref2va.py:594. Cause: the reference's sound was 48 kHz, the audio VAE
  takes 32 kHz, and `prepare_reference_waveform` imports torchaudio only for a resample; f201's venv has none.
  Nothing is installed on the borrowed box.
- Fix 1: reference remade with 32 kHz sound (video stream copied, same frames): /home/smarton/fasth3/data/t1667/in/ref.mp4,
  11,626,713 bytes, sha256 feece4a421784eff...; the 48 kHz one is kept as ref-48k.mp4 (6d6fe8f18ae361f0...).
  mkref1667.sh now encodes `-ar 32000` (root commit 230a3a097a31).
- Fix 2 (found in review, same for both arms): the timing mode took a step's time at the DenoiseStep event, which could be
  the dispatch and not the execution; it now calls `ttnn.synchronize_device(mesh_device)` at the denoising section start and
  at each step event (root commit 91048aef4cfc).
- Both files are on f201 in /home/smarton/fasth3-f201/in/t1667/ (sums match: drive1667.py 58f967aac77b28c3, ref.mp4
  feece4a421784eff). Ledger #8761 covers the same paths.
- 15:56 EST: f201's lock is held by task 1668's Flash sweep (run 6386, detached job sweep1668f, per-job locks, at most 4
  jobs). Flash goes first: tt-project/t1667/after1668.sh (root commit b73dc7cef66e) waits for
  tt-project/state/runs/6386/sweep1668f.rc, then runs chain1667f.sh (its own gate and lock decide each job).
  Launched 15:59 EST: `T1667_GEN=b ttp detach t1667-f201b --idle-ok ... -- bash tt-project/t1667/after1668.sh` (pid 2513863),
  log tt-project/state/runs/6393/t1667-f201b.log, rc file t1667-f201b.rc beside it. Tags t1667-tm-b<n>.
  It ends HELD (rc 75) if the sweep still runs after 150 min: then launch it again (new letter, T1667_GEN=c).
- Next step on wake: `tail -n 3 tt-project/state/runs/6393/t1667-f201b.log`, then `cat /home/smarton/fasth3/data/t1667/f201/done`.
  DONE: `ttp note "FIRST: OLD <s> / NEW <s> a step (steps 2-4), saving <s>, load <l>"`, then the stop rule: under 1.5 s a
  step saved, nothing lands, the row is handed off as a proposal, and ledger #8761 and #8760 are undone and closed.
  At or over 1.5 s: picture pair on a Beanfield box by chain1667.sh with head 88aa69b23bb0 (dated addendum to
  RULE-1667.txt for the tip f45ee407c95d), then the rung landing (see the section above).
  FAILED: read /home/smarton/fasth3/data/t1667/f201/t1667-tm-b<n>.log, last 20 lines and first error line, fix, T1667_GEN=c.

## Run 6404 (about 16:40-17:00 EST, 12-09): f201 out, timing row and pair moved to yyz2-d30u08

- Updates: yyz2-c21u08 out (chip off PCIe; start nothing there at all), yyz2-d26u08 not READY, f201 out since about
  16:36 EST (outage record, a hook refuses ssh there; ledger #8760/#8761 stay, renew them, never reach the box).
- Stopped chain `t1667-f201b` by its name (`ttp detach --stop`); it had sent no job (f201 was held by task 15564).
- Scripts (root commit 928f3dd3981b): `job1667.sh` takes arm `timing` (drive1667.py's both-rungs-in-one-job mode, 4
  steps each); `chain1667.sh` runs `timing` before `old` and `new`, fetches `out/timing/{rows.jsonl,done}` to
  `/home/smarton/fasth3/data/t1667/out/timing/`, and ends with `CHAIN1667 DONE: timing only (...)` when the saving is
  under 0.5 s a step or the two arms did not run the same request (no pair then). The landing still needs 1.5 s.
- yyz2-d30u08 has transformer_ref (62 G), the HyperFlow adapter, tree-c1c2bd5c8ad3 and build a29b7b89691c, 20 T free,
  no HyperFlow transformer_ref leaf: job timing-1 builds it (457 s on f201) and exits 7, timing-2 measures.
- Ledger: #8773 (yyz2-d30u08, t1667's files, ends 12-17), #8774 (yyz2-c31u02, /mnt/raid/smarton/fasth3-t1667).
- Chain launched 16:56 EST: `ttp detach t1667-chain ... chain1667.sh 88aa69b23bb02b1d58d4e553064782b46ffa4a54`
  (pid 1943584), log `tt-project/state/runs/6404/t1667-chain.log`, rc file beside it, state
  `/home/smarton/fasth3/data/t1667/chain/state`. At launch the lock was Quad's (task 15516) with 2 waiting.
  A relaunch of the same command resumes from the state file (a step in it is never sent again).

### Next step (a wake)
1. `tail -n 30 tt-project/state/runs/6404/t1667-chain.log`; `cat /home/smarton/fasth3/data/t1667/out/timing/done`.
   Timing done: `ttp note "FIRST: ..."` with old/new steady mean s a step, the saving, load, job tag. Under 1.5 s a
   step: nothing lands (stop rule b), hand off the rows as a proposal (with the pair if the chain ran it).
2. Chain still on the pair: hand off `waiting` on `ttp detach --check <rc file>`.
3. `CHAIN1667 DONE`: read `/home/smarton/fasth3/data/t1667/out/measure.json` by RULE-1667.txt, look at the
   difference video and crops on yyz2-c31u02 (`/mnt/raid/smarton/fasth3-t1667/pair/out`) before any number is quoted.
   Pass and saving >= 1.5: land the rung from the land-rung branch (head 88aa69b23bb0; check origin/ltx-rt is still
   f45ee407c95d, else cherry-pick again and check the build key): tests by id on yyz2-c31u02, `ttp checks`, opus
   ponytail review, `ttp push --detach`, `landed:` note, note to sulphur, LTX-RT-SERVE.txt line 1 (backup .bak-1209p).
4. `CHAIN1667 FAILED: <step>`: quote the job's last 20 lines and first error line (`$D/chain/<tag>.log`), fix, relaunch.

## Run 6411 (17:07-17:35 EST, 12-09): host reboot, chain started again on a new land head (chain4 is the live one, see the end of this section)

- The project host rebooted at 17:02 EST (its device broker's power cycle): run 6404 was cut and its chain died before
  any job. Its scratch files (`done`, `g.sh` in the root's tt-project/t1667, /tmp/t1667gate) are gone; `tp-commit --check` clean.
- Ponytail lane (opus) on the rung diff: one block, the new test repeated the ladder alignment check of
  `test_preset_bucket_ladder_is_aligned[ref2va]`; fixed (that line and the 204544 case removed). Claims of the commit
  message verified from the code (212,887 rows at most for 13 s; 223,616 and 233,711 for 14 s and 15 s; warm-up one more
  shape; nothing hard-codes the ladder). Caveat it found: the 212,887 bound needs the Qwen video processor's frame shrink
  that ships with the weights (858 tokens a frame block); without it the count is 214,987 and the request takes 240,640 as before.
- NEW rung land head: 4ffa7ad671bf4b0836989f0cf32fe37506ed8fb5 on branch `...--land-rung` (= ltx-rt f45ee407c95d + the
  rung, +15/-1; differs from 88aa69b23bb0 by two deleted test lines; build key a29b7b89691c). `ttp checks --target
  origin/ltx-rt` passed on it (4 checks, run 6411). Same test fix on this branch: 8f16d1b9b156.
  Base evidence of the test: on 1eb139608025 the cases 211183 and 212887 select 240640 (2 failed), run 6381 on yyz2-c31u02.
- RULE-1667.txt: addendum of 17:20 EST (root commits 054bb2ee9748, e972f2a1fc9b): tree f45ee407c95d + rung, head
  4ffa7ad671bf, box yyz2-d30u08, the timing job as first read. Written before any clip.
- Queue order of the coordinator (17:10 EST): task 1672 first, then this task, then 1668, 1669, 1673. chain1667.sh
  (root commit 5ba823d52ea4): while task 1672 is `running` the chain takes the lock only when it is free and nobody
  queues; else it queues in arrival order (`ttp lock --timeout 1520`). One job per lock hold.
- Chain: `ttp detach t1667-chain3 ... chain1667.sh 4ffa7ad671bf...` (pid 1786056), log
  `tt-project/state/runs/6411/t1667-chain3.log`, rc file `t1667-chain3.rc` beside it, state
  `/home/smarton/fasth3/data/t1667/chain/state` (the 88aa state is in `chain-88aa69b23bb0/`). Ledger #8778 (tree-4ffa7ad671bf
  on yyz2-d30u08) beside #8773; #8774 (yyz2-c31u02); #8760, #8761 (f201, not reachable: renew, do not undo).
- Steps left in the chain: stage, timing-1 (builds the HyperFlow leaf, about 457 s, exits 7), timing-2 (the row), then
  old, new, streams to yyz2-c31u02, measure. `CHAIN1667 DONE: timing only (...)` when the saving is under 0.5 s a step.

- 17:23-17:26 EST: the ssh route to yyz2-d30u08 and yyz2-c31u02 (tt-project access bridge, loopback
  127.0.0.1:2251) refuses connections since the host reboot. chain3 held the box lock in its staging step on the
  dead route for about 3 minutes: stopped by name (`ttp detach --stop t1667-chain3`). chain1667.sh now checks both
  ssh routes before it takes the lock (tp-commit 855f8ebf4728) and waits off the lock while one is down.
  Live chain: **t1667-chain4**, log `tt-project/state/runs/6411/t1667-chain4.log`, rc `t1667-chain4.rc`; in every
  line below read chain4 for chain3.
- Coordinator update 17:26 EST: yyz2-c21u08 is back and the pair may go there. Kept on yyz2-d30u08: the tree is
  staged there, the transformer_ref leaf is built there by the first timing job, and a move would add staging
  and a twin job. Never hold one box's lock while queueing on the other.

### Next step (a wake, when `ttp detach --check tt-project/state/runs/6411/t1667-chain4.rc` passes)
1. `tail -n 30 tt-project/state/runs/6411/t1667-chain3.log`; `cat /home/smarton/fasth3/data/t1667/out/timing/done`.
   `ttp note "FIRST: OLD <s> / NEW <s> a step (steps 2-4), saving <s>, load <l>, job <tag>"`.
   Under 1.5 s a step: nothing lands (stop rule b); hand off the rows as a proposal (with the pair if it ran).
2. `CHAIN1667 DONE`: read `/home/smarton/fasth3/data/t1667/out/measure.json` by RULE-1667.txt (gain line from the pair's
   own steps 2-8); look at the difference video and the crops on yyz2-c31u02 (`/mnt/raid/smarton/fasth3-t1667/pair/out`)
   before a number is quoted; VBench only if PSNR is under 40 dB (fasth3-score).
3. Pass and saving >= 1.5 s: check origin/ltx-rt is still f45ee407c95d (else cherry-pick 4ffa7ad671bf onto the tip, check
   the build key, `ttp checks` again), `git switch ...--land-rung`, `ttp push --detach`, switch back; then the `landed:`
   note, the note to sulphur (one more warm-up shape, no switch), LTX-RT-SERVE.txt line 1 (backup .bak-1209p).
4. `CHAIN1667 FAILED: <step>`: last 20 lines and first error line of `/home/smarton/fasth3/data/t1667/chain/<tag>.log`, fix,
   launch the same command again (it resumes from the state file).

## Run 6422 (17:31-17:47 EST 12-09): chain4 failed at device open, soak gate added, chain5 launched
- chain4's job timing-1 on yyz2-d30u08 (17:30:56 EST) failed 16 s in, at device open: first error line
  `RuntimeError: Query mappings failed on device 0 (0000:01:00.0): No such device` (distributed.py:631); nothing
  rendered, no leaf built. Its log: `/home/smarton/fasth3/data/t1667/chain/timing-1.failed-1731.log`.
- Cause, read on the box: Quad's tray-test soak (`/mnt/raid/smarton/traytest-land-9af668cd-d30u08-1209T2031`,
  reliability.sh pid 603993) began a step at 17:28:10 EST (chip reset first) and no Quad task has held
  `ttp lock yyz2-d30u08` since 17:15 EST, so the lock read free. The soak yields only on a `--yield` request, which
  Quad's side writes for the lock's holder (seen for tasks 1668, 1669, 1672: the request comes 1-2.5 min after the hold
  starts, the soak then ends its step, resets, and writes `relwork/log/YIELDED`, about 100-130 s later).
  The job body's holders check saw nothing: during the reset no process has a chip open.
- Fix (tt-project commit b181bda03fbd, job1667.sh and chain1667.sh): before the device opens the job waits under the
  lock, at most 300 s, until a live soak has written YIELDED (who has 1667, or YIELDED kept 150 s of the hold); else it
  exits 76 with nothing opened; the chain sends the job again after 120 s, three times at most (then
  `CHAIN1667 FAILED: job <arm> rc=76`). The job's budget runs from the gate's end.
- I did not call Quad's `reliability.sh --yield`. Note to Quad fca59bf1bc8a1528 asks that the soak hold the lock again.
- Not moved to yyz2-c21u08: it has no `transformer_ref` (62 G) and no leaf (63 G) with 175 G free, and task 1659's CPU
  render keeps its load near 27; yyz2-d30u08 has everything staged.
- State file: `stage rc=0` removed (so the new job1667.sh is staged again) and the failed tag renamed
  `x-timing-1 rc=6 ...` (backup `state.bak-6422`), so the arm has its four tags again.
- Chain: `ttp detach t1667-chain5 --idle-ok ... -- bash tt-project/t1667/chain1667.sh 4ffa7ad671bf...` (pid 3510530),
  log `tt-project/state/runs/6422/t1667-chain5.log`, rc `tt-project/state/runs/6422/t1667-chain5.rc`. Launched
  17:44 EST behind task 1672 (it held the lock since 17:41 EST). d30u08's host load was 40 at 17:43 EST (Quad's CPU
  test shards): the timing row carries its load; a row taken at a load over 16 is said so.
- No clip measured yet. The rung is not landed (land head 4ffa7ad671bf, checks passed in run 6411).

### Next step (a wake, when `ttp detach --check tt-project/state/runs/6422/t1667-chain5.rc` passes)
1. `tail -n 30 tt-project/state/runs/6422/t1667-chain5.log; cat /home/smarton/fasth3/data/t1667/out/timing/done`.
2. `CHAIN1667 FAILED: job <arm> rc=76`: the soak did not yield in three holds: read `ttp note --status fca59bf1bc8a1528`
   and the soak's log; if the soak is gone or holds the lock again, launch the same command again.
   Any other FAILED: last 20 lines and first error line of `/home/smarton/fasth3/data/t1667/chain/<tag>.log`, fix, again.
3. DONE: as in "Next step" of the run 6411 section (FIRST note, difference video and crops, rule, then land or proposal).

## Run 6440 (from 18:53 EST 12-09): timing row and both pair clips done on yyz2-d30u08; copy and measure sent again
- chain5 did: leaf build (timing-1, 413 s, rc 7), timing-2 (one arm only fitted, rc 7), timing-3 rc 0, old-1 rc 0,
  new-1 rc 0. It failed at `stream old`: yyz2-c31u02 rebooted at about 18:53 EST (up again 18:54 EST, the raid folder
  kept arm.json, audio.f32 and a 449 MB frames.raw.part of the old arm).
- Timing row (job timing-3, one process, 4 steps an arm, same request 210,063 rows, load 6.65 -> 6.25 -> 5.70):
  old 240,640: steps 18.967 16.781 16.785 16.762 (steady 16.776); new 212,992: 19.709 14.176 14.165 14.121 (steady
  14.154); saving 2.622 s a step.
- Pair arms (jobs old-1 18:40 EST load 12.04 -> 4.72, new-1 18:44 EST load 3.96 -> 4.70; seed 44, same noise sha256
  on condition, video and audio; packed 210,063 both):
  old: steps 18.821 16.629 16.723 16.729 16.707 16.696 16.691 16.680, mean 2-8 16.6936; denoise 135.721 s
  new: steps 16.324 14.064 14.108 14.101 14.091 14.091 14.075 14.068, mean 2-8 14.0854; denoise 114.938 s
  gain line: 2.608 s a step (>= 1.5: holds); denoise 20.78 s a clip less.
  stages old / new: reference file decode 2.72 / 2.70, reference prepare 2.08 / 1.68, text encode 5.235 / 5.182,
  reference VAE encode 12.47 / 12.293, audio decode 59.976 / 4.729 (old-1 was the first process to decode sound at
  this shape: a cold kernel compile, not the rung), video decode 2.871 / 2.485, whole call 219.566 / 142.533.
  One-time compile of the new shape: program cache denoising 88 entries against 87; first step extra 2.239 s
  (old 2.127 s): no extra compile seconds seen beyond the usual first step.
- chain6 launched 18:54 EST (`ttp detach t1667-chain6 ... chain1667.sh 4ffa7ad671bf...`, log and rc in
  `tt-project/state/runs/6440/`): resumes at `stream old`, then `stream new`, then measure1667.py on yyz2-c31u02.

### Next step
1. `tail -n 20 tt-project/state/runs/6440/t1667-chain6.log`; DONE: `/home/smarton/fasth3/data/t1667/out/measure.json`.
2. Fetch pair.mp4 frames and crops from yyz2-c31u02:/mnt/raid/smarton/fasth3-t1667/pair/out, read them by eye
   (line 6), VBench through fasth3-score if line 1 is under 40 dB.
3. Rule passes: `ttp push --detach` from the land-rung branch (head 4ffa7ad671bf = origin/ltx-rt f45ee407c95d + 1),
   landed note, note to sulphur, LTX-RT-SERVE.txt line 1 (backup .bak-1209m exists already: use the next free letter).

## Run 6440, end (19:15 EST 12-09): pair read, rung LANDED, task finished

- Pair by RULE-1667.txt (records in the root: tt-project/t1667/results/, commit 2952bb999ca3):
  gain 2.608 s a step (16.694 -> 14.085, steps 2-8); line 1 PSNR 30.78 dB mean (worst 20.46 at frame 108, the
  subjects' motion timing) = the same clip; line 2 flicker 0.2921 / 0.2922; line 3 first frames within 0.03 luma,
  detail 0.992-1.000; line 4 background ratio_own 0.933; line 5 sound -18.31 / -18.73 dBFS, log-mel cosine 0.862;
  line 6 by eye pass (EYE-1667.md); VBench 0.9721/0.9713, 0.9808/0.9807, 0.7910/0.7915. All pass.
- Rung LANDED: ltx-rt 4ffa7ad671bf4b0836989f0cf32fe37506ed8fb5 (ttp push, checks 823 passed on yyz2-c31u02).
  Done after it: `landed:` note, note to sulphur 4360538aa9a8eccf, LTX-RT-SERVE.txt line 1 (backup .bak-1209p).
- No gap-table row for this shape (fasth3-rows-owners.json holds 10 s start-picture rows only): none recorded.
- Clean-up: /mnt/raid/smarton/fasth3-t1667 on yyz2-c31u02 removed, ledger 8774 closed. Left, with their ledger
  expiry: 8773 and 8778 (yyz2-d30u08 lane folder: trees, in/out, the HyperFlow references weight leaf), 8760 and
  8761 (f201, out of reach for this task).
- Nothing left to do. 14 s and 15 s full-length references: no rung (about 1.1 s a step at 14 s, under the line).

## Run 6440, send-back (19:17-19:19 EST 12-09): the new tests on their base commits

On yyz2-c31u02, `/mnt/raid/smarton/fasth3-checks/bin/fasth3-checks-wrap bash run_tests.sh <tree> <id>` (tree by git
archive of f45ee407c95d, folder /mnt/raid/smarton/fasth3-t1667b, removed after):
- Rung test from 4ffa7ad671bf on base f45ee407c95d: `2 failed, 1 passed` (`assert 240640 == 212992` at 211183 and
  212887 rows; the 212993 case passes).
- Resize test from f45ee407c95d on its base 29a433ebbce3 (the two pipeline files of the base, `-p t1667_ref_stubs`):
  `8 passed`. It is a same-output test of a speed-only change, so the base's one-thread loop passes it by design.
- What it guards, shown instead: f45ee407c95d with the pool's result reversed (`[::-1]` on the list): `3 failed, 5 passed`
  (the default-threads cases at the three sizes that are resized).
