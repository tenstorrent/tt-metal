# t1725 state (run 6877, 01:34 PST 12-13) — newest, read this first: seventh chain's rows, all device work done, only the hand-off is left

Seventh chain DONE (job srv1-012746, rc 0 after 276 s, yyz2-d30u08, build-a29b7b89691c, tip f262f850d736 against the
exact head 51525eaa9edc, second run of that head tree, 0 `BuildKernels | compiled` lines in both arms, 0 out-of-memory
lines, rung 90368 on every clip; files `/home/smarton/fasth3/data/t1725/box7/srv/rows1725-head.md`,
`box7/jobs/srv1-012746.log`):

| clip | s tip | s head | encode s tip | encode s head | load1 tip/head |
|---|---|---|---|---|---|
| wanc-s42 (untimed first clip, no sound) | 13.064 | 13.166 | 0.005 | 0.005 | 7/5 |
| a8-s42 (first new 8 s soundtrack) | 14.935 | 13.322 | 1.834 | 0.186 | 7/7 |
| a5-s42 (second new 5 s soundtrack) | 13.876 | 13.340 | 0.739 | 0.186 | 9/7 |
| a8-s42-r2 (the 8 s one again) | 13.185 | 13.158 | 0.006 | 0.006 | 8/6 |
| anc-s42 (twin) | 13.090 | 13.113 | 0.005 | 0.005 | 7/6 |

- First soundtrack minus twin: tip +1.845 s (MISS), head +0.209 s (PASS, line 0.5 s). Second minus twin: tip +0.786 s,
  head +0.227 s. Head first minus second: -0.018 s (PASS, line 0.2 s).
- Bytes tip against head, 5 clips, picture and sound: all equal.
- Kernel-cache files written after the first clip: tip 1340, head 0.
- warmup(rungs=...) at load: tip 21.506 s, head 24.596 s: the warm-up adds 3.09 s (fifth chain: 3.13 s). The call after
  the swap: tip 0.000 s, head 0.115 s.
- Three served-order jobs on a head with the warm-up (fifth: bf1a1f9cfee7; sixth and seventh: 51525eaa9edc) agree:
  first soundtrack minus twin +0.21 to +0.23 s, against +1.49 to +1.87 s on the tip.

Next step: write result.json (status done, `no_push`, rows for re-review task 1726, which pushes). Nothing runs.

# t1725 state (run 6877, 01:26 PST 12-13): fifth chain's rows, the ref2va condition, sixth chain on the exact head

Code head **51525eaa9edc** (base f262f850d736; code commits beb80953599e, 8db131a2d6a2, 5e744a06f04c, bf1a1f9cfee7,
51525eaa9edc; 156 added / 22 deleted lines in models/). Nothing is pushed: the push is re-review task 1726's.

Fifth chain: job srv1-010906 on yyz2-d30u08, tip f262f850d736 against head bf1a1f9cfee7, both arms in one job, rc 0
after 279 s, the served-order job a second time (warm kernel cache), one more `warmup(rungs=...)` after the clips.
Rows file `/home/smarton/fasth3/data/t1725/box5/srv/rows1725-head.md`, raw `box5/srv/{base,head}/results.jsonl`, job
log `box5/jobs/srv1-010906.log`.

| clip | s tip | s head | encode s tip | encode s head | 1-min load tip/head |
|---|---|---|---|---|---|
| wanc-s42 (untimed first clip, no sound) | 13.091 | 13.155 | 0.005 | 0.005 | 5/6 |
| a8-s42 (first new 8 s soundtrack) | 15.003 | 13.343 | 1.911 | 0.187 | 5/6 |
| a5-s42 (second new, 5 s) | 13.934 | 13.344 | 0.741 | 0.191 | 6/8 |
| a8-s42-r2 (the 8 s one again) | 13.204 | 13.147 | 0.006 | 0.006 | 8/7 |
| anc-s42 (twin, no sound) | 13.131 | 13.118 | 0.005 | 0.005 | 7/7 |

- First soundtrack minus twin: tip +1.872 s (MISS), head +0.225 s (PASS). Head first minus second: -0.001 s (PASS).
- Bytes tip against head, 5 clips, picture and sound: ALL EQUAL. Rung 90368 on every clip, 0 out-of-memory lines.
- Kernel-cache files written after the first clip: tip 1559 (the encoder's first use is in its first soundtrack job),
  head 0. `BuildKernels | compiled` lines: 0 in both arms. So the 42 compiles of the fourth chain were a first-run
  cost of that kernel cache (they are in the cache now), not something the warm-up repeats; which key had changed
  was not found, and no file is written on the second run.
- `warmup(rungs=...)` at load (`warm_rungs` row 1): tip 21.388 s, head 24.514 s: **+3.13 s**. The second call after
  the clips, as a swap makes it (row 2): tip 0.000 s, head 0.114 s: **+0.11 s**. Serving's note a14562aa1a4046d5
  takes about +3 s at load and about +0.2 s a swap.

Review lane (ponytail, opus) on bf1a1f9cfee7: fail, two blocks. (1) The warm-up ran for every task, since
`_audio_encoder_kept` is decided for every task: fixed in 51525eaa9edc (`and self.task == "ref2va"`, three test
lines; without the condition the test fails `assert 3 == 2`). (2) Load and swap seconds from a warm cache were
missing: the fifth chain above. Lane on 51525eaa9edc: pass, two notes left as follow-ups (the two
`deallocate_weights` overrides that free an always-empty `_tail_mask_cache`; the comment 'The ladder walk goes first'
now follows the warm-up). Record: `tt-project/state/runs/6877/ponytail.json`.

Checks: `ttp checks --target origin/ltx-rt` passed on 3719493252e2 (4 checks; h3 host tests 841 passed, 3 skipped).
CPU: `-k "warm or audio"` over the three test files: 26 passed, 9 skipped.

origin/ltx-rt moved to b81e9c0ca24f (three Flash commits) while this ran. The branch stays on f262f850d736: a trial
merge (`git merge-tree f262f850d736 bf1a1f9cfee7 origin/ltx-rt`) has no conflict; the rebase belongs to the push.

Sixth chain: job srv1-012128 on yyz2-d30u08, tip f262f850d736 against the exact head 51525eaa9edc, both arms in one
job, rc 0 after 296 s, served order as the fifth chain (label srvw3def). Rows file
`/home/smarton/fasth3/data/t1725/box6/srv/rows1725-head.md`, raw `box6/srv/{base,head}/results.jsonl`, job log
`box6/jobs/srv1-012128.log`.

| clip | s tip | s head | encode s tip | encode s head | 1-min load tip/head |
|---|---|---|---|---|---|
| wanc-s42 (untimed first clip, no sound) | 13.038 | 13.115 | 0.005 | 0.005 | 7/11 |
| a8-s42 (first new 8 s soundtrack) | 14.533 | 13.321 | 1.528 | 0.191 | 8/13 |
| a5-s42 (second new, 5 s) | 13.868 | 13.287 | 0.743 | 0.188 | 7/11 |
| a8-s42-r2 (the 8 s one again) | 13.149 | 13.133 | 0.006 | 0.006 | 9/11 |
| anc-s42 (twin, no sound) | 13.048 | 13.100 | 0.005 | 0.005 | 8/9 |

- First soundtrack minus twin: tip +1.485 s (MISS), head +0.221 s (PASS). Head first minus second: +0.034 s (PASS).
- Bytes tip against head, 5 clips, picture and sound: ALL EQUAL. Rung 90368 on every clip, 0 out-of-memory lines.
- Kernel-cache files written after the first clip: tip 1553, head 0.
- `warm_rungs` row 1 (load): tip 20.483 s, head 32.206 s. Row 2 (the swap's call): tip 0.000 s, head 0.116 s.
- The head's load call has 42 `BuildKernels | compiled` lines again, the tip 0. Cause found: every tree's first run on
  the box compiles the same 42 kernels (aa_snake compute/reader/writer of the audio decoder, unpatchify), the tip's
  trees too: `box2/pair/base` (tree f262f850d736, its first run) 42, `box/pair/base` (tree a03c58046a92) 42, and 0 in
  each later run of the same tree; bf1a1f9cfee7 42 on its first run (box4), 0 on its second (box5). So the cache key
  that changes is the tree (these kernels' sources are in the model tree, a new folder per commit), not the warm-up:
  the warm-up only moves where a new tree's first process pays them (into the load call). The warm-up's own cost is
  the second-run figure, +3.13 s at load.

Seventh chain (started 01:27 PST, `ttp detach chain7-1725`, rc file `tt-project/state/runs/6877/chain7-1725.rc`): the
same job a second time on the exact head (label srvw4def, results in `/home/smarton/fasth3/data/t1725/box7`), for the
load figure on it with the head tree's kernels in the cache. Next step: read `box7/srv/rows1725-head.md` and the two
`warm_rungs` rows of each arm, add them here, write result.json (status done, `no_push`, rows for re-review task 1726).

# t1725 state (run 6877, about 01:10 PST 12-13; the header first said 01:25, a clock slip): fourth chain's rows are in, fifth chain (second run) started

Fourth chain: job srv1-005354 on yyz2-d30u08, build-a29b7b89691c, tip f262f850d736 against head bf1a1f9cfee7, both arms
in one job, rc 0 after 281 s, served order with `warmup(rungs=(90368,))` at load. Rows file
`/home/smarton/fasth3/data/t1725/box4/srv/rows1725-head.md`, raw rows `box4/srv/{base,head}/results.jsonl`, logs
`box4/srv/{base,head}/run.log`, job log `box4/jobs/srv1-005354.log`.

| clip | s tip | s head | encode s tip | encode s head | 1-min load tip/head |
|---|---|---|---|---|---|
| wanc-s42 (untimed first clip, no sound) | 12.995 | 13.118 | 0.005 | 0.005 | 15/6 |
| a8-s42 (first new 8 s soundtrack) | 14.789 | 13.286 | 1.758 | 0.185 | 14/6 |
| a5-s42 (second new, 5 s) | 13.845 | 13.320 | 0.745 | 0.192 | 13/5 |
| a8-s42-r2 (the 8 s one again) | 13.093 | 13.212 | 0.006 | 0.006 | 12/8 |
| anc-s42 (twin, no sound) | 13.077 | 13.555 | 0.005 | 0.009 | 11/19 |

- First soundtrack minus twin: tip +1.712 s (MISS), head -0.269 s (PASS; +0.209 s against the tip arm's twin, the
  head's twin ran at host load 19). Head first minus second soundtrack: -0.034 s (PASS, within 0.2 s).
- Bytes tip against head, 5 clips, picture and sound: ALL EQUAL. Rung 90368 on every clip, 0 out-of-memory lines.
- Kernel-cache files written after the first clip: tip 1403 (the encoder's first use is after the first clip there;
  no compile lines), head 0.
- The warm-up call at load (`warm_rungs` row): tip 21.424 s, head 32.163 s, +10.74 s on this first run. Of it about
  8 s are 42 `BuildKernels | compiled` lines in the audio decoder's first use (24 aa_snake_compute, 8 aa_snake_reader,
  8 aa_snake_writer, unpatchify reader and writer; `_decode_audio` 15.645 against 7.649 s), where the tip arm compiled
  0; the encoder itself is 0.34 s load + its first forward, about 2.4-2.7 s together. Why those kernels were not in
  the cache (their hashes differ once the encoder runs before the audio decoder) is open: the fifth chain shows whether
  they come back.

Fifth chain (started about 01:09 PST; first written as 01:22, a clock slip; `ttp detach chain5-1725`, rc file `tt-project/state/runs/6877/chain5-1725.rc`): the
same job a second time on the same two trees (label srvw2def, results in `/home/smarton/fasth3/data/t1725/box5`), with
one more `warmup(rungs=...)` after the clips (`T1725_WARM2=1`; the second `warm_rungs` row is what a swap's call
costs). Read from it: head `warm_rungs` minus tip (first row: the load with a warm kernel cache; second row: a swap),
the count of `BuildKernels | compiled` lines per arm, the same pass lines. The box's lock was held by task 1744 at the
start, so the chain waits its turn.

Next: read box5's rows; `ttp checks --target origin/ltx-rt` on the committed head; the ponytail lane; hand to re-review
task 1726 with the rows (it pushes). If the compiles come back on the second run: name the cache key and send the
numbers to the coordinator.

# t1725 state (run 6837, 00:57 PST 12-13)

- Decision of 00:42 PST (coordinator): cut 4 does not land alone; the encoder warm-up goes into `warmup()`.
- Step 1 done: note to sulphur filed (inbox id 7cace8034ca5aac2): one encode of silence at the fixed padded length
  in `warmup()` / `warmup(rungs=...)` where the encoder is kept, about 3 s more on a process's first call, no change
  on their side.
- Step 2 done: code commit bf1a1f9cfee7 (13 lines in pipeline_minimax_h3.py, 7 in test_flash_minimax_h3.py; no new
  argument). CPU: `-k warmup` 4 passed; `-k "warm or audio"` over test_flash, test_transformer_switch, test_pipeline
  26 passed, 9 skipped; the test fails with the block removed. Env: TT_METAL_HOME and libs from
  /home/smarton/fasth3/data/builds/7521c0d87053, PYTHONPATH=<worktree>:$B/ttnn:$B/tools, TTP_NO_DEVICE=1.
- Step 3 started: fourth chain (`tt-project/t1725/chain4-1725.sh f262f850d736 bf1a1f9cfee7 <chain3 rc>`), detached
  as chain4-1725 in run 6837, results in /home/smarton/fasth3/data/t1725/box4. Kind `srvwdef`: job1725.sh passes
  `T1717_WARM=<rung>:anc`, so the driver calls `warmup(rungs=...)` with a request without sound at load (row
  `warm_rungs`, its `s` per arm: head minus base = what the warm-up adds to the load); plan
  `wanc-s42,a8-s42,a5-s42,a8-s42,anc-s42` (labels a8-s42, a5-s42, a8-s42-r2, anc-s42). pair.ok and case.ok are
  reused from the second chain (measured on 5e744a06f04c; the warm-up commit does not touch the encoder).
- Next (the wake): read /home/smarton/fasth3/data/t1725/box4/srv/rows1725-head.md (if rows1725.py failed on the new
  plan: `python3 tmp/rows4.py`, or the jsonl rows under box4/srv/{base,head}). Pass lines on the head: first
  soundtrack (a8-s42) within 0.5 s of the twin (anc-s42) and within 0.2 s of the second (a5-s42); clips equal by
  bytes base against head; seconds the warm-up adds to the load; kernel-cache files after the first clip 0 (else run
  the job a second time: rm box4/srv.ok and DONE, relaunch). Then `ttp checks --target origin/ltx-rt` on the head,
  the ponytail lane if asked, o671 progress, and the hand-over to re-review task #1726 (it pushes; no push here).
  If the first-job cost stays: numbers back, no push.
- Update 01:03 PST (coordinator): sulphur has no objection (its note a14562aa1a4046d5); the rows must give the seconds
  the warm-up adds at load and at a swap. At load: `warm_rungs` s, head minus base. At a swap (a later
  `warmup(rungs=...)` in the same process): one warm encode, read from the encode time of the repeated 8 s soundtrack
  (a8-s42-r2; 0.18 s on the head in the third chain); this job has one warmup call an arm.
- Answer to the 00:35 PST question: kernel-cache files are rewritten per process (generated headers, kernel_includes,
  chlkc sources, xip.elf at each binary load) even with all objects reused by content hash; the count after the first
  clip is 0 only when no program is first used after it. In-process first use of the encoder apart from kernel
  builds: tip about 1.0-1.1 s, head (time-sharded) about 2.5-2.9 s.

# t1725 state (run 6837, 00:45 PST 12-13) — newest, read this first: coordinator's 00:42 PST decision, the warm-up goes into cut 4

- Decision 00:42 PST (coordinator, binding): cut 4 does not land alone. Add the audio-encoder warm-up to `warmup()`:
  (1) one note to sulphur before building; (2) in `warmup()`, where the pipeline keeps the audio encoder
  (`_audio_encoder_kept`; not the quad), one reference soundtrack encode of a fixed length, smallest change, a CPU test
  line, no new argument, at most about 40 added lines (else design back first); (3) device proof on yyz2-d30u08, both
  arms in one job, served order: `warmup()` at load, a clip without sound, first new 8 s soundtrack, a second new 5 s
  one, the 8 s again, the twin. Pass: head's first soundtrack within 0.5 s of the twin and within 0.2 s of the second
  one; bytes equal base against head; seconds the warm-up adds to the load; kernel-cache files after the first clip 0
  (else run it a second time); the same row for the tip. (4) hand to re-review 1726 with the rows, it pushes. Warm-up
  does not remove the first-job cost: numbers back, no push. Body at most 570 s, never 1200, no reset by us.
- Third chain (srv4def, job srv1-003129, 00:31-00:36 PST, load 5-12, rows `~/fasth3/data/t1725/box3/srv/rows1725-head.md`,
  read with `python3 tmp/rows4.py <file>`), base f262f850d736 / head 5e744a06f04c:
  | clip | s base | s head | encode base | encode head |
  | wanc-s42 | 29.709 | 29.576 | 1.415 | 1.228 |
  | a8-s42 (first soundtrack of the process) | 14.945 | 16.291 | 1.828 | 3.095 |
  | anc-s42 (twin) | 13.101 | 13.196 | | |
  | a5-s42 (second new soundtrack) | 13.917 | 13.349 | 0.748 | 0.184 |
  a8 minus twin +1.844 / +3.095; a5 minus twin +0.816 / +0.153. Bytes ALL EQUAL (4 clips), rung 90368, 0 OOM lines.
  Files after the first clip 1559 / 1543 (h, elf, cpp, hpp only: no `.o`, no compile).
- Why files are written in every process (code reading): generated headers and `kernel_includes.hpp`/`chlkc_*.cpp` are
  rewritten by `write_file` even when unchanged (genfiles.cpp:98, :900, :952-972, :1331), `<elf>.xip.elf` at each binary
  load (tt_memory.cpp:34-46); `.o` and links are reused by content hash (build.cpp:901, :938, :1110); `jit_build_once`
  remembers only within a process (program.cpp:463-469). So the count is 0 only when no program is first used after the
  first clip; the warm-up in `warmup()` moves the encoder's first use before it. In-process first-use cost of the encoder
  apart from kernel builds: tip about 1.0-1.1 s, head about 2.5-2.9 s (first forward 1.72-1.83 / 2.67-3.10 s against
  0.74 / 0.18 s warm).
- Next step: ack note, note to sulphur, the `warmup()` block before the trace capture in both paths (guard
  `self._audio_encoder_kept`; `self._prepare_audio_encoder()(pad_waveform_to_max_duration(self._warmup_audio()[0])[:, None])`
  inside `self._audio_ccl_transient()`), CPU test in test_transformer_switch_minimax_h3.py, `ttp checks --target
  origin/ltx-rt`, new job kind in runbox1725.sh/drive1725.py with `warmup()` at load, restage, detached chain, `waiting`.

# t1725 state (run 6837, 00:34 PST 12-13) — newest, read this first: second chain DONE, third chain's srv4def job runs

- Second chain's served-order job (srvdef, job srv1-002628, 224 s; base f262f850d736, head 5e744a06f04c, defaults):
  | clip | s base | s head | encode base | encode head | load1 base/head |
  | wanc-s42 (warm-up, no sound) | 29.334 | 37.751 | 1.229 | 1.791 | 23/57 |
  | a8-s42 (the process's first request with sound) | 14.818 | 15.900 | 1.721 | 2.672 (forward 1.715 / 2.665) | 19/61 |
  | anc-s42 (twin) | 13.130 | 13.122 | 0.005 | 0.006 | 16/55 |
  a8 minus twin: base +1.688 s, head +2.778 s (both MISS the line, as in the first chain: +1.829 / +3.068 at load 9/7).
  Bytes base against head: ALL EQUAL (3 clips); rung 90368/90368; 0 out-of-memory lines.
  Kernel-cache files written after the first clip AGAIN: 1553 (674 h, 400 elf, 316 cpp, 163 hpp) / 1583.
- What that means: the rerun did not get "0 files written". This tree's JIT build (tt_metal/jit_build/build.cpp) has no
  persistent-cache switch; it reuses compiled objects by dependency hash but writes the generated headers and links
  the ELF again in each process. So the cost is per worker PROCESS (the first forward of the audio encoder in it),
  not per box or per fresh kernel cache: the first chain (9/7 load) and this one give the same figures. The whole
  excess sits in the encoder's first forward (clip minus twin = encode seconds); the head's first forward costs
  about 1.0-1.2 s more than the tip's (2.67-3.03 s against 1.72-1.81 s), once per process.
- The figure a served worker repeats in served order is the fourth clip of the third chain's job (srv4def:
  wanc-s42, a8-s42, anc-s42, a5-s42; job srv1-003129 started 00:31:29 PST, rows in
  /home/smarton/fasth3/data/t1725/box3/srv/rows1725-head.md, marker box3/DONE or FAIL, rc file
  tt-project/state/runs/6837/chain3-1725.rc). a5-s42 minus anc-s42 on the head within 0.5 s: hand to re-review 1726.
  Over 0.5 s: numbers back first, no push (coordinator 00:10 PST).
- Next: read box3 rows; `ttp note` the served-order rows (repeat figure, and the one-time figure per worker process
  beside it); `ttp note --to sulphur` (numbers, off switch MINIMAX_H3_AUDIO_T_SHARD=0, the first request with sound of
  a worker process pays 1.7 s on the tip and 2.8-3.1 s on the head once; a warm-up request with a soundtrack removes
  it); `ttp obligation progress o671`; result.json done. The 00:21 PST update is acked. notes-paths check: rc 0.
- Follow-up to name: warm the kept audio encoder at pipeline warm-up (one dummy encode before the trace capture), so
  no request pays the first forward; or serving's warm-up request carries a soundtrack.

# t1725 state (run 6837, 00:28 PST 12-13) — newest, read this first: second chain's pair and case are in, srv and the third chain run

- Code head 5e744a06f04c over ltx-rt tip f262f850d736 (133 added lines in models/). `ttp checks --target origin/ltx-rt`:
  4 checks passed (on 00520a72bf03, same code). Ponytail lane (opus) on 5e744a06f04c: pass, no block finding
  (tt-project/state/runs/6837/ponytail.json); notes: the two `deallocate_weights` overrides in
  encoder_minimax_h3_audio.py (:176, :238) now free nothing (-8 lines possible); the comment in `_register_residency`
  could name the halo buffers of the audio CCL manager (safe because every soundtrack is padded to 604 hops and the
  first encode comes before the capture: `_prepare_audio_encoder` releases the denoise traces before a kept encoder
  loads); test_audio_minimax_h3.py REFERENCE_HOPS = 604 repeats MINIMAX_H3_MAX_REFERENCE_AUDIO_LATENTS. Code left as
  is: the device rows are on this exact head.
- Second chain (box2, defaults in both arms, base = tip f262f850d736, head 5e744a06f04c, build-a29b7b89691c):
  - pair (job pair1-001945, 282 s, 0 kernel-cache files after the first clip in both arms): a5-s42 13.816 -> 13.357 s,
    a8-s42 13.890 -> 13.424 s; encode 0.743 -> 0.185 s and 0.739 -> 0.183 s (forward 0.737 -> 0.179, 0.733 -> 0.177);
    clip minus twin: base +0.707 / +0.781 s (MISS), head +0.266 / +0.333 s (PASS, and the encode is under 0.3 s);
    repeated soundtrack 13.090 / 13.132 s, twin 13.109 / 13.091 s; reference rows, picture and sound equal on all 5
    clips; rung 90368/90368; 0 OOM lines; 1-min load 3-8; first clip equal by bytes to the project host's twin.
    One 'Allocating device buffers is potentially unsafe' warning line in each arm (base too).
  - device case (case1-002519, 65 s): unsharded 0.6988 s, time-sharded 0.1701 s, PSNR inf dB, 1 passed (the mask
    assertion included).
  - srv (srvdef: wanc-s42, a8-s42, anc-s42): running at 00:27 PST. Rows: box2/srv/rows1725-head.md; the kernel-cache
    line with suffixes: box2/jobs/send-srv*.out.
- Third chain: `ttp detach chain3-1725` (run 6837; rc tt-project/state/runs/6837/chain3-1725.rc) waits for box2/DONE,
  then one job srv4def (wanc-s42, a8-s42, anc-s42, a5-s42: the fourth clip is the worker's second new soundtrack, the
  figure a served worker repeats in served order). Results: /home/smarton/fasth3/data/t1725/box3/srv/rows1725-head.md,
  marker box3/DONE or box3/FAIL.
- Why the first request with sound of a worker costs more (both arms): the kept encoder loads after the soundless
  warm-up's trace capture, so `_prepare_audio_encoder` releases the denoise traces and the next denoise captures again
  (cut 1's design, task 1709), plus the encoder's weight load and first programs. One time per worker start; a warm-up
  request with a soundtrack removes it.
- Next step when both chains are DONE: read srvdef (a8 minus twin per arm, files written, suffixes) and srv4def (a5
  minus twin per arm = the repeat figure; a5 rows against the pair's a5); `ttp note` the rows as the coordinator asked
  (the warm served-order row, the one-time figure per box beside it); if the warm a8 row misses 0.5 s on the head: say
  so first, numbers back, no push (coordinator 00:10 PST) and give the fourth clip beside it; note to sulphur
  (`ttp note --to sulphur`: off switch MINIMAX_H3_AUDIO_T_SHARD=0, the first new soundtrack of a worker pays the
  one-time figure, a warm-up with a soundtrack removes it); `ttp obligation progress o671`; `ttp checks --target
  origin/ltx-rt` on the final head if it moved; result.json. The push is re-review 1726's.

# t1725 state (run 6837, 00:20 PST 12-13) — newest, read this first: the second chain runs on yyz2-d30u08

- Rebased onto ltx-rt tip f262f850d736 (tag t1725-pre-rebase2 = the old head c9eabe9191ce). Code commits over the tip:
  beb80953599e (time-shard on the 4x8 preset), 8db131a2d6a2 (test of the pipeline's build), 5e744a06f04c (new: the
  encoder frees its tail masks after each encode, so a T-sharded encoder stays loaded beside a traced denoise on a
  single host; the quad, `ttnn.using_distributed_env()`, keeps the default off: not built, coordinator 00:10 PST).
  Without 5e744a06f04c cut 4 would turn cut 1 off on the served 4x8 (LTX_TRACED=1). Code head = 5e744a06f04c.
  Commits need `SKIP=check-models-do-not-import-tests` (models/tt_dit/tools/diffvae_bench.py:756 on ltx-rt, not ours).
- CPU: test_transformer_switch_minimax_h3.py + test_pipeline_minimax_h3.py on the head: 40 passed, 86 skipped. The
  extended test_audio_encoder_beside_a_kept_vae_loads_once on the tip's pipeline code: 1 failed
  ([None-True-False-True-keep-True]), 6 passed.
- First chain (old head b45bf20e1e63 over a03c58046a92, keep forced on; L=/home/smarton/fasth3/data/t1725/box, DONE):
  pair: encode 1.060 -> 0.510 s (5 s soundtrack), 1.049 -> 0.484 s (8 s); new-soundtrack clip over its twin: base
  +1.015 / +1.094 s (MISS), head +0.383 / +0.430 s (PASS); reference rows, picture and sound sha equal on 5 clips; rung
  90368/90368; 0 OOM lines. Device case: unsharded 0.7010 s, time-sharded 0.1430 s, PSNR inf, 1 passed. Served order
  (soundless warm-up, first new 8 s soundtrack, twin): first audio request +1.829 s (base) / +3.068 s (head) over the
  twin, 3 clips equal by bytes, kernel-cache files written after the first clip 1369 / 1583. The coordinator posted
  these rows.
- Coordinator update 00:10 PST 12-13 (binding): run the served-order job once more with the kernel cache warm (0 files
  after the first clip), send that row as the served-order figure with the one-time figure per box beside it; tell the
  serving project the first new soundtrack after a fresh kernel cache pays it once; then hand to re-review 1726. Warm
  served-order row misses 0.5 s on the head while the warm pair holds: numbers back first, no push. Quad keep: not built.
- Second chain: `ttp detach chain2-1725` started 00:17 PST in run 6837 (log, rc: tt-project/state/runs/6837/chain2-1725.*):
  `tt-project/t1725/chain2-1725.sh f262f850d736 5e744a06f04c` = stage both trees, then chainbox1725.sh with
  T1725_L=/home/smarton/fasth3/data/t1725/box2, T1725_SFX=def (job kinds pairdef, casedef, srvdef: keep_audio_encoder at
  each tree's default, out folders $Q/out/<kind>-<arm> of their own). Markers in box2: STAGED, pair.ok, case.ok |
  case.fail, srv.ok, DONE, FAIL. job1725.sh now prints the kernel-cache files written after the first clip by suffix.
  Probe: `T1725_L=/home/smarton/fasth3/data/t1725/box2 bash tt-project/t1725/probebox1725.sh <rc>`.
- Next step when DONE: read box2/pairdef*, casedef*, srvdef* rows (chainbox1725.sh sends the ROWS notes itself); the
  head's pair must show encode about 0.5 s and bytes equal to the tip (proves the default keeps the encoder loaded);
  the srvdef row is the served-order figure if 0 files were written after the first clip; if files were written again
  with a warm cache they are per-process program builds, i.e. a per-worker-start cost, and a warm-up request with a
  soundtrack removes it (say so in the note). Then: note to sulphur (off switch MINIMAX_H3_AUDIO_T_SHARD=0, the one-time
  figure), `ttp obligation progress o671`, result.json `done`, push left to re-review 1726.
- Open: `ttp checks` and the ponytail lane on the final head; pipeline ref_encode:audio 0.48-0.51 s against the device
  case forward 0.143 s (about 0.35 s outside the forward, not yet split); the encode stays over the 0.3 s goal, the
  'within 0.5 s of its twin' clause holds.

# t1725 state (run 6814, 23:46 PST 12-12) — newest, read this first: the chain runs on yyz2-d30u08

- Code head b45bf20e1e63 (119 added lines in models/ over ltx-rt tip a03c58046a92). Nothing pushed: the push is
  re-review 1726's. Branch head: the drivers commit after 94e2e5b8cb3a (notes and drivers only).
- Staged on the box (stage1725.sh, 9 files sha256 equal): $Q/tree-a03c58046a92, $Q/tree-b45bf20e1e63, drive1725.py,
  job1725.sh, runbox1725.sh, in/ref-a65.wav (Q=/mnt/raid/smarton/fasth3-d30u08/t1725). After an edit of job1725.sh or
  runbox1725.sh: `bash tt-project/t1725/stage1725.sh a03c58046a92 b45bf20e1e63` again.
- Chain: `ttp detach chainbox1725` started 23:44 PST in run 6814 (log and rc: tt-project/state/runs/6814/chainbox1725.*).
  Steps, each its own hold of `ttp lock yyz2-d30u08` (body at most 570 s): pair (both arms, keep_audio_encoder on) ->
  twin check -> ROWS note + o671 progress -> device case (420 s) -> ROWS note -> served-order pair -> ROWS note -> DONE.
  Markers in L=/home/smarton/fasth3/data/t1725/box: pair.ok, case.ok | case.fail, srv.ok, DONE, FAIL, QUADREPLY (sent
  23:44 PST, note 5a906def6f058b37), QUADNOTE (only after a hung job, fewer than 32 chips or a failed device open).
  Results: $L/pair/rows1725-head.md, $L/srv/rows1725-head.md, $L/case/head/rows.txt, send logs $L/jobs/<tag>.log.
  The pair job pair1-234408 got the lock at 23:44:09 PST. Its base arm ended 23:46:27 PST: 138 s, rc 0, 5 clips, 0
  kernel-cache files written after the first clip; the head arm started then with 432 s left, host load 8.41.
  A busy lock: the chain waits under it, up to 3 h (task 1738's Flash pair stands behind the pair).
- The job's line "DRAM fallback or rung lines in the log: N" (32 in the base arm) counts the VAE's
  `conv3d blocking [fallback]` warnings, not a DRAM fallback. rows1725.py (cadf0a52313c) prints its own line per arm:
  out-of-memory lines in run.log, PASS at 0, and that warning count. Read that line, not the job's count. The table's
  padded sequence length and the bytes against the base clip are the other two signs of the kept rung.
- Twin rule in the chain: wa65-s42 against blx04 pair1 base (frames ababb55c7c48, audio 578dc7fa339e), a5-s42 against
  task 1709's row on this box (frames 8f51c38b2981, audio 65973b7642bb). Rows count when at least one is equal by both.
- A started-again chain (`bash tt-project/t1725/chainbox1725.sh` under ttp detach) skips the steps whose marker exists
  and removes FAIL. Probe: `bash tt-project/t1725/probebox1725.sh <rc file>`.
- Next step when the chain ended: read $L/DONE or $L/FAIL. DONE: put the three ROWS lines in the hand-off (pass line:
  encode <= 0.3 s on a new soundtrack, or the new-soundtrack clip within 0.5 s of its twin; bytes equal in both pairs;
  DRAM fallback lines 0), run `ttp checks`, hand off done; bytes differ or a MISS: numbers back, no push, name the off
  switch MINIMAX_H3_AUDIO_T_SHARD=0. FAIL: the fallback is blx04's broker (tt-project/t1725/chain1725.sh route,
  FASTH3_BLX04_REASON set, TT_METAL_HOME=<the staged tree> in the job env), never both boxes at once.
- Still open after that: follow-up (B) cut 5 (prompt encode kept on the ref2va path), spec in result.json followups.
- yyz2-d35u02: transformer_ref fetched and checked (16 files, 66280569250 bytes), ROWS note sent 23:37 PST, ledger 9827.

# t1725 state (run 6814, 23:30 PST 12-12): route moved to yyz2-d30u08 (update 23:22 PST)

- Order: the cut 4 pair (both arms + anchor twin in one job), then the device case, then the served-order pair go to
  yyz2-d30u08, each job under `ttp lock yyz2-d30u08`, body at most 570 s. blx04's turn is the fallback, never both.
- Box facts (checked 23:25 PST): T=/mnt/raid/smarton/fasth3-d30u08; builds there: a29b7b89691c, d376121a6dc3,
  f1d42f712847 (no 7521c0d87053). Both arms run on build a29b7b89691c (the build of blx04 pair1; it differs from the
  tip's build only in cq_dispatch_subordinate.cpp, a profiler-stop fix). Leaves in $T/cache/dit: the ref2va leaf and
  audio_encoder_split-weight_wp3 are there. $T/t1709/tree-731af3ffe2de differs from the tip in 3 files: --link-dest base.
- Drivers (tt-project/t1725/): job1725.sh (box job, from t1709's job1709.sh), runbox1725.sh (both arms in one hold),
  send1725.sh (blx04 sender under the lock), stage1725.sh (trees by rsync -rlc --link-dest), chainbox1725.sh
  (detached chain), probebox1725.sh (retry_when). Local folder: /home/smarton/fasth3/data/t1725/box/.
- First-clip twin: blx04 pair1 base wa65-s42 (tree 2e1ce1686eb7, build a29b7b89691c, job 687),
  /home/smarton/fasth3/data/t1722/out/pair1/base/results.jsonl: frames_sha256 and audio_sha256 must be equal.
- Still to send: Quad reply (note 266f2784e7e61db4), ROWS note of the d35u02 fetch (13/16 files at 23:29 PST).
- Next step if this run died here: write the drivers named above (design in the previous section), stage, launch
  `ttp detach chainbox1725 --idle-ok "waits on the yyz2-d30u08 lock" -- bash tt-project/t1725/chainbox1725.sh`.

# t1725 state (run 6814, 23:17 PST 12-12) — newest, read this first

- Code head (the exact head for the device evidence): **b45bf20e1e63**, rebased onto ltx-rt tip a03c58046a92
  (tag `t1725-pre-rebase` = the head before the rebase). Code commits over the tip: 84797023d7d8 (time-shard preset
  on 4x8), a851091afc79 (test as the pipeline builds it), b45bf20e1e63 (follow-up A of #1717: `warmup` raises for a
  rung named without its request; committed with the hook `check-models-do-not-import-tests` skipped, it fails on the
  tip's own models/tt_dit/tools/diffvae_bench.py:756; black rewrapped one landed line of the pipeline file).
  CPU: `test_flash -k warmup_of` 2 passed, `test_pipeline -k "audio or warm"` 12 passed 9 skipped.
- yyz2-d35u02: `transformer_ref` fetch runs since 23:08 PST (`$T/bin/box1725.sh ref`, log `$T/jobs/box1725-ref.log`,
  rc `$T/jobs/box1725-ref.rc`, marker `$T/DONE-transformer-ref`); 4/16 files at 23:14 PST, end about 23:35 PST.
  Ledger entry #9827 (expires 14 d). When REF_OK: one note starting `ROWS ref2va-files yyz2-d35u02:`.
- Nothing of this task is queued on blx04. The blx04 chains (pair1722, chain1725, split1725) are stopped: relaunch
  them only if the route to the box drops (never both).
- Next: box-route drivers in tt-project/t1725/ (stage1725.sh, drive1725.py, job1725.sh, run1725.sh, send1725.sh,
  chain1725box.sh, probe), detached chain, hand-off `waiting`.

# t1725 state (run 6814, 23:08 PST 12-12) — read this first

Urgent update 22:48 PST: the owed jobs go to yyz2-d35u02 (lane folder /mnt/raid/smarton/fasth3-d35u02 = T, no broker, each job
under `ttp lock yyz2-d35u02`, body at most 570 s). The blx04 chains pair1722, chain1725, split1725 are stopped; nothing of this task
is queued on blx04. blx04's turn stays the fallback (relaunch those chains: they adopt recorded job state).

Have (blx04 pair1, base 2e1ce1686eb7 job 687 against head 8a4036214369 job 708, build a29b7b89691c, no keep_audio_encoder, cross-job):
| clip | s base | s head | ref_encode:audio base | head | ref rows sha | picture | sound | load1 base/head |
| wa65-s42 | 41.377 | 47.717 | 4.271 | 6.106 | equal | equal | equal | 15/28 |
| a5-s42 | 16.054 | 15.184 | 2.696 | 1.958 | equal | equal | equal | 14/28 |
| a8-s42 | 15.936 | 15.236 | 2.681 | 1.927 | equal | equal | equal | 13/33 |
Encoder load base 2.0 s, head 1.8 s -> forward about 0.68 s unsharded, about 0.11-0.12 s time-sharded. Base twin anc-s42 13.2 s.
Missing: head's anchor twin and repeat clip, a direct encoder split, the device case run, the served-order pair.

Box facts: tip tree `$T/tree-a03c58046a92`, build `$T/build-7521c0d87053`, venv, caches `$T/cache/{jit,dit}`; no `transformer_ref`
on the box (box1725.sh ref fetches it from public HF, sha256 against blx04's list). FastH3 #1736 was holding the lock at 23:00 PST.
Tooling to copy from: tt-project/t1731/{gate1731.sh,job1731.sh,stage1731.sh,box1731.sh}, tt-project/t1736/{send1736.sh,run1736.sh}.
Driver: /home/smarton/fasth3/data/t1722/job/drive1717.py (+ T1725_KEEP=1 -> pipeline.keep_audio_encoder = True after create).
Inputs: /home/smarton/fasth3/data/t1663/stage/in/t1663/{first.jpg,last.jpg,prompt.txt},
/home/smarton/fasth3/private/audio-ref/t1707/in/{ref-a5.wav,ref-a8.wav}, /home/smarton/fasth3/data/t1722/in/ref-a65.wav.

Plan on the box (one detached chain, tt-project/t1725/chain35.sh): ref fetch+sha -> stage head tree (--link-dest tip tree) and inputs
-> leaf build sends (T1707_BUILD=1) until ref2va leaves exist -> pair job: base arm (tip tree) then head arm, each
`wa65-s42,a5-s42,a8-s42,a5-s42,anc-s42` with keep on; first clip base wa65-s42 must equal blx04's base wa65-s42 by bytes, else stop
-> device case on head -> served-order pair (`wanc-s42,a8-s42,anc-s42`) -> ROWS notes + o671 progress + done marker.
Code still to do: rebase 8d33cd20d602 + 8a4036214369 onto tip a03c58046a92; follow-up (A): `warmup` raises ValueError naming a rung
in `rungs` with no `rung_requests` entry (pipeline_minimax_h3.py about 3540), one CPU test. Cut 5 (follow-up B): followups entry only.

# t1725 (fix of review 1724 on t1722): state at 19:38 PST 12-12, run 6771

Code head 8a4036214369 (helper `_audio_encoder_t_shard`, behaviour test, device case as the pipeline builds it). No push in
this task (re-review 1726 pushes; coordinator update 19:25 PST: if clip bytes differ, no push, ROWS note, hand back).
CPU proof of the two tests (checks' stub call): HEAD `-k build_audio_encoder_time_shards` 1 passed; device case skipped on
stubs; on base 2e1ce1686eb7 ImportError `_audio_encoder_t_shard`; head minus the 4x8 preset line: AttributeError
'NoneType' has no 'factor', 1 failed.

Device evidence: none yet. blx04's gate refused every submit 18:3x-19:31 PST (another owner's job waiting, a broker update
pending). Job folder D=/home/smarton/fasth3/data/t1722/job, results Q=/home/smarton/fasth3/data/t1722. Chains (detached):
1. chain1722 (split; 60 tries, ends about 20:30 PST if never admitted) -> `$Q/chain-split.done`, rows `$Q/out/split*/`.
2. pair1722 (arms base, cut = tree 8a4036214369, cut14; run id pair1) -> `$Q/chain-pair.done`, `$Q/rows-pair-1722.md`.
3. chain1725 (this run; waits for 2): rows `$Q/rows1725-pair1-cut.md`, `-cut14.md`; device case `$Q/out/devtest/rows.txt`;
   served-order arms (plan wanc-s42,a8-s42,anc-s42; run id srv1, labels base and cut) -> `$Q/rows1725-srv1-cut.md`;
   marker `$Q/chain-1725.done` (its exit code), log `$Q/chain-1725.log`. Each rows step sends a ROWS note and o671 progress.
Driver `$D/drive1717.py` now carries `tt-project/t1725/drive1717-rows.patch` (sha256 of the encoded reference rows per
clip in `reference_rows_sha256`, tensors in `<arm>/rows/<clip>.pt`); `rows1725.py <run folder> <base> <head>` prints the
base-against-head table (seconds, encode, forward, rows equal, dB, picture/sound sha, rung, load1, trouble lines).

Wake probe: `bash /home/smarton/fasth3/data/t1722/job/probe1725.sh` (chain-1725.done or 23:30 PST 12-12).
Next step at the wake: read the rows files above and `$Q/chain-*.log` tails. Judge: (1) split forward unsharded against
time-sharded; (2) pair pass line: encode <= 0.3 s on a new soundtrack, or new-soundtrack clip within 0.5 s of its twin;
(3) rows sha equal or the dB, sound by loudness/clipping/noise, picture by h3_clip_measures.py (through fasth3-cpu);
(4) srv1: picture/sound sha equal on anc-s42 and no trouble line, rung equal. Bytes differ: ROWS note with seconds, dB of
rows and sound, both clips' paths; no push. A miss: name MINIMAX_H3_AUDIO_T_SHARD=0 to sulphur. If a chain ran out of
tries with nothing admitted: relaunch it (`ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash $D/<chain>`;
it adopts recorded jobs) and hand off waiting again. Left for the hand-off: `ttp checks --target origin/ltx-rt`, slop,
ponytail lane were run in run 6771 (see result.json of run 6771).

# t1722 audio ref cut 4: the encode of a new soundtrack

Run 6742 started 18:12 PST 12-12. Head at start 2e1ce1686eb7 (= ltx-rt minus one unrelated commit; tip 7521c0d87053).

- Split fallback (added 19:42 PST 12-12): `tt-project/t1725/split1725.sh` runs detached (`split1725`), waits for
  `$Q/chain-1725.done`, and sends the encoder split again (3 sends at most, 90 tries each) only when
  `$Q/rows-split-1722.md` is missing; marker `$Q/chain-split2.done`, log `$Q/chain-split2.log`. The wake probe
  `$D/probe1725.sh` now passes on that marker (or after 23:30 PST 12-12).
## Step 1: stage split from existing logs (no device job needed for this part)

Source: blx04 pair job 603 (t1709, 17:36-17:38 PST 12-12), `/home/smarton/fasth3/data/t1709/out/j1212-173214/`,
cut-1 tree 941156b2a75e, env MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1, load1 about 32.

| clip | total s | encode_references | ref_encode:audio | note |
|---|---|---|---|---|
| a8-s42 (new 8 s soundtrack, warm) | 13.977 | 0.748 | 0.741 | twin anc-s42 13.147: +0.83 s |
| a5-s42-r2 (repeat) | 13.089 | 0.005 | - | kept rows (cut 2) |
| anc-s42 (twin, no audio) | 13.147 | - | - | |

- The 0.748 s = 0.741 s `MiniMaxH3AudioEncoder.forward` + 0.007 s host (key hash, pad, normalize). `_prepare_audio_encoder` 0.000 s with cut 1.
- Other stages, a8 minus twin: denoise +0.06, export +0.02, draw latents +0.016, prompt 0, decode 0.
- Program cache misses 0: every soundtrack is padded to 604 hops (483200 samples), one program for all lengths.
- No log splits the 0.741 s further: the first device job takes the inner split.
- Base tree (no cut 1) reloads the encoder per new soundtrack: +2.1 s (`_load_resident:MiniMaxH3AudioEncoder`). Cut 1 (task 1709, 941156b2a75e) is NOT on ltx-rt.
- Bytes of job 603 (for the step 5 byte match): a5 frames 8f51c38b2981 / audio 65973b7642bb; a8 12b036e1026d / fb32480ebd2e; anc b8872b87d7b1 / 56a8797e1572.

## Code facts

- Encoder: `models/tt_dit/models/audio_vae/minimax_h3/encoder_minimax_h3_audio.py`. No traced path. Unsharded on 4x8 (stereo = batch 2 over mesh rows, replicated over 8 columns), fp32.
- The audio decoder's vocoder is traced (`@traced_function` on `_forward_device`, vocoder_ltx.py): "~70 % host-bound".
  `trace_audio` is True on the 4x8 preset under MINIMAX_H3_DYNAMIC_LENGTH=0; `_decode_audio` replays it.
- drive1707 jobs open the mesh with MESH_4X8_RING (no trace_region_size) and still capture the decoder trace (25.7 MB per device).
- T-shard option (`MINIMAX_H3_AUDIO_T_SHARD=1`, factor 8 on axis 1): not bit-equal (test asserts PSNR >= 40 dB only).
- The pipeline takes only `[0]` (mean) of the encoder: `logs_proj` conv and its readback are unused work.

## Plan

1. Job 1 (encoder only, about 2 min on blx04): `tt-project/t1722/split1722.py`: staged timers with sync, dispatch vs device wait,
   arms served / nologs / traced / tshard8, row hashes.
2. Stop condition: device forward alone > 0.5 s and not parallelizable: proposal only.
3. Smallest change by the split. Test, checks, device before/after, land.

## Coordinator updates 18:24 PST (win over the spec)

- Job 613 (t1716, ltx-rt 2e1ce1686eb7): new 8 s soundtrack +2.85 s over twin before cut 1 (2.08 s encoder reload, 0.68 s forward). Rows: /home/smarton/fasth3/data/t1716/DEVICE-ROWS-1716.tsv.
- Before any proposal: say what the 0.68 s is made of (host prep, transfers, device time); size both routes (beside prompt/picture encode; a shorter program).
- Guest boxes down: device jobs on blx04 in its turn, about 300 s each, a row per clip as it ends.
- Audio refs are served on full H3 and 10eros-max via -r2v twins; LightX2V + audio ref has no served run.
- o674 (msg 5068): run open device work in parallel on idle boxes. Acked: none idle for us, so blx04.

## Coordinator update 18:43 PST

- Cut 1's pair (task 1709): with the encoder kept loaded a new soundtrack is +0.73 s over its twin: the 0.5 s line needs 0.23 s or more from this cut.
- The split may go to f201 (through tt-project/t1597/submit1597.sh) or to blx04 in turn, never both. f201 at 18:46 PST: route test rc 0, but
  `tt-project/t1597/gate1597.sh check` says BUSY (the serving worker holds the box; no route note on file). So blx04 it is.
- Served case: h3-10eros-max-r2v, 6 forwards, 10 s 1344x768; the encoder forward is the same on that twin.

## State (18:52 PST, after compaction 7)

- Candidate change committed, code only: 8d33cd20d602 (`"audio_t_shard": True` on `_PRESETS_BH[(4, 8)]` + test
  `test_blackhole_presets_time_shard_the_reference_soundtrack_encoder`). NOT yet confirmed on a device.
  CPU record: with the change the new test + `test_presets_never_trace_a_dynamic_length` + `test_resolve_audio_t_shard`: 12 passed; on the
  base code the new test: 1 failed. The commit needed `SKIP=check-models-do-not-import-tests` (that hook fails on
  models/tt_dit/tools/diffvae_bench.py:756, an LTX file this task does not touch).
- Staged trees: /home/smarton/fasth3/data/t1722/stage/tree-8d33cd20d602 (base tree + the 2 files) and
  tree-941156b2a75e-plus-8d33cd20d602 (cut 1's tree + the preset line). CPU collect check passed on both.
- Two detached chains, both waiting on blx04 (sulphur's test hold /home/smarton/sulphur/ltx-server/tt-project/state/holds/blx04.test-hold,
  set 18:36 PST, refused 10 times by 18:50 PST):
  1. `chain1722` (split job, since 18:31 PST): log /home/smarton/fasth3/data/t1722/chain-split.log, rows -> rows-split-1722.md, marker chain-split.done.
  2. `pair1722` (since 18:50 PST; starts after the split chain's marker): arms base, cut, cut14, one job each (run id pair1, out/pair1/<arm>/),
     log chain-pair.log, rows -> /home/smarton/fasth3/data/t1722/rows-pair-1722.md, rc file tt-project/state/runs/6742/pair1722.rc.
- Also detached at 18:51 PST: `checks1722` = `ttp checks --target origin/ltx-rt` on head 3c93f4751e4b (code commit 8d33cd20d602); result in
  tt-project/state/runs/6742/checks1722.{log,rc}. `ttp slop --diff 1b60ae05655f..8d33cd20d602`: adds none of what the scan counts.
- Wake probe: `bash /home/smarton/fasth3/data/t1722/job/probe1722.sh` (0 once out/pair1/cut/done or chain-pair.done exists, or after 20:50 PST).
  If it woke on the time bound with no rows: look at the hold, `tt-project/t1597/gate1597.sh check` (f201) and the chain logs; both chains keep retrying.
- Next (a wake that judges): read rows-split-1722.md (what the 0.68-0.74 s is made of; tshard8 time and row hashes against served) and
  rows-pair-1722.md (per arm: ref_encode:audio, clip minus twin, bytes against job 603 and against base). Then:
  - tshard8 good (encode <= 0.3 s or cut14 a8 within 0.5 s of its twin; rows equal, or picture lines + sound quality hold):
    `ttp checks --target origin/ltx-rt`, `ttp slop`, ponytail review on the land head (branch off origin/ltx-rt + cherry-pick 8d33cd20d602;
    rebase on task 1709's commit if it landed), `ttp push --detach`, landed note, serve line, note to sulphur, `bin/fasth3-gap-row`.
  - not good: stop condition / proposal with the split table and the options (shorter program, traced replay, beside the prompt encode, no logs).

## Step 5 prep (device pair), written before the change exists

- One arm a job (about 170 s of a 300 s job): `tt-project/t1722/run1722b.sh <budget> <label> <tree> <run id> [check]`, rows by `rows1722b.py`.
  Clip driver: a copy of task 1717's, /home/smarton/fasth3/data/t1722/job/drive1717.py (sha256 e1341300b565d82a), arms anc, a5, a8, a65.
- Plan `wa65-s42,a5-s42,a8-s42,a5-s42,anc-s42`: warm-up with a 6.5 s soundtrack (/home/smarton/fasth3/data/t1722/in/ref-a65.wav, the last
  6.5 s of ref-a8.wav, sha256 bcba8e4af4252ab8) pays the capture and the encoder program; then new 5 s, new 8 s, the 5 s again, the twin.
- Arms: base = /home/smarton/fasth3/data/t1709/stage/tree-2e1ce1686eb7; cut = my head staged the same way at
  /home/smarton/fasth3/data/t1722/stage/tree-<sha> (COMMIT, conftest.py, models, pytest.ini, tests, tt_py_test_utils_common);
  a third arm, cut 1 (941156b2a75e) plus my commit, for the line "within 0.5 s of its twin with cut 1 in".
- Build a29b7b89691c for all arms (what job 603 used, so bytes can match). The ltx-rt tip 7521c0d87053 differs from 2e1ce1686eb7 by one
  C++ file (the profiler's terminate path) and has no build: the pair runs on 2e1ce1686eb7 +- my change, and the push is rebased on the tip.
- 'cross-job, same box': each arm judged by its own clip minus twin.

## Route sizing from logs and code (before the split job)

- Job 603 conditioning of a8-s42: encode_prompt 0.365 s (twin 0.363), encode_references 0.748 s, draw latents 0.052 (twin 0.036). The only
  other conditioning stage is the prompt encode, 0.36 s: running the soundtrack encode beside it can hide at most 0.36 s, and only if
  one of the two leaves the chips idle (host-bound). The split job's dispatch arm says how much of the 0.68-0.74 s is host.
- Shorter program: time is about linear in hops. 604 hops now. A 10 s clip takes at most 400 hops; 8 s = 320, 5 s = 200. With a 12-hop
  margin: 8 s about 0.55x (0.38-0.41 s), 5 s about 0.35x (0.24-0.26 s). Each new length needs its own compile (seconds, to be measured in
  the short arms' first_s) unless bucketed.
- T-shard on the 8 columns: `audio_t_shard` is a preset flag read only by `_build_audio_encoder` (pipeline_minimax_h3.py:2523); True on the
  4x32 preset, off on 4x8. `MINIMAX_H3_AUDIO_T_SHARD=1` turns it on. The decoder's shard is a different setting (`audio_t_factor`).
  A flip is a one-line preset change; whether rows stay equal is in the tshard8 arm.
- Unused work: `logs_proj` and its readback (pipeline takes only the mean).

## Jobs

(no job id by 18:50 PST: every submit refused, see State)
