# Task 1916: set-up dependence fix (AdaLN prepared table projected a tile row a call)

## Done
- Code commit 6529b06a6551 (on ltx-rt tip 91b739f8f40b): block's `prepare_modulation` projects 32 rows a call and concats.
  New host test `test_prepared_table_is_projected_a_write_at_a_time` fails on base (`assert 256 <= 32`), file passes (11).
- Python diff c1386094baad..HEAD is only this commit; 91b739f8f40b is C++ (MeshDevice close). Build key of the head: 91b739f8f40b
  (on yyz2-d30u08: /mnt/raid/smarton/fasth3-d30u08/build-91b739f8f40b, done 12:58 PST).

## Device proof (yyz2-d30u08, broker only, kit tt-project/harness/templates/broker-box/send.sh)
- Box folder: /mnt/raid/smarton/fasth3-d30u08/t1916 (tree-6529b06a6551, bin/, job.env, in/ copied from t1908/in).
- Job script tt-project/t1916/job1916.sh = task 1908's job1908.sh with Q=t1916; driver = task 1908's drive1908.py unchanged.
- State of sends: tt-project/t1916/broker (BROKER_BOX_STATE). Chain: tt-project/t1916/chain.sh under `ttp detach`.
- Reference hashes (clip / sound, first 16), task 1908:
  - lx voice+first+last: cb3e5994dbb07653 / 6de36759eb4e705f (capture-first today: b35bb38b35597dbb / 029f0b54195dbff5)
  - lx first+last: 7af952b15179b38c / f57fadb103cc8f24 (capture-first today 1bbec331d069274c / afa5b82b10a7d14e)
  - lx text: 4f22a1784540ba04 / 4fc783f6b12a6f5a (capture-first today 5ea1e337f453c281 / 1fb2ae7865f70b31)
  - flash first+last: 436e15def240e56d / 32797334e39ce385; flash text: 004e7d66061566a2 / 3a4914c03fc0b7ce
  - erosmax first+last as served (serving's set): 5481000b72838e54 / b00199da8fb065cb
- Cells: lx-voice-fl-serving, lx-voice-fl-tree, lx-text, lx-fl, flash-fl, flash-text, erosmax-fl, seconds.
- A cell not byte-equal: stop, land nothing, report rows.

## Next step
See the bottom section "State" (updated as jobs go).

## State
- 13:39 PST update acked (go confirmed, no load key in notes, serving note goes to thread 2b6c5549fcdfea25 per kind);
  13:46 PST update (o942 is mine too) acked; `ttp obligation progress` sent for o939 and o942.
- Ledger entry #10650 for /mnt/raid/smarton/fasth3-d30u08/t1916 on yyz2-d30u08 (expires 12-21).
- Proof chain: `ttp detach t1916-chain` started about 13:44 PST (tt-project/t1916/chain.sh; log and rc in the run folder
  of run 7513, t1916-chain.{log,rc}). Cells in order lxvs lxvt lxfl lxtext flfl fltext eros; results in
  tt-project/t1916/proof.log (`CELL <tag> clips 2 PASS|FAIL`) and rows/<tag>.jsonl; a rerun of chain.sh resumes at the
  first cell without rows/<tag>.ok. First job 334 (lxvs) ran from about 13:51 PST.
- Seconds cell: `ttp detach t1916-time` started 13:52 PST (tt-project/t1916/time.sh sec first 4; quiet option; rig
  commit 6b1762d20bd1). Driver time1916.py: LightX2V plain first + last (the 10 s clip), serving's device set,
  capture-first; arms N (tree's 32-row prepare) and O (old one-call body) switched on the block class per clip;
  clips N first, O drop, N drop, then timed pairs NO ON NO, sync N O (prepare between two device synchronizes),
  pair ON, sync O N; rows in rows/sec.jsonl (kind clip: arm, role, wall_s, sections_s, step_end_s, prep_s, sha, seq,
  load1, aiclk, load_end) plus the QUIET rows. Expected hashes: N 7af952b15179b38c, O 1bbec331d069274c.
  If N costs over 0.05 s a clip more than O: `time.sh sec2 first,tabfirst 3` (one job, both set-ups) and say which
  is cheaper.
- Landing: land branch = 6529b06a6551 itself (child of ltx-rt tip 91b739f8f40b, so the landed sha is the proven one)
  unless ltx-rt moved; ponytail lane and `ttp checks --target origin/ltx-rt` first; note to ltx-rt-mac before the push.
- Next: read proof.log and rows/sec.jsonl; then steps 4 and 5 of the spec.

## Update 14:05 PST (12-14)

- Job 334 (cell lxvs, try 1) ended rc 6 at 13:59 PST with no clip: build-91b739f8f40b has a cold kernel cache on the
  box (707 of 2137 found; two firmware commits since task 1908's build-a29b7b89691c), the forward-first arm hit pytest's
  405 s limit while compiling. Not the fix. Each kind pays this once.
- Chain sent again at 14:00 PST as detach `t1916-chain2` (old chain.sh: stops on rc 6). `chain.sh` now resends a cell
  whose arm ran into `Failed: Timeout` (up to 3 tries) and counts every clip of a resent tag. `chain-sup.sh` (detach
  `t1916-chain3`) waits for chain2's rc and runs chain.sh again (up to 3 times) while it stopped on rc 6.
  Wait probe: `ttp detach --check <run>/t1916-chain3.rc` and `<run>/t1916-time.rc`.
- Seconds job is broker job 336 (tag `sec`), queued behind job 335 (task 1913). It may also end with few or no timed
  clips (cold cache): then `tt-project/t1916/time.sh sec2 first 4`.
- Review (opus, fresh context): Ship, no block. One note: pipeline_minimax_h3.py:5396 comment ("one projection a
  block (one FSDP gather of its weight a denoise)") is now inexact; with dit_fsdp on, each of the 8 calls gathers the
  2688 x 24192 weight again (7 more gathers a block a job). dit_fsdp is on only for dynamic-length ref2va and the
  Wormhole preset; the proof rig's voice cell is ref2va with dynamic_length false (no FSDP). Seconds on an FSDP worker:
  not measured yet (driver has no FSDP option): a row to add or a follow-up; say so in the hand-off and the serving note.
  `ponytail.json` written for head 6529b06a6551054d40fc44b489c42a85f0533deb, verdict pass.
- Times note sent 14:04 PST: on ltx-rt about 17:15 PST, 18:00 PST stands unless a kind needs more than two tries.
- Checks: `ttp checks --target origin/ltx-rt --detach` started 13:56 PST (result: `ttp checks --result <run>`).
- Land: branch at 6529b06a6551 itself (child of the ltx-rt tip), `ttp push --detach`, only after every cell is PASS.

## Update 14:15 PST (12-14): yyz2-d30u08 held after job 334; rig moved to the warm build

- Job 334 (lxvs try 1, build-91b739f8f40b, cold kernel cache) ran into pytest's 405 s limit inside the first forward
  (13:59:14 PST). The process closed the device and exited 6, but the broker's post-job gate found 3 chips at the busy
  AI clock and ran `tt-smi -glx_reset` (job 339). After it: AER burst on chip 15 (0000:48:00.0), fabric check killed,
  bridge-reset chip 15 (342), fabric check failed rc 134 (343), second reset (344), fabric check failed (345);
  server.log 14:03:48 PST "climbing to the host rung". At 14:08 PST the ssh route to the box went down.
  I did nothing on the box. Urgent note to Quad: 2ce78259e3b3c6fd. Times note sent (18:00 PST stands only if the box
  is back by 15:45 PST; landing about 2 h 15 min after the box is back).
- No proof cell has run. Stopped by me (`ttp detach --stop`): t1916-chain2, t1916-chain3, t1916-time. Still in the
  box's queue when the route went down: my jobs 336 (`sec`) and 340 (`lxvs`), both for the cold build:
  `tt-project/t1916/cancel-cold.sh` ends them (the hand-off's `on_pass_cmd`; run it first at the wake if it has not).
- Rig change: chain.sh and time.sh now use `B=$L/build-a29b7b89691c` (task 1908's build, warm cache, 20+ clean jobs)
  with the landing head's Python tree (tree-6529b06a6551). Between that build and 91b739f8f40b: 5 C++ files, 35 lines
  (MeshDevice close: pinned-memory cache released earlier; dispatch_s: terminate after the RT profiler), no ttnn or
  tools Python. Say so in the hand-off: Python of the landing head, build two C++ commits behind, and why.
  chain.sh no longer resends after a time-limit failure (chain-sup.sh removed); time1916.py has `T1916_FSDP=1`
  (`time.sh <tag> [arms] [pairs] [fsdp]`).
- Checks: `ttp checks` passed, 4 of 4, on 2fe87604bcd1 (holds 6529b06a6551). Review: pass (ponytail.json of run 7513;
  a new run needs its own ponytail.json naming 6529b06a6551054d40fc44b489c42a85f0533deb: copy the verdict from
  `tt-project/t1916/ponytail-7513.json`).
- Open question for the coordinator: job 334 was the first job I know of on build-91b739f8f40b on this box, and the
  broker said it left chips at the busy clock after a close. Whether that is the time-limit path or that build's new
  close is not known.

### Next step at the wake (box reachable)
1. `bash tt-project/t1916/cancel-cold.sh` (if jobs 336/340 still wait). `ls -d /mnt/raid/smarton/fasth3-d30u08/build-a29b7b89691c` on the box.
2. Read Quad's answer (`ttp note --status 2ce78259e3b3c6fd`) and the broker's state; while it holds the device, jobs
   wait in its queue. Two reads 40 s apart for task 1908 jobs, then:
   `ttp detach t1916-chain4 --idle-ok "waits on the yyz2-d30u08 broker" -- bash tt-project/t1916/chain.sh` and, after the
   first cell passed, `ttp detach t1916-time2 --idle-ok "..." -- bash tt-project/t1916/time.sh sec first 4`.
3. Then as before: read proof.log, rows/sec.jsonl; ltx-rt-mac note; land 6529b06a6551; landed, serving and ROWS notes;
   receipts o939 and o942; box hours for each job (334: 421 s recorded).
- 14:16 PST: cancel-cold.sh now ends only a waiting job (a running one is left to end by itself) and frees its tag
  (`broker/<tag>.job` moved to `.job.cancelled`): the kit adopts a tag's recorded job, so without it chain.sh would
  adopt job 340 (cold build). At the wake check `ls tt-project/t1916/broker/*.job` is empty before starting the chain;
  if a hold still stands on the box (`tail` of /var/log/tt-device-broker/server.log: `HELD`), a job sent now is refused
  like job 338 was: wait for the hold to lift (probe that line), do not send into it.
  Box hours for job 334 recorded (421 s). Obligation progress o939 and o942 recorded 14:14 PST.

## Update 14:20 PST (12-14): coordinator update of 14:14 PST (acked)
- ltx-rt's tip is 866e64f2e43c (task 1913, Python only, two files, same build as 91b739f8f40b). At the wake:
  `git fetch origin ltx-rt`; `git switch -c ttp/t1916-set-up-dependence-fix-the-adaln-table-a--land origin/ltx-rt`;
  `git cherry-pick 6529b06a6551` (keep the Co-Authored-By line; SKIP=check-models-do-not-import-tests); new sha X;
  rerun the unit test file by id; switch back to the task branch. Stage tree-X on the box (`git archive X` or the
  earlier staging way, `--link-dest` against tree-6529b06a6551) and set `SHA=X` in chain.sh and time.sh, so every
  cell, the voice cell (a) above all, runs on the final landing head. ponytail.json of that run must name X in full
  (the diff is the same patch: re-run the review lane on X or, if the patch-id is equal, say so in the verdict file).
- Hint: task 1913's job 335 compiles the same voice + first + last kernels on build-91b739f8f40b. Use that build only
  if its cache is warm now (a job of task 1913 ended clean on it) and a job on it did not leave the box held;
  otherwise stay on build-a29b7b89691c. Either way name the build beside the rows.
- Chat has: on ltx-rt about 17:15 PST, latest 18:00 PST. My note: 18:00 PST holds only if the box is back by
  15:45 PST. A moved time: at once a note starting `ROWS set-up fix, times:` (under 900 characters).

## Run 7522, state at 14:46 PST 12-14 (3rd compaction)

Done:
- Landing head X = 03e0006307791770c9ed5fbb8840a6245a6f4fcd on the land branch (ltx-rt tip 866e64f2e43c + the fix). Host tests 11 passed. Review lane pass (`tt-project/t1916/ponytail-03e000630779.json`; copy to `$TTP_RUN_DIR/ponytail.json` in the pushing run).
- Cell lxvs (LightX2V voice + first + last, serving's set) PASS on X, build-a29b7b89691c, broker job 355 (started 14:24:58 PST, 242 s, ended by itself): both arms cb3e5994dbb07653 / 6de36759eb4e705f. Quad's word (14:38 update): rows of jobs after 14:14:24 PST are fine, no mark.
- chain.sh stdin bug fixed (`ssh -n`, `< /dev/null`), inner arm limits removed from job1916.sh and jobt1916.sh (`--timeout=0`), restaged at `$Q/bin`.
- Chain `t1916-chain5` (detached, run 7522 folder: `t1916-chain5.{log,rc}`) runs cells lxvt, lxfl, lxtext, flfl, fltext, eros on build-a29b7b89691c with the shared kernel cache. First job: broker job 360 (lxvt).

Open (superseded: the private-cache plan `$Q/jit91` and the cache-flip idea; both dropped, `$Q/jit91` removed):

## Run 7522, state at 15:05 PST 12-14 (4th compaction): three lanes queued; hybrid cell for the own build

Facts found 14:50-15:00 PST:
- The shared kernel cache does NOT flip between builds: its manifest has 8,600 keys only for build-a29b7b89691c and
  1,630 only for build-91b739f8f40b, none shared (the kernel hash holds root-based include paths and the compiler
  path: kernel.cpp:932-940, build.cpp:704-720; nothing from the host library).
- No compile-only warm route for build-91b739f8f40b: the prewarm tool writes to the recorded hash dir with the
  recorded build-state hash (kernel_prewarm.cpp:895, 295-299), so it only replays recipes compiled under the same
  root. A capture-first arm wholly under the 91b root needs about 2670 never-compiled kernels (0.245 s each in job
  334, maybe more): cannot end by itself inside 570 s.
- The builds differ (git, build inputs) in 4 host files of tt_metal/distributed and the dispatch kernel
  cq_dispatch_subordinate.cpp, which every job compiles from KP (= the head's kernel sources). On the box
  `diff -rq` of tt_metal/hw, tt_metal/api, tt_metal/hostdevcommon between the two roots: no difference. The
  compiled firmware (tt_metal/pre-compiled, 1112 files) and runtime/hw/lib/*.o (9) differ in bytes (same sources,
  each compiled under its own root; not looked into further).
- So cell (a) "on its own build" runs as the hybrid cell `lxvs91`: tree 03e000630779, host libraries of
  build-91b739f8f40b (LD_LIBRARY_PATH, PYTHONPATH), TT_METAL_HOME = build-a29b7b89691c (compiler, includes,
  firmware, warm cache). job1916.sh has a 10th argument for that kernel root (restaged at `$Q/bin`). Coordinator
  told at 15:02 PST (plain note): I count lxvs91 as the voice cell on the landing head, for the landing and the
  serve line, unless it says no.

Detached lanes (run folder /home/smarton/fasth3/tt-metal/tt-project/state/runs/7522):
- `t1916-chain5` (chain.sh): lxvt (job 360, ran from 14:55 PST), lxfl, lxtext, flfl, fltext, eros -> proof.log
- `t1916-lane2` (lane2.sh): lxvs91 -> proof91.log, rows/lxvs91.jsonl (with `JIT cache stats` lines: the first
  arm must show hits near 4976/4976; many misses would mean the hybrid did not hit the warm cache); then
  `time.sh sec first 4` -> rows/sec.jsonl
- `t1916-lane3` (lane3.sh): eros, fltext, flfl (from the end; chain.sh skips cells with rows/<tag>.ok) -> proof3.log
A lane stops at a job that does not end rc 0 or a cell that is not byte-equal (spec: stop, land nothing, report).

Coordinator update 14:53 PST (acked): after `ttp push`, and only when the voice cell passed on the exact landing
head on its own build, move the serve line (line 1, `serve:`, of /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt,
keep the form) to the landed commit; a note starting `ROWS serve line:` under 900 characters; name the new serve
line in the serving note (thread 2b6c5549fcdfea25). If task 1891's hang fix (models/tt_dit/layers/audio_ops.py;
told for about 16:00 PST, latest 16:45 PST) reaches ltx-rt first: rebase onto it, cells already passed stand
where its file is not on their path, and the final voice cell runs on the exact landing head (so: restage the
new head's tree, resend lxvs91 with the new sha under a new tag; a new build key means a new build of the host
libraries on the box first, `fasth3-build --key`). If the serve line cannot be moved, say so in the hand-off.

### Next step at the wake
1. Read proof.log, proof91.log, proof3.log, rows/sec.jsonl and the three `.rc` files. Any FAIL: stop, report rows.
2. Box hours for each finished job (`fasth3-box-hours add yyz2-d30u08 1916 <s> "<what>"`; done: 334, 355).
3. Seconds: N against O from rows/sec.jsonl; over 0.05 s a clip -> `time.sh sec2 first,tabfirst 3`.
4. `git fetch origin ltx-rt`; moved with audio_ops.py -> rebase the land branch, host tests, review lane note,
   restage, rerun the voice cell on the new head. Else: note to ltx-rt-mac (`--reply e507442db34a726d`), copy
   tt-project/t1916/ponytail-03e000630779.json to `$TTP_RUN_DIR/ponytail.json`, `ttp push --detach` from the land
   branch, then: `landed:` note, serve line + `ROWS serve line:` note, serving note (`--reply 2b6c5549fcdfea25`,
   per kind, device row / by code, commit, seconds, the serve line; never the load key), `ROWS set-up fix: ...`
   with each cell's build, obligation receipts o939 and o942, result.json (`done`, `no_push`).
5. Times word in chat: on ltx-rt about 17:15 PST, latest 18:00 PST; a slip -> `ROWS set-up fix, times: ...` at once.

## Run 7522, state at 15:10 PST 12-14 (5th compaction): correction for the hybrid cell lxvs91

- The runtime root is NOT taken from `TT_METAL_HOME`. `tt_metal/llrt/rtoptions.cpp:358-378`: `TT_METAL_RUNTIME_ROOT`, else the root
  ttnn sets at import (`ttnn/ttnn/__init__.py:737-746`: the build dir whose ttnn package is imported). So job1916.sh now puts
  `TT_METAL_RUNTIME_ROOT=$HB` into the arm's env when the 10th argument names another kernel root (restaged at 15:02 PST, before
  job 363 started). `realpath` of build-a29b7b89691c on the box is the same string, so the kernel hashes are the warm ones.
- Queue at 15:06 PST: 361 (t1891) running, 362 (t1891), 363 lxvs91 (lane2), 364 eros (lane3), 365 lxfl (chain5); then fltext, flfl,
  lxtext and the seconds job `sec` (lane2, after lxvs91). Expected end of all lanes about 16:10 PST.
- lxvt PASS (job 360, build a29b, tree's set): both start orders cb3e5994dbb07653 / 6de36759eb4e705f.

### Next step at the wake
1. `bash tt-project/t1916/read.sh`: every lane's rc, every CELL verdict, lxvs91's JIT stats (hits near all lookups = it ran on build
   a29b's warm kernels), the seconds rows. A cell that is not byte-equal: stop, land nothing, report the rows.
2. Box hours for each job after 360 (`fasth3-box-hours add yyz2-d30u08 1916 <s> "<what>"`).
3. Seconds: N (32 rows a call) against O (one 256-row call) from rows/sec.jsonl; over 0.05 s a clip: `bash tt-project/t1916/time.sh sec2 first,tabfirst 3`.
4. `git fetch origin ltx-rt`. Tip still 866e64f2e43c: note to ltx-rt-mac (`ttp note --reply e507442db34a726d`), copy
   tt-project/t1916/ponytail-03e000630779.json to `$TTP_RUN_DIR/ponytail.json`, `ttp push --detach` from the land branch. Tip moved
   (task 1891's audio_ops.py): rebase the land branch, host tests, restage the tree, rerun the voice cell on the new head, new review record.
5. After the landing: `landed:` note, serve line (line 1 of /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt) only if lxvs91 passed,
   `ROWS serve line:` note, the per-kind note to serving (`--reply 2b6c5549fcdfea25`), `ROWS set-up fix:` notes, receipts o939 and o942,
   final result.json with `no_push` naming the landed commit.

## Run 7549, state at 16:14 PST 12-14

- Cells on head 03e000630779 (build a29b7b89691c unless said): lxvs PASS (job 355, serving's set), lxvt PASS (360, tree's set),
  lxvs91 PASS (363, host libraries of build 91b739f8f40b, kernels and firmware under build a29b's root, JIT 4976/4976 hits),
  lxfl PASS (365) 7af952b15179b38c / f57fadb103cc8f24, lxtext PASS (375) 4f22a1784540ba04 / 4fc783f6b12a6f5a,
  eros PASS (364) 5481000b72838e54 / b00199da8fb065cb, fltext PASS (374) 004e7d66061566a2 / 3a4914c03fc0b7ce,
  flfl job 379 (arm lazy 436e15def240e56d / 32797334e39ce385 as wanted; arm first running at 16:13 PST).
- Seconds, job 369 (quiet, serving's set, LightX2V plain first + last, 243 frames, capture-first, steady clips, 4 a side):
  after (32 rows a call) 12.377 s median, prepare 0.154 s; before (one 256-row call) 12.264 s, prepare 0.022 s: +0.11 s a clip.
  Over 0.05 s, so job sec2 (broker job 381, `time.sh sec2 first,tabfirst 3`, detached in run 7549) times task 1908's arm
  tabfirst (arm T) in one job with N and O. Rows: tt-project/t1916/rows/sec2.jsonl once time.sh ends.
- Decision 16:12 PST: land 03e000630779 as reviewed once flfl passes and ltx-rt's tip is still 866e64f2e43c. The 32-row
  prepare is needed in either design (a schedule that does not fit the resident tables always takes the prepare path);
  tables allocated before the captures (tabfirst) would be a second, byte-equal change with its own memory proof, named
  as a follow-up if sec2 shows it cheaper.
- Box seconds recorded for jobs 360, 363, 364, 365, 369, 374, 375. Open: 379 (flfl), 381 (sec2).

### Next step at the wake
1. `cat $RUN/t1916-sec2.rc; cat tt-project/t1916/rows/sec2.jsonl` (RUN = state/runs/7549): arms N, O, T timed rows.
2. Push state: the `retry_when` of `ttp push --detach` (in result.json of run 7549). After the landing: `landed:` note, serve
   line, `ROWS serve line:` note, note to serving (`--reply 2b6c5549fcdfea25`), `ROWS set-up fix:` notes, receipts o939 and o942.

## 16:24 PST: sec2 (job 381) read; push starts
- sec2, one job, capture-first then tabfirst (tables for 128 rows allocated before the traces), LightX2V plain first + last 243 frames,
  serving's set, build a29b: N (32 rows a call) 12.395 / 12.408 / 12.419 s, O (one call) 12.278 / 12.312 s, T (tabfirst)
  12.232 / 12.301 / 12.237 s (4th-last 12.548 right after the warm clip). T clip sha 7af952b15179b38c (forward-first bytes).
  QUIET row: 1 clean clip of 7, load 7.7-10.5, clock 1256-1350 MHz at the end: the T rows ran at the higher load and are still
  0.15-0.17 s under N and level with O. So tabfirst is cheaper by about the prepare itself (0.154 s).
- Decision stands: land 03e000630779 now (the 32-row prepare is the path of every schedule that does not fit the tables, so it is
  part of either design); tabfirst as a follow-up with its own memory proof on serving's set.
- Push: from the land branch in this worktree; the worktree stays on the land branch until the push ends (ttp push works in the
  live worktree). Switch back to the task branch afterwards: `git switch ttp/t1916-set-up-dependence-fix-the-adaln-table-a-`.

## Run 7549, 16:35 PST 12-14: LANDED, task finished
- `ttp push` from the land branch landed 03e0006307791770c9ed5fbb8840a6245a6f4fcd on ltx-rt at 16:27:37 PST (no
  rebase; push marker tt-project/state/pushes/t1916-20261215-002518-3453182.json). The 16:26 PST update: push without
  waiting for task 1891; +0.11 s a clip accepted; tabfirst seconds go in the notes as the other arm, no second change.
- Serve line (line 1 of /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt) moved 16:28 PST to the landed commit;
  before it c1386094baad.
- Notes sent: `landed:`; `ROWS serve line:`; serving, thread 2b6c5549fcdfea25, filed as aea0d9783e2bfa0c;
  `ROWS set-up fix:` (8 cells with job and build, seconds of jobs 369 and 381); ltx-rt-mac telling f41bfe5cfda69205
  (before the push). Receipts o939 and o942 recorded.
- Open, as follow-ups in result.json: tabfirst (12.23-12.30 s against 12.40-12.42 s, same clip; needs an order and a
  memory proof on serving's set); review notes (b) comment at pipeline_minimax_h3.py:5396 and (c) TILE_SIZE against
  WRITE_SLOTS; the dit_fsdp weight gathers of the prepare are unmeasured.
- Nothing of this task runs on yyz2-d30u08 (last job 381 ended; box hours recorded).
