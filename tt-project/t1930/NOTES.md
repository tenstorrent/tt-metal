# t1930: capture-first start order, the 442 kernels compiled again (run 7599)

State at the 3rd compaction (2026-12-14 about 21:30 PST). No device job sent (0 of 3). Nothing written on the box.

## Done (read only: tree code on origin/ltx-rt, task 1926's and 1925's logs on yyz2-d30u08)

Kernels named (task 1926's logs, $T/t1926/out/warm-p3, p4, p5; T=/mnt/raid/smarton/fasth3-d30u08):
- 442 = 88 aa_snake_reader + 88 aa_snake_writer + 264 aa_snake_compute (88 hashes x 3 TRISC) + unpatchify_reader + unpatchify_writer.
  266 `<name>/<hash>` folders, the same in p3 and p4. All are tt_dit kernels run through ttnn.generic_op with a relative
  kernel_source (models/tt_dit/layers/audio_aa_snake.py, models/tt_dit/models/vae/minimax_h3/unpatchify_minimax_h3.py).
  Every standard ttnn kernel hits (4534 of 4976).
- Lazy order: 42 = 8 reader + 8 writer + 24 compute + the 2 unpatchify (the clip's one audio length), or 0.
- Capture-first touches 88 aa_snake programs (9 audio lengths of _warm_audio_decode / _capture_audio), lazy 8.
- Compile ms summed (parallel): p3 344089 (compute 251102, writer 46415, reader 45846, unpatchify 726); p4 342729.
  p4 wall: aa_snake compiles span about 243 s of the 390 s arm; lazy arm about 105 s.

Cause, proven part: not the start order. Tasks 1925 and 1926 alternated on the box with one kernel cache
($T/cache/jit), and each pass recompiled exactly the tt_dit kernels the other task's last pass had rewritten.
Timeline 12-14 PST (aa_snake binaries compiled): 19:00 t1926 first 215; 19:02 t1925 first 255; 19:08 t1926 440;
19:15 t1925 440; 19:22 t1926 440; 19:29 t1925 440; 19:36 t1926 440; 19:42 t1925 440; 19:49 t1926 firstd 440;
19:56 t1925 440; 20:02 t1926 lazy 40; 20:04 t1926 lazyd 0; 20:06 t1925 first ONLY 40; 20:11 t1926 lazy 40;
20:14 t1926 lazy 0; 20:32 t1925 lazy 40.
So one hash folder is valid for one task's job env and invalid for the other's.

How the cache keys (origin/ltx-rt):
- Folder: <TT_METAL_CACHE>/tt-metal-cache<build key>/kernels/<name>/<hash>/<target>/. Hash = KernelCompileHash
  (tt_metal/impl/program/kernel_compile_utils.cpp:23) over build key, hlk desc, Kernel::compute_hash()
  (tt_metal/impl/kernels/kernel.cpp:724 on): defines, args, kernel_src_.source_ (the caller's relative path string),
  opt levels, kernel include paths. Not in it: resolved absolute source path, TT_METAL_HOME / root, file content.
- Validity inside the folder (tt_metal/jit_build/build.cpp, depend.cpp): .build_state (hash over g++ path, cflags,
  defines, includes, lflags, linker script, srcs: absolute root paths in there) and <obj>.dephash (each dependency's
  absolute path + content hash). genfiles.cpp rewrites kernel_includes.hpp (#include "<resolved absolute kernel
  source>") in each process; it is a dependency.
- TT_METAL_LOG_KERNEL_COMPILE=1 is on by default in tt_dit (models/tt_dit/models/__init__.py:12): the logs already
  carry `compiled <kernel>/<hash>/ in N ms`. No logging overhead added, hashes unchanged.

Open part: which input differs between task 1925's and task 1926's jobs.
- Same in both: KP=$T/t1908/tree-c1386094baad (TT_METAL_KERNEL_PATH), build build-91b739f8f40b (job.log header of
  both), TT_METAL_CACHE, empty cwd folder (no models/ in it).
- Differ: tree W on PYTHONPATH (t1925/tree-1f1a3ed0714e, t1926/tree-c17e9ede81bb), cwd ($Q/cwd), HOME ($Q/home),
  maybe a 10th argument HB (TT_METAL_HOME) in task 1925's chain: the dephash task 1925 wrote at 19:56 lists its
  dependencies under build-a29b7b89691c, not build-91b739f8f40b.
- Sample folder: $T/cache/jit/tt-metal-cache13535927564808533182/kernels/aa_snake_reader/10532067925227708196/.

## Next step
1. Read build.cpp (warmed_elf_reusable, build_state / need_compile flow) to see why only the generic-op kernels miss.
2. Find task 1925's send line (its 10th argument); compare with task 1926's (9 arguments, HB = B).
3. If still open: one capture-first broker job (copy of task 1926's job + driver into tt-project/t1930/, about 390 s,
   -t 600, preemptable) with a before/after copy of .build_state, *.dephash, kernel_includes.hpp of two aa_snake
   folders into /mnt/raid/smarton/fasth3-d30u08/t1930 (change ledger entry first).
4. Notes `ROWS capture-first kernels:` and `ROWS capture-first kernels, times:`; result.json with cells
   kernels-named, miss-cause, fix-proposal; no_push.

## State at the 4th compaction (21:40 PST 12-14)

Ruled out as the differing input between task 1925's and task 1926's passes:
- `.build_state`: one hash per target type, the same for every kernel of a process; standard kernels hit, so it matches.
- TT_METAL_KERNEL_PATH: both jobs use `$T/t1908/tree-c1386094baad` (job1925.sh line 13, job1926.sh line 15).
- Kernel source and op python: byte-identical in tree 1f1a3ed0714e, tree c17e9ede81bb and the KP tree.
- Build folder: both job headers say build-91b739f8f40b; the dephash of both standard and tt_dit kernels names
  build-a29b7b89691c (not explained, but the same for both tasks).

What an entry's validity hangs on (build.cpp about 1040-1140): `state_changed || need_compile(obj)`;
`need_compile` = object missing or `!dependencies_up_to_date(out_dir, obj)` (the `.o.dephash`: each dependency's
absolute path + content hash). The aa_snake_reader `.o.dephash` (13992 bytes) lists 110 build headers, the kernel
source under the KP tree, and two files genfiles rewrites in every process: `../chlkc_descriptors.h` and
`../kernel_includes.hpp`.

Candidates left:
1. `chlkc_descriptors.h` differs between the two tasks' processes for the same hash folder (genfiles.cpp
   `generate_all_descriptors` 1279: takes the whole JitBuildOptions; the folder hash covers only hlk_desc fields +
   Kernel::compute_hash). job1925 always sets MINIMAX_H3_AUDIO_T_SHARD=0; the pipelines differ.
2. A dependency found through cwd or HOME (`$Q/cwd`, `$Q/home` differ per task).

Next step: read genfiles.cpp 1118-1135, 1253-1278 and depend.cpp `dependencies_up_to_date`
(`/dev/shm/.t1930-genfiles.cpp`, a temp copy to delete). If the read does not pin it: one capture-first broker job
with a before/after copy of `chlkc_descriptors.h`, `kernel_includes.hpp`, `ncrisc/*.dephash` of
`aa_snake_reader/10532067925227708196` into `/mnt/raid/smarton/fasth3-d30u08/t1930` (ledger entry first).
Device jobs so far: 0 of 3. Notes sent: one milestone. No ROWS notes yet, no result.json.

## State at the 6th compaction (2026-12-14 about 22:35 PST)

Cause found, read-only (no device job yet, 0 of 3 used):
- Task 1926's chain sends `job1926.sh` with 9 arguments: host libraries AND kernel root = `build-91b739f8f40b`.
  Task 1925's voice cells pass a 10th argument (`$A29`): kernel root = `build-a29b7b89691c`. Task 1917: `B=build-a29b7b89691c`.
  All three use one kernel cache, `$T/cache/jit/tt-metal-cache13535927564808533182/kernels`.
- The tt_dit custom kernels (aa_snake_reader/writer/compute, unpatchify_reader/writer) resolve their source
  through `TT_METAL_KERNEL_PATH` (`$T/t1908/tree-c1386094baad`), the same path under both roots, so both
  roots get the same `<kernel>/<hash>` folder. Standard kernels resolve through the root, so their folder
  hash differs by root (separate entries, no fight).
- `<target>/.build_state` differs by root. Entries with a dephash since 12-14 20:00 UTC:
  ncrisc: 3224 entries with 91b paths, all state 17361431144876735983; 433 with a29 paths, all 15528304103617559540.
  brisc: 2668 with 91b, all 7127861202665339424; 486 with a29, all 3686537736295729760.
  So a process of the other root reads `.build_state`, finds it not its own (`build_state_matches`, build.cpp:726),
  sets `state_changed` (build.cpp:1058) and compiles every object of that folder again, then writes its own state.
  `dependencies_up_to_date` (depend.cpp:239) has no path check and would pass.
- Timeline (12-14 PST) shows the alternation: 19:00 to 19:56 tasks 1926 and 1925 took turns, each compiling 440
  aa_snake objects; from 20:32 task 1925 ran alone on root a29: lazy 40, then first 0 (5001/5001 hits) at 20:34 and 20:44.
  So capture-first is not the cause: it only touches 88 aa_snake programs (9 audio lengths) where lazy touches 8.
- The 266 custom folders now hold a29-root objects (dephash 03:56-04:33 UTC 12-15, 0 lines with 91b).

Next steps:
1. Read build.cpp 690-725 (origin/ltx-rt): which input of `build_state_hash_` carries the root.
2. Optional confirming job: capture-first of `$T/t1926/tree-c17e9ede81bb` with kernel root a29 (10th arg), expect 0 compiled.
3. ROWS notes (two), clean-up of temp files, result.json.

Temp files outside the task folder (delete, list in hand-off): /dev/shm/.t1930-build.cpp, /dev/shm/.t1930-genfiles.cpp (blx04);
on the box /dev/shm/.t1930-l and $T/tmp/job/.t1930-h were written and removed in the same commands.

## Run 7599, after the 6th compaction: the mechanism, and the one device job

- Why the custom folders are shared: `Kernel::compute_hash` (kernel.cpp:919) hashes the caller-supplied source name, and
  `process_include_paths` (kernel.cpp:457-467, hashed at 932-940) adds the parent folder of the RESOLVED source file.
  A standard kernel resolves under the root (`<root>/ttnn/cpp/...`), so its folder hash differs by root. A tt_dit custom
  kernel resolves under TT_METAL_KERNEL_PATH, the same under every root, so its folder hash is the same.
- Why the entry is then invalid: `build_state_hash_` (build.cpp:698-721) hashes compiler path, cflags, defines,
  `includes_` (`-I<root>...`, build.cpp:529-542), lflags (`-L<root>/tt_metal/hw/toolchain/`, 592), linker script
  (`<root>...`, 646), srcs (`<root>+src`, 667). All carry the root. `build_key_` (548-563) does not.
- Warm capture-first on one root (task 1925's rows, kernel root a29, trees 704f0b9454e0 and c43101b15110):
  arm 230 s and 246 s with 5001/5001 hits; lazy 99-112 s. So task 1926's 390 s = about 240 s warm order + about 150 s recompile.
- Device job 1 of 3: sent 21:57 PST 12-14 (broker job 477) with `ttp detach t1930-kroot` (log and rc in the run folder 7599):
  `send.sh run yyz2-d30u08 1930 kroot-a29 570 ... -- bash $Q/bin/job1930.sh $T/t1926/tree-c17e9ede81bb c17e9ede81bb
  $T/build-91b739f8f40b first voice serving lx 0 0 $T/build-a29b7b89691c` (task 1926's tree and arm, kernel root a29).
  Before the send all 88 aa_snake_reader folders held state 15528304103617559540 (a29). Prediction: 0 compiled, arm about 240 s.
  Result on the box: $T/t1930/out/kroot-a29/job.log; rc in $T/t1930/rc/kroot-a29. Box load before: 29.8.
- Ledger entry #10741 for $T/t1930 (undo: rm -rf, ends in 6 days).
- Next: read the job's rows (`grep "=== arm\|JIT cache stats\|ends after" job.log`, count `compiled ` lines in the run log),
  `bin/fasth3-box-hours add` if send.sh did not book it, two ROWS notes, result.json.

## State at the 7th compaction (22:01 PST 12-14)

- Job 477 runs (sender `t1930-kroot`, pid 973573). At 22:00 PST its arm log had 241 lines and 0 `compiled ` lines
  (task 1926's arm had its first compile line inside the warm-up): the prediction holds so far.
- Next: read `$T/t1930/out/kroot-a29/job.log` (`=== arm`, `JIT cache stats`, `ends after`), count `compiled ` in
  `run-first-*.log`, check the box-hours row, send the two `ROWS capture-first kernels` notes, write result.json.
- Wake check if the sender is not done: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/7599/t1930-kroot.rc`.

## Job 477, the result (22:02 PST 12-14): the prediction held

- Broker job 477 on yyz2-d30u08: task 1926's tree c17e9ede81bb, arm `first`, split off, host libraries
  build-91b739f8f40b, kernel root build-a29b7b89691c. rc 0, 267 s (box-hours row booked by send.sh).
- 0 `compiled ` lines, `JIT cache stats first: 4976/4976 hits`. Arm 266 s. Picture sha cb3e5994dbb07653 and sound sha
  6de36759eb4e705f: the same as job 450 (the same clip).
- Side by side (seconds):
  | job | kernel root | compiled | arm | load | warm-up (load end to traces) | clip | rest | host load start/end |
  | 450 (task 1926 warm-p4) | 91b | 442 | 390 | 24.2 | 293.6 | 41.0 | 31.2 | 32.0 / 29.2 |
  | 477 (this task) | a29 | 0 | 266 | 23.9 | 154.9 | 53.6 | 33.6 | 29.8 / 31.4 |
- The recompile costs 139 s of warm-up (compile ms summed 344 s over parallel compilers). Residue: the clip part is
  12.6 s longer in job 477; over the voice capture-first arms on record it moves between 41 and 55 s with and without
  compiles (task 1926 warm-p5 55.1 with 442 compiled; task 1925's 0-compiled arms 49.2, 53.1, 55.2). Not explained here.
- Task 1925 paid the same from the other side: its mem15 passes p3 to p6 each compiled 442, warm-up end at 310-317 s;
  its 0-compiled voice arms end the warm-up at 148-187 s.
- After job 477 the folders hold the a29 state again (ncrisc 15528304103617559540): the next job with root 91b on this
  cache will compile the 442 again.
- Sent: the notes `ROWS capture-first kernels:` and `ROWS capture-first kernels, times:`. Left: result.json.
