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
