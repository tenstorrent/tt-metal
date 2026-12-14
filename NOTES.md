# Task 1874: Flash drift diagnostic, ring SDPA force_legacy_compute (no landing)

Branch `ttp/t1874-flash-drift-diagnostic-design-by-ltx-rt-`, base bd5ff4ccf50e (ltx-rt tip).
Design: ltx-rt-mac note 9c124b22e52ee7e6. `no_push`: nothing goes to ltx-rt, no PR.

## Done
- Code: commit d78d8d7873da (15 files, +85/-11). `SDPAProgramConfig.force_legacy_compute` + binding;
  one rule `ring_joint_streaming_compute(args)` used by validation and the program factory; legality
  block in ring joint validation; one refusal line in the 10 other ops that take SDPAProgramConfig.
  NOT compiled yet: the box build is the compile check.
- Notes sent: owner assignment to ltx-rt-mac 02:06 PST (id dbb0d3d9eb3d72ed); chat
  "DUE flash sdpa legacy: candidate built by 03:45 PST, four controls with the oracle by 05:30 PST".
- Drift update answered by note (the 4 experimental/ files each hold one refusal line, per design point 3).
- Ledger #10307 (yyz2-d30u08): folders /mnt/raid/smarton/fasth3-t1874 and /mnt/raid/smarton/fasth3-d30u08/t1874,
  ends 2026-12-21.

## Box (yyz2-d30u08)
- My tree: /mnt/raid/smarton/fasth3-t1874/b/a29b7b89691c (copy of the lane's build-a29b7b89691c,
  the base build of bd5ff4ccf50e: only a firmware kernel differs).
- Finding: the lane's build copy holds no objects (no CMakeFiles/, _deps/, tt_metal/, ttnn/ under
  build_Release, no .ninja_log). File times are kept. So the objects (1.15 GB) are copied from
  blx04 /home/smarton/fasth3/data/builds/a29b7b89691c/build_Release by rsync -az: detached job
  `objs1874` (run 7305; rc file state/runs/7305/objs1874.rc).
- Build: ninja files name the blx04 path /home/smarton/fasth3/data/builds/a29b7b89691c, so the build runs
  inside `unshare -Urm /mnt/raid/smarton/fasth3-t1874/ns1874.sh <cmd>` (private mount namespace: tmpfs on
  /home/smarton, bind of my tree at the blx04 path; source: tt-project/t1874/ns1874.sh).
  Steps: (1) `ninja -C build_Release -n | tail` must say "no work to do" before my files go in;
  (2) copy the 15 changed files (git diff --name-only bd5ff4ccf50e d78d8d7873da) into the tree;
  (3) `nohup unshare -Urm ./ns1874.sh bash -c 'nice -n 19 ninja -C build_Release -j16 && nice -n 19 cmake --install build_Release ...' > build.log`
  then touch BUILD-DONE; (4) sha256 of build_Release/lib/_ttnn.so, _ttnncpp.so = build hash.
- Task 1843's data (read only): /mnt/raid/smarton/fasth3-t1843 (bin1843/, dev-b0feed, dev-b0in, cmp/).
- Broker kit: tt-project/harness/templates/broker-box/send.sh run yyz2-d30u08 1874 <tag> <s<=570> <what> -- <cmd>;
  job.env staged in /mnt/raid/smarton/fasth3-d30u08/t1874; device-lint.sh yyz2-d30u08 and
  `ttp occupancy yyz2-d30u08 --step test` before each send.

## Next
1. When objs1874 ends: dry run, copy changes, build (above). Fix compile errors.
2. No-device unit test (binding + refusals); run it on the base build too (must fail there).
3. Fixture: Q/K/V after RMS norm and RoPE of block 0 from task 1843 job 074 if saved, else one dump job.
4. Device, stop rule first: one forced-legacy call at dense Flash's shape. Then the four controls twice,
   program-cache entry counts, refusals, AICLK + load in each job.
5. CPU oracle (chunked fp32, selected Q rows, nice 19, 8 threads), table under
   /home/smarton/fasth3/data/flash-drift/t1874/, notes FIRST / ROWS and receipts to ltx-rt-mac
   (`ttp note --reply 9c124b22e52ee7e6`, <= 1000 chars, PST time, `[Authored by AI]`).
6. ttp checks --target origin/ltx-rt, ttp slop, ponytail review (opus), result.json with no_push.

Box-order reason line: yyz2-c21u08 had three chip faults tonight and takes no FastH3 device job before
tt-buddy's clear note; yyz2-d35u02 takes no FastH3 device job while the serving project's worker runs there.

## 02:45 PST 12-14: build route that works on the box (run 7305)

- The lane's build copy on yyz2-d30u08 is runtime-only. Done: objects copied (job objs1874, rc 0), then the
  3,049 sources and headers the build graph reads (tt-project/t1874/need1874.py makes the list from the
  deps log and the manifest; 75 MB), all with blx04's file times.
- ninja's own regenerate step fails on the box (GLOB mismatch, then CPM wants to fetch): use a manifest copy,
  `build_Release/nogen.ninja` (cp -p build.ninja) and build only the targets `ttnn ttnncpp` with it. On the
  unchanged base that dry run listed 74 steps (version header, hw libs, capnp stub), not a full rebuild.
- 02:37 PST: the 15 changed files copied in; build started on the box inside `unshare -Urm ./ns1874.sh`,
  nice 19, 16 jobs: log `/mnt/raid/smarton/fasth3-t1874/build.log`, done marker `BUILD-DONE` (`RC <code>`).
- After it: the new libs are `build_Release/ttnn/_ttnn.so` and `_ttnncpp.so`; copy them over
  `build_Release/lib/_ttnn.so`, `build_Release/lib/_ttnncpp.so` and `ttnn/ttnn/_ttnn.so` in my tree
  (base sizes 24689616 and 88763880), sha256 them: that is the build hash.
- Test `models/tt_dit/tests/unit/test_sdpa_force_legacy_compute.py` (commit eaa0554f42b6; committed with
  SKIP=check-models-do-not-import-tests, a hook that fails on models/tt_dit/tools/diffvae_bench.py:756, not mine):
  on the base build (blx04, /home/smarton/fasth3/data/builds/a29b7b89691c) `1 failed, 8 skipped`,
  AttributeError: 'SDPAProgramConfig' object has no attribute 'force_legacy_compute' (self_check).
  The 8 mock-mesh tests have not run yet: they need the candidate build and
  `TT_METAL_MOCK_CLUSTER_DESC_PATH` (descriptors on blx04 in
  /home/smarton/fasth3/data/builds/a29b7b89691c/tt_metal/third_party/umd/tests/cluster_descriptor_examples/,
  e.g. blackhole_galaxy.yaml; copy one to the box folder). Run them on the box, CPU only, nice 19.
- Order 5771 (the LightX2V forward-1 device job) is not this task's; my device jobs go behind it.

## 02:50 PST 12-14: candidate build done on the box (RC 0)

- `BUILD-DONE` holds `RC 0`; `build.log` 85 steps, no FAILED. New libs copied over `build_Release/lib/_ttnn.so`,
  `build_Release/lib/_ttnncpp.so` and `ttnn/ttnn/_ttnn.so` in `/mnt/raid/smarton/fasth3-t1874/b/a29b7b89691c`.
- Build hash (sha256): candidate `_ttnn.so` aaa5ab25666e2219276841cd74f63912879219d52c627c350c2697288d52f4b9,
  `_ttnncpp.so` 524bef648d5f12a3542eccc7b891ca92f7ddc2af88ad668c6ccf825b7d827c04. Base (lane build-a29b7b89691c):
  `_ttnn.so` 89cf6c9936df549a06b32b6103e618ffb6e164afe3f762e0ceacda546c2528ae, `_ttnncpp.so` cfa142c53decac7a4f88...
- The build had rewritten 9 firmware objects under `runtime/hw/lib` (noc.o, substitutes.o, tdma_xmov.o per arch).
  I put the base build's `runtime/hw` back (rsync from the lane build): `diff -rq runtime` against the base is now
  empty, so candidate and base differ only in the two host libs.
- Lane job.env is one line: `TT_METAL_HOME=<build tree>`. Jobs use the lane venv Python (see job1843.sh).
- Next: fix of the causal match string in the test (done, uncommitted until the mock run), mock tests on the box,
  receipts note to ltx-rt-mac, fixture check in task 1843's dumps, device jobs through the broker kit.
