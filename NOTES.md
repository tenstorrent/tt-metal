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
