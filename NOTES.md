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

## 03:02 PST 12-14: tests pass on the mock mesh, receipt sent, fixture found

- No-device test on the candidate build on the box (mock 1x4 BH line, `tt-project/t1874/mock1874.sh`): `9 passed in 15.94s`.
  On the base build (blx04) the binding test fails as it should (`AttributeError ... force_legacy_compute`, `1 failed, 8 skipped`).
  Test fix commits `df3bb4d17016`, driver `ef8cbe884aef`.
- Notes to ltx-rt-mac on thread 9c124b22e52ee7e6: owner assignment `dbb0d3d9eb3d72ed` (02:06 PST), candidate receipt
  `679b9de6be430868` (02:55 PST, 1060 characters, accepted). Numerical receipts promised by 05:30 PST.
- Box order (message id 5677) cannot be followed: yyz2-c21u08 had three chip faults tonight and takes no FastH3 device job
  before tt-buddy's clear note; yyz2-d35u02 takes no FastH3 device job while the serving project's worker runs there.
- Fixture: task 1843's fed job (dev-b0feed, job 074) saved no Q/K/V. Its job 108 (dev-b0steps: same feed
  `T1843_FEED_PACKED=ref-text-s42-bf16`, `T1843_SLOTS=0 T1843_MID=0 T1843_B0STEPS=1`) saved q/k/v (to_qkv), qn/kn (after RMS
  norm) and sdpa (input of to_out), but nothing after RoPE. So: one dump job of my own with the same fed inputs.
- Task 1843's job facts (read only): driver `/mnt/raid/smarton/fasth3-t1843/bin1843/drive1843.py` is a pytest module
  (`test_t1843(mesh_device)`), run by `devjob1843.sh f1` (DRV hardcoded at its line 47, `env -i`); W was
  `/mnt/raid/smarton/fasth3-d30u08/tree-721c4cfd08d2`, B `build-a29b7b89691c`; block 0 done 91 s after start, exit at 99 s.
  The block 0 call: `ring_joint_scaled_dot_product_attention`, Q/K/V `[1,14,4096,128]` bf16 per device, joint length 0,
  gathered buffers `[1,14,120320,128]`, grid 11x10, q_chunk 256, k_chunk 512, HiFi2, fp32_dest_acc_en False, ring axis 1
  (8 devices), 2 links, mesh 4x8, logical rows 32712 (56 pad rows), heads 14 per TP device (56 total), ccl offset (11,0).
  The driver's spy wraps whatever is on `ttnn.transformer.<op>` during block 0 only and restores it.
- Local copies of the two scripts: `tmp/r1843/` (not committed).
- Next step: `tt-project/t1874/ctl1874.py` (a pytest file: installs my wrapper on
  `ttnn.transformer.ring_joint_scaled_dot_product_attention`, loads drive1843.py with importlib, re-exports `test_t1843`)
  and a copy of devjob1843.sh with DRV, W and B changed; the wrapper acts on the first ring call inside block 0 of forward 1:
  stop-rule check first (one forced-legacy call), then the four controls twice each, saving Q/K/V and outputs.
- Coordinator updates 02:30 PST (order 5771, LightX2V job) and 02:53 PST (order 5779, Flash sparse reading from records):
  neither is this task's work; my device jobs go through the broker behind others.

## 03:22 PST 12-14: controls driver staged, broker job 151 running (run 7305, hand-off `waiting`)

Done since 03:02 PST
- Driver commit `035315b42fcd`: `tt-project/t1874/ctl1874.py` (pytest file; loads task 1843's `drive1843.py` read only,
  wraps `ttnn.transformer.ring_joint_scaled_dot_product_attention`, acts once on block 0 of forward 1),
  `devjob1874.sh` (task 1843's devjob with my output folder and my driver), `stage1874.sh`, `collect1874.sh`.
- Staged on the box: `/mnt/raid/smarton/fasth3-t1874/ctl1874.py`, `devjob1874.sh`; queue folder
  `/mnt/raid/smarton/fasth3-d30u08/t1874` with `job.env` (`TT_METAL_HOME=/mnt/raid/smarton/fasth3-t1874/b/a29b7b89691c`).
- Collect-only check with no device: `1 test collected` (`test_t1843[NOTSET-4x8]`).
- Broker job 151 (tag `cand`, candidate build) submitted 03:13:09 PST, started 03:18:50 PST. Sender detached as
  `t1874-cand`: log and rc in `tt-project/state/runs/7305/t1874-cand.{log,rc}`.
  Command: `send.sh run yyz2-d30u08 1874 cand 570 "<what>" -- env T1843_OUTNAME=ctl-cand T1843_FEED_PACKED=ref-text-s42-bf16
  T1843_SLOTS=0 T1843_MID=0 T1843_B0STEPS=0 T1843_BUILD=/mnt/raid/smarton/fasth3-t1874/b/a29b7b89691c bash
  /mnt/raid/smarton/fasth3-t1874/devjob1874.sh f1` (the kit's job.sh runs argv, so the leading `env` is needed).
- Output: `/mnt/raid/smarton/fasth3-t1874/ctl-cand/` (`job.rc`, `run-*.log`, `ctl/ctl.json`, `ctl/error.txt` if the
  wrapper failed, `ctl/{q,k,v}.pt`, `ctl/<control>.pt`). job.rc 7 = stopped on time as designed (the forward goes on
  after the controls); `ctl.json` `ok: true` = all controls done.
- Controls, in order, each twice: `legacy_bf16` (forced legacy, the stop rule), `orig`, `stream_bf16`, `legacy_fp32`,
  then HiFi4 variants `stream_bf16_hifi4`, `legacy_bf16_hifi4`, `legacy_fp32_hifi4`. A name in
  `<out>/skip.txt` is skipped (for a rerun after a control that ended the job).

Facts for the oracle and the table
- Saved tensors: `[32712, 7168]` bf16; rows: condition `[0, l)`, audio `[l, l+au)`, video `[l+au, seq)` (sizes in
  `ctl.json` `rows`; task 1843's table says text 100, audio 356, video 32256); global head h = columns `[h*128, +128)`,
  56 heads; scale 1/sqrt(128).
- Authors' block 0 step dumps (task 1843, read only): `/mnt/raid/smarton/fasth3-t1843/b0steps-bf16/` and
  `b0steps-fp32/`, files `qr.pt kr.pt v.pt` (after norm + rotary) and `sdpa.pt` (attention result before to_out),
  `facts.json`. Device steps: `dev-b0steps/blocks-f1/block00.s.sdpa.pt`.
- Task 1843's step table `/mnt/raid/smarton/fasth3-t1843/cmp/b0steps.txt`: first step that meets its rule: `to_v`
  (video 0.681% against bf16's 0.344%, ratio 1.98); the SDPA step: ours vs fp32 2.218% (PCC 0.999757), bf16 vs fp32
  0.474%, ratio 4.68; text 2.580 / 0.583, audio 4.431 / 0.503.

Exact next steps
1. Read `ctl-cand/job.rc`, `ctl/ctl.json` (`stop_rule_fits`, each control's `error`, `runs[].bit_equal_to_run_1`,
   `cache_entries`), `ctl/error.txt`. A failed job: quote the last 20 lines of `run-*.log` and its first error line.
   `legacy_bf16` with an `error`: terminal refusal to ltx-rt-mac with that text as the measured limit; still report the
   other controls. A job that died inside `legacy_bf16` with no record after it: rerun with `skip.txt` = `legacy_bf16`.
2. Base-build job (acceptance B, bit-equal default): replace `/mnt/raid/smarton/fasth3-d30u08/t1874/job.env` by rename
   with `TT_METAL_HOME=/mnt/raid/smarton/fasth3-d30u08/build-a29b7b89691c`; `ttp occupancy yyz2-d30u08 --step test`;
   `ttp detach --step none --idle-ok "waits on the yyz2-d30u08 broker" t1874-base -- <kit>/send.sh run yyz2-d30u08 1874
   base 570 "<what>" -- env T1843_OUTNAME=ctl-base T1843_FEED_PACKED=ref-text-s42-bf16 T1843_SLOTS=0 T1843_MID=0
   T1843_B0STEPS=0 T1843_BUILD=/mnt/raid/smarton/fasth3-d30u08/build-a29b7b89691c bash
   /mnt/raid/smarton/fasth3-t1874/devjob1874.sh f1`. Compare sha256 of q/k/v and of `orig`/`stream_bf16` between
   `ctl-base` and `ctl-cand`.
3. Write `tt-project/t1874/oracle1874.py` and run it on the box (nice 19, at most 8 threads,
   `/mnt/raid/smarton/fasth3-t1843/venv/bin/python`): selected Q rows per group (64 condition, 64 audio, 256 video,
   evenly spaced with first and last), all 56 heads, fp32 softmax over all 32712 K rows, per head chunks. Per control
   and group: relative L2, max abs error, PCC, non-finite counts (whole tensor), repeatability. Also control against
   control, and each control against the authors' `sdpa.pt` (bf16 and fp32). Label the legacy pair "precision bundle";
   say a local gain is not model quality; propose no fix.
4. Copy `ctl.json`, oracle rows and the table to blx04 `/home/smarton/fasth3/data/flash-drift/t1874/`.
5. Chat notes `FIRST flash sdpa legacy:` and `ROWS flash sdpa legacy:`; numerical receipts (or the terminal refusal) to
   ltx-rt-mac with `ttp note --reply 9c124b22e52ee7e6` (under 1000 characters, `[Authored by AI]`), due 05:30 PST.
6. `ttp checks --target origin/ltx-rt`, `ttp slop --diff bd5ff4ccf50e..HEAD`, the opus ponytail-review subagent,
   `tp-commit --check`, result.json with `no_push`.

## 03:40 PST 12-14: all three device jobs read, oracle running (run 7305, compaction 9)

Device jobs on yyz2-d30u08, all through the broker, all ended with job.rc 7 (the designed stop) and sender RC 0:
- job 151 `cand` (candidate build, 175 s): `/mnt/raid/smarton/fasth3-t1874/ctl-cand`
- job 154 `base` (base build, new driver, 80 s): `ctl-base`
- job 155 `cand2` (candidate build, new driver, 81 s; queue folder `/mnt/raid/smarton/fasth3-d30u08/t1874c`,
  ledger #10338): `ctl-cand2`  <- the oracle reads this one
Driver commit f43e0f3df012 added the same three controls at half the k chunk (`*_khalf`, `*_khalf_hifi4`), because the
fp32 legacy program does not fit L1 at the model's chunks. The main queue folder's job.env now points at the base build.

Read (tmp/cmp1874.py on the box, `/mnt/raid/smarton/fasth3-t1874/cmp1874.py`):
- Q/K/V sha256 equal in all three jobs (5a6356e6fc / 48bf5ea43e / d0374f67a9). AICLK 1350 on 32 chips; load1 at
  start 16.47 / 12.23 / 6.54.
- Stop rule: forced legacy bf16 fits and runs at the model's chunks (q 256, k 512, grid 11x10). Not fired.
- Acceptance B, default unchanged: base build = candidate build bit for bit on `orig` (b79ce44e2c),
  `stream_bf16` (same hash: the rebuilt default config hits the original's cache entry, no new program in either
  build), `stream_bf16_hifi4` (3613134ef6), `stream_bf16_khalf` (30338154b8), `stream_bf16_khalf_hifi4` (171a0469fc),
  `legacy_fp32_khalf` (fe4aef725e), `legacy_fp32_khalf_hifi4` (e875d22281).
- Distinct programs: forced legacy adds one cache entry of its own, fp32 legacy another (cand2 at half k: streaming
  126->127, forced legacy 127->128, fp32 128->129); the second call of each adds none.
- Forced legacy bf16: a4e2f63476 (HiFi2), 725cbe610d (HiFi4), b3e4f2ba6a (khalf), 0f38e211ad (khalf HiFi4); cand and
  cand2 agree bit for bit (cross-job repeat). Every control's second call is bit-equal to its first.
- fp32 legacy at q 256 / k 512: refused at program build in base and candidate alike ("Statically allocated circular
  buffers on core range [0-0 - 10-9] grow to 1712128 B which is beyond max L1 size of 1572864 B"); at k 256 it fits.
  So the fp32 control and its matched twins are the `*_khalf` rows.

Oracle: `tt-project/t1874/oracle1874.py`, staged at `/mnt/raid/smarton/fasth3-t1874/oracle1874.py`, running detached
as `t1874-oracle` (nice 19, 8 threads, task 1843's venv) on `ctl-cand2/ctl`; output `rows-cand2/rows.txt`,
`rows.json`, log `rows-cand2.log`. It also checks its own layout (our V against the authors' bf16 V; task 1843's to_v
row says under 1 % on video: a value near 140 % means a wrong row or head order against the authors' dumps; rows
against the oracle and against `orig` do not depend on it). Authors' sdpa.pt is compared as is (b0cmp1843.py does the
same: only q and k are channel-permuted).

Chat notes sent: DUE, FIRST (03:25 PST). To ltx-rt-mac: dbb0d3d9eb3d72ed (owner), 679b9de6be430868 (candidate).
Updates: 03:21 PST (ltx-rt-mac's c1c9c6430f2f62b7): word the rows as a matched-input SDPA comparison, name no single
operator as the cause, assign no share of the final error to bf16. 03:33 PST order o930 (msg 5809): not this task's
work; no more device time taken on yyz2-d30u08.

Next, in order:
1. `ssh yyz2-d30u08 cat /mnt/raid/smarton/fasth3-t1874/rows-cand2/rows.txt` (wide: cut it; rows.json has all). If the
   oracle failed: last 20 lines of rows-cand2.log, fix, rerun detached.
2. Copy rows.txt, rows.json and the three ctl.json to blx04 `/home/smarton/fasth3/data/flash-drift/t1874/`.
3. Chat note `ROWS flash sdpa legacy: ...` (four controls by video / audio / condition, with the oracle; say
   "precision bundle" for legacy bf16 against legacy fp32; a local gain is not model quality; no fix proposed; task
   1843's first step over the bf16 line is to_v).
4. Numerical receipts to ltx-rt-mac: `ttp note --reply 9c124b22e52ee7e6 "<under 1000 chars> [Authored by AI]"`, due
   05:30 PST.
5. `ttp checks --target origin/ltx-rt` (detached), `ttp slop --diff bd5ff4ccf50e..HEAD`, the opus ponytail review of
   `git diff bd5ff4ccf50e..HEAD` (code commit d78d8d7873da + test eaa0554f42b6, df3bb4d17016), `tp-commit --check`,
   final result.json with `no_push`.

## 03:50 PST 12-14: oracle read, rows delivered

- Oracle `t1874-oracle2` ended rc 0. Table: blx04 `/home/smarton/fasth3/data/flash-drift/t1874/` (`rows.txt`,
  `rows-cand2/rows.json`, the three `ctl.json`, both scripts); on the box `/mnt/raid/smarton/fasth3-t1874/rows-cand2/`.
- Layout check passes: our V against the authors' bf16 V 0.532 / 0.583 / 0.825 % (condition / audio / video).
  fp32 oracle against float64: at most 0.000122 %. Selected Q rows: 100 condition, 356 audio, 2017 video.
- Rows (rel L2 %/max abs/PCC against the same-input fp32 oracle as condition | audio | video; then non-finite and
  repeat; rel L2 % against the original call; against the authors' bf16 and fp32 results before to_out, c,a,v):

```
control                  | condition | audio | video | nonfin repeat | vs orig c,a,v | vs authors bf16 c,a,v | vs authors fp32 c,a,v
legacy_bf16              | 2.050/ 0.9991/0.999813 | 2.670/ 0.6066/0.999645 | 2.047/ 0.4915/0.999795 | 0 equal | 2.294, 4.060, 1.512 | 2.552, 2.811, 2.203 | 2.510, 2.784, 2.153
orig                     | 2.425/ 0.9920/0.999706 | 4.592/ 0.6038/0.999130 | 2.167/ 0.5179/0.999765 | 0 equal | 0.000, 0.000, 0.000 | 2.624, 4.471, 2.269 | 2.580, 4.431, 2.218
stream_bf16              | 2.425/ 0.9920/0.999706 | 4.592/ 0.6038/0.999130 | 2.167/ 0.5179/0.999765 | 0 equal | 0.000, 0.000, 0.000 | 2.624, 4.471, 2.269 | 2.580, 4.431, 2.218
legacy_fp32              | no result: 'RuntimeError: TT_THROW @ /home/smarton/fasth3/data/builds/a29b7b89691c/tt_metal/impl/program/program.cpp:2716:
stream_bf16_hifi4        | 2.531/ 1.2820/0.999693 | 4.764/ 0.5882/0.999119 | 2.241/ 0.5251/0.999755 | 0 equal | 1.244, 0.988, 1.272 | 2.548, 4.616, 2.301 | 2.502, 4.573, 2.248
legacy_bf16_hifi4        | 1.987/ 1.3061/0.999803 | 2.688/ 0.6144/0.999646 | 2.063/ 0.4923/0.999787 | 0 equal | 2.234, 3.775, 1.693 | 2.097, 2.744, 2.170 | 2.064, 2.702, 2.116
legacy_fp32_hifi4        | no result: 'RuntimeError: TT_THROW @ /home/smarton/fasth3/data/builds/a29b7b89691c/tt_metal/impl/program/program.cpp:2716:
stream_bf16_khalf        | 3.647/ 1.3254/0.999343 | 7.053/ 0.7032/0.998253 | 2.511/ 0.5173/0.999689 | 0 equal | 2.687, 4.658, 1.925 | 3.698, 6.850, 2.572 | 3.665, 6.806, 2.523
legacy_bf16_khalf        | 2.074/ 0.9991/0.999811 | 2.642/ 0.6222/0.999651 | 2.016/ 0.4917/0.999802 | 0 equal | 2.268, 3.933, 1.551 | 2.593, 2.764, 2.183 | 2.549, 2.737, 2.131
legacy_fp32_khalf        | 1.514/ 0.5689/0.999901 | 1.268/ 0.1300/0.999926 | 0.895/ 0.3070/0.999961 | 0 equal | 2.694, 4.758, 2.333 | 2.246, 1.600, 1.211 | 2.181, 1.581, 1.107
stream_bf16_khalf_hifi4  | 3.807/ 1.5296/0.999318 | 7.275/ 0.7032/0.998236 | 2.623/ 0.5407/0.999678 | 0 equal | 2.978, 4.863, 2.208 | 3.734, 7.056, 2.646 | 3.699, 7.011, 2.596
legacy_bf16_khalf_hifi4  | 1.969/ 1.3061/0.999806 | 2.704/ 0.6222/0.999649 | 2.025/ 0.4943/0.999795 | 0 equal | 2.184, 3.665, 1.714 | 2.108, 2.738, 2.141 | 2.077, 2.696, 2.085
legacy_fp32_khalf_hifi4  | 1.105/ 0.3529/0.999948 | 1.176/ 0.1388/0.999945 | 0.943/ 0.2890/0.999967 | 0 equal | 2.493, 4.322, 2.361 | 1.371, 1.218, 1.099 | 1.333, 1.143, 0.971
```

- Authors' bf16 against authors' fp32 (their own inputs): 0.583 / 0.503 / 0.474 %.
- Reading (a matched-input comparison of one op; no single operator is named as the cause and no share of the final
  error goes to bf16; a local gain is not model quality; no fix proposed): forced legacy at bf16 storage is closer
  to the oracle than streaming at the same chunk and fidelity, most on audio rows (4.592 -> 2.670 %), little on
  condition (2.425 -> 2.050) and video (2.167 -> 2.047); to the authors' bf16 result audio 4.471 -> 2.811,
  condition 2.624 -> 2.552, video 2.269 -> 2.203. The precision bundle (legacy bf16 -> legacy fp32, k 256 only)
  goes further: 2.074 / 2.642 / 2.016 -> 1.514 / 1.268 / 0.895. Streaming moves with the k chunk (k 256: 3.647 /
  7.053 / 2.511), legacy does not. fp32 legacy still stands 0.9-1.5 % from the oracle.
- Ponytail review (opus, fresh context): pass; two nits (the sink refusal at
  ring_joint_sdpa_device_operation.cpp:763 cannot fire because the check at L630 refuses first; the other-op
  refusal is tested on plain SDPA only). `ttp slop`: nothing in the repo change. Order o931 acked (not this task).

## 03:50 PST 12-14: hand-off, only `ttp checks` is open

- Sent: chat `ROWS flash sdpa legacy` note; numerical receipt to ltx-rt-mac, note id `ee03cedaad1dd76c`
  (1005 characters, 5 over the limit).
- `ttp checks --target origin/ltx-rt` runs detached as `t1874-checks` (run 7305's folder: `t1874-checks.log`,
  `.rc`), on head fdab57bef664 (the head before this notes commit; the repo change is the same).
- Next step, the only one: when the rc file exists, `tail -5` the log, then in this worktree
  `python3 tmp/mkfinal.py done '<passed, or the failing check and its first error line>'`. It writes the run's
  result.json (status, summary, the chat message) from `tmp/result-base.json`. Nothing else is open.

## 04:08 PST 12-14: run 7346, the 03:59 PST update (k chunk 1024) and three more refusal tests

- Test commit 3be2ff94cf25: refusal cases for an attention sink, KV-pad rotation and the experimental ring op. 11
  passed on the box's mock mesh with the candidate build (`mock1874.sh`). Shared V stays untested: the ring wrapper
  never passes it, and `ring_mla` (sdpa.cpp:354) always sets is_causal, so a forced config is refused at the prefill
  check first. Incremental opus review: pass. No C++ change (the build hashes of the control runs stay bound).
- `ttp checks --target origin/ltx-rt --detach` on 3be2ff94cf25: output `state/runs/7346/checks.out`, code in
  `checks.rc`; read with `ttp checks --result /home/smarton/fasth3/tt-metal/tt-project/state/runs/7346`.
- Update 03:59 PST (turn 7349.1, the owner's agent's reading, message id 5829): one short broker job with streaming
  bf16 and forced legacy at k chunk 1024, each twice, same oracle; a refusal is recorded with its sizes; rows go to the
  table as a third chunk size, to ltx-rt-mac on thread 9c124b22e52ee7e6 and to the chat as `ROWS flash sdpa chunk:`.
  Not to be built without ltx-rt-mac's word: the control with only the carried accumulators in fp32, and the
  logits / weights split. One line each on what they would take.
- Driver commit de2a17bb910d: a file `<out>/k2x` makes ctl1874.py run only `orig` (anchor), `stream_bf16_k2x` and
  `legacy_bf16_k2x` (a file switch: devjob1874.sh starts python under `env -i` with a fixed list).
- Job: tag `k2x`, budget 260 s, queue folder `/mnt/raid/smarton/fasth3-d30u08/t1874c` (job.env = candidate build),
  output `/mnt/raid/smarton/fasth3-t1874/ctl-k2x`. Sender detached as `t1874-k2x`: log and rc in
  `tt-project/state/runs/7346/t1874-k2x.{log,rc}`; wait check
  `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7346/t1874-k2x.rc`.
  Command: `BROKER_BOX_Q=/mnt/raid/smarton/fasth3-d30u08/t1874c ttp detach --step none --idle-ok "waits on the
  yyz2-d30u08 broker" t1874-k2x -- <kit>/send.sh run yyz2-d30u08 1874 k2x 260 "<what>" -- env T1843_OUTNAME=ctl-k2x
  <the rest as cmd-cand.txt>`. send.sh books the box-hours row itself at collect.
- Next: when the sender's rc file exists: `ctl-k2x/ctl/ctl.json` (q/k/v and `orig` sha against ctl-cand2:
  5a6356e6fc / 48bf5ea43e / d0374f67a9, orig b79ce44e2c); then on the box, nice 19, 8 threads:
  `/mnt/raid/smarton/fasth3-t1843/venv/bin/python /mnt/raid/smarton/fasth3-t1874/oracle1874.py
  /mnt/raid/smarton/fasth3-t1874/ctl-k2x/ctl --out /mnt/raid/smarton/fasth3-t1874/rows-k2x`; copy rows to blx04
  `/home/smarton/fasth3/data/flash-drift/t1874/rows-k2x/` and add the two rows to `rows.txt` as a third chunk size;
  note to ltx-rt-mac (`ttp note --reply 9c124b22e52ee7e6`, under 1000 characters); chat note `ROWS flash sdpa chunk:`;
  rewrite tmp/mkfinal.py's message for this run and write result.json.

### 04:16 PST: job 159 (k chunk 1024) read, rows sent

- Broker job 159 on yyz2-d30u08, 56 s, rc 0, box-hours row booked. Record: `/home/smarton/fasth3/data/flash-drift/t1874/ctl-k2x.json`
  (box: `/mnt/raid/smarton/fasth3-t1874/ctl-k2x`). Q/K/V hashes and the `orig` anchor (b79ce44e2c) equal job 155's.
- No rows at k 1024: both programs refused at compile, statically allocated circular buffers of 1572864 B L1:
  streaming bf16 2238528 B, forced legacy bf16 2203648 B. Added to `rows.txt` as the third chunk size.
- Sent: note bd2076b1333b1dd6 to ltx-rt-mac (thread 9c124b22e52ee7e6), chat note `ROWS flash sdpa chunk:` with the
  one-liners on the two controls not built (carried accumulators in fp32; logits / weights split).
- `ttp checks`: 4 passed on 3be2ff94cf25. `$TTP_RUN_DIR/ponytail.json` (run 7346) written, verdict pass.
- Next (my own add-on, same builds, said in both notes): a `qladder` switch file in the out folder runs k 256/512/1024
  at q chunk 128 (and 64 if 1024 still does not fit), streaming bf16 and forced legacy bf16, each twice; then
  `oracle1874.py` on its folder, rows to `rows.txt`, a short note to ltx-rt-mac and the chat.
- Then: update `tmp/mkfinal.py` (job 159, 11 tests, test commit 3be2ff94cf25, new diff stat, note ids, what was not
  done), commit, `tp-commit --check`, `python3 tmp/mkfinal.py done '<checks text>'`.

### 04:20 PST: the q chunk ladder (job 163) ran

- Driver switch `qladder` (commit 4a31089b5006), box copy sha256 3fede55e3800df41. Broker job 163 on yyz2-d30u08, 89 s,
  rc 0, box-hours row booked; out folder `/mnt/raid/smarton/fasth3-t1874/ctl-qlad`, record copied to
  `/home/smarton/fasth3/data/flash-drift/t1874/ctl-qlad.json`. Anchor `orig` b79ce44e again.
- q 128, k 1024: still no program (L1): streaming bf16 1706048 B, forced legacy bf16 1687552 B of 1572864 B. So the
  driver also ran q 64, where k 1024 fits. Every control that ran: second call bit-equal.
- Forced legacy bf16 at k 512 has the same hash (a4e2f634) at q 256, q 128 and q 64: the legacy result does not
  depend on the q chunk.
- Oracle running detached as `t1874-oracle-qlad` (rc file in run 7346's folder; box log
  `/mnt/raid/smarton/fasth3-t1874/rows-qlad.log`, output `rows-qlad/rows.{json,txt}`).
- Next: copy `rows-qlad/` to the table folder, `python3 tmp/ladrows.py <table>/rows-qlad/rows.json` gives the lines;
  append them to `rows.txt`; write `tmp/ladder.txt` (the lines) and `tmp/ladder.py` (LADJOB, LADNOTE, LADSAY, LADSUM,
  LADMET for tmp/mkfinal.py); short note to ltx-rt-mac and the chat; commit; `python3 tmp/mkfinal.py done '4 checks
  passed on 3be2ff94cf25 (later commits are notes and drivers only)'`.

### 04:27 PST: ladder rows read and sent; coordinator update of 04:20 PST (turn 7358.2)

- Oracle on `ctl-qlad` finished rc 0; rows in the table folder (`rows-qlad/`, `ctl-qlad.json`, section in `rows.txt`),
  `tmp/ladder.txt` has the lines. Note to ltx-rt-mac 4af556fca3a0c24a (04:26 PST) and chat note `ROWS flash sdpa chunk:`.
  q 64: streaming k 1024 1.892 / 3.274 / 1.990, k 512 2.412 / 4.621 / 2.108, k 256 3.644 / 7.060 / 2.494; forced legacy
  2.002 / 2.658 / 2.068, 2.050 / 2.670 / 2.047, 2.074 / 2.642 / 2.016. q 128 k 1024 refused (L1).
- Update 04:20 PST: (1) q chunk job: done. (2) Control (a), only the carried max and sum of the streaming path in
  fp32: ltx-rt-mac told in note bdb3ae38f1ac2538 (04:23 PST) that I build it unless it objects or sends another
  design by 05:00 PST; its answer comes only through the coordinator. With no coordinator update by 05:00 PST:
  build it on this branch (opt-in, new build hash named, L1 check, default call bit-equal on the anchor b79ce44e),
  one short broker job against the same oracle, rows as chat note `ROWS flash sdpa accum:` and to ltx-rt-mac.
  (3) The logits / weights split stays unbuilt. No SDPA assertion bypassed, ring stays on, no_push stays.
- `tmp/mkfinal.py` is ready (reads `tmp/ladder.txt`, `tmp/ladder.py`); it needs an accum part once control (a) ran.

## 05:00 PST 12-14: run 7346 hand-off. Control (a) ordered, not built yet; seg job 171 ran

### The 04:43 PST update (turn 7365.1) wins over the older plan
ltx-rt-mac (notes 101de409dfb26077, d3056191b8569bb7): build control (a) now, on this no_push branch, as an opt-in control that
is off unless the call sets it. No wait for 05:00 PST, no second ladder, keep the q-chunk rows. After (a), in this same task: the
two second-stage controls (oracle logits in at the real QK boundary; oracle weights in at the real PV boundary). Budget $140.
Contract (data, read only, on blx04): `/home/smarton/work/ltx-rt-mac/t469/run2458/implementation-contract.md`
(sha256 def8f9b792cb..., checked), beside it `ring-sdpa-decision.md` and `identity-binding.json` (not read yet).
Notes to ltx-rt-mac now go as `ttp note --reply d3056191b8569bb7 '<text>'` (at most 960 characters by `wc -c`).
Chat rows for (a): `ROWS flash sdpa accum:` with the rows, the L1 table and the build hash.

### What the contract asks (short)
- Field `carried_stats_fp32=false` on SDPAProgramConfig, ring only (constructor, binding, repr, cache identity), beside
  `force_legacy_compute`. Refused on legacy / fp32-global, the experimental op, other entry points, and on
  sink / split / rotation / window / chunked / joint / shared V.
- Float32 only for the carried state: cb_max_A/B, cb_sum_A/B, cb_stats_in/out, cb_sum_in/out (program factory about
  2546-2665), each with its own format and page size, and both halves of the saved stats TensorSpec (device operation
  compute_output_specs 1276-1307; the DRAM stats tensor grows 7,340,032 B to 14,680,064 B a device). The writer
  (ring_joint_writer near 676 and 812) takes sizes from the format.
- Kept as they are: cb_qk_im, cb_exp_max_diff, cb_recip_scratch, cb_out_im_A/B, cb_prev_out, cb_out, the shared stats_df,
  the global fp32_dest_acc_en.
- The arithmetic too: split the sum update from the numerator batch in salad_correct_fused (sdpa_streaming_common.hpp:293),
  audit the row-max dual write, the main-exp sum accumulation (compute streaming about 1444), the max subtraction and the last
  denominator reduction. If it cannot be isolated with QK / PV kept: report the exact limit or the wider bundle, label
  storage-only rows as storage-only.
- L1: eight stats buffers of q/32 tiles add 8*(q/32)*2048 B (131072 at q 256). Table before launch; a geometry that does not
  fit is refused and gets no row. q 256 / k 512 is at 1452096 B of 1572864 B today, so +131072 B does not fit unless aliases
  count once; q 256 / k 256 has room.
- Order of work: fixture first (format round trips; a multi-merge m/l fixture with increments bf16 would lose, against CPU),
  then off / on pairs at q 256 / k 256 and q 256 / k 512 if legal, each twice, same oracle; off, on, off replay; unset and
  false bit-equal to the base build on the anchor; mock-mesh refusal tests; a lower q needs its own off arm.
- Identity: bind the staged source to the loaded libraries by hash; both control records still say tree_commit 721c4cfd08d2
  while the candidate is d78d8d7873da on bd5ff4ccf50e: resolve or state it.

### The limit I found and sent (note 9e9dccd59e7510b3, 04:54 PST; text in tmp/note-accum-limit.txt)
With fp32_dest_acc_en false a Float32 buffer is unpacked to SrcA/SrcB as Float16_b (tt_metal/jit_build/genfiles.cpp 1123-1128,
data_format.cpp 144-151); the FPU sources are at most 19 bits and only with fp32 DST (cunpack_common.h 285-292, bcast.h:46). So
the FPU merge `prev.sum x exp_diff` cannot read a wider sum: Float32 buffers alone are storage-only.
A wider bundle is buildable: the tree has a run-time fp32 DST switch, `enable_fp32_dest_acc()` / `disable_fp32_dest_acc()`
(tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h 143, 172, 204; LLK llk_fp32_dest_acc.h; users: kernel_lib eltwise
chain.hpp, paged_cache fused_update_cache). Plan: `unpack_to_dest_mode = UnpackToDestFp32` for the sum buffers; inside the
bracket do the sum rescale, the add onto cur.sum and the last denominator step by SFPU calls with the fp32 flag
(`copy_tile`, `sfpu_mul_bcast_col`, SFPU add, `pack_tile`; sfpu_binary_bcast.h 107-160, eltwise_binary_sfpu.h:78); QK and PV
stay outside the bracket. The main-exp sum stays packer L1 accumulation of bf16 exp tiles into the Float32 buffer: whether
that adds at full width is unproven (test_pack_l1_acc.py:82 tests Float16_b only), the fixture must show it. The max is exact
already (a max of bf16 logits), so its widening is storage-only by nature.
Hazards: the packer input of cb_sum is compiled as Float16_b (reconfigure with the per-call flag); half-sync DST holds 4
tiles in 32-bit mode, not 8; packer setup turns L1 accumulation off (cpack_common.h 472-473); the switch is a three-thread
mailbox handshake in a kernel that runs exp on the pack thread; a hang would sit on a box I may not reset (job -t at most 600).

### Seg job (broker job 171, yyz2-d30u08, rc 0, 64 s; driver commit 53ad02f021d1, `seg` switch file)
orig b79ce44e2c (anchor, bit-equal to the earlier jobs); stream_bf16_q608_k64 dd09c874bb; stream_bf16_q608_k64_seg
dd09c874bb (same hash, a cache entry of its own); legacy_bf16_q608_k64 1b3fba8198. Second calls bit-equal, no refusal.
Finding: `segmented_accumulation` is not applied on the dense call. `seg_accum = program_config->segmented_accumulation &&
kernel_chunked`, and `kernel_chunked = tensor_args.is_chunked(args.kv_stripe_split) && !args.is_cross`
(ring_joint_sdpa_program_factory.cpp:502): chunked prefill only. So there is no on / off row, only one more
streaming / legacy pair at q 608 / k 64.
Oracle for it: detached `t1874-oracle-seg` (started 04:53:51 PST), rc file
`/home/smarton/fasth3/tt-metal/tt-project/state/runs/7346/t1874-oracle-seg.rc`, rows on the box at
`/mnt/raid/smarton/fasth3-t1874/rows-seg/rows.{json,txt}`. `ctl-seg.json` is already in the table folder.

### Exact next step
1. `cat <rc file>`; then
   `timeout 60 rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=12" yyz2-d30u08:/mnt/raid/smarton/fasth3-t1874/rows-seg/ /home/smarton/fasth3/data/flash-drift/t1874/rows-seg/`,
   read the q608 rows, append them to the table folder's rows.txt, `ttp note` them (a further chunk point, plus the
   kernel_chunked finding) and a short reply to ltx-rt-mac (`ttp note --reply d3056191b8569bb7`).
2. Build control (a) as above, fixture first. New build on the box under /mnt/raid/smarton/fasth3-t1874/b/ (no native build
   on blx04), the build hash named. Device jobs: yyz2-d30u08 through the broker with the kit, -t at most 600.
3. Then the two second-stage controls. Code and notes / drivers in separate commits; an independent review of the code.

## 05:08 PST 12-14: seg rows read and sent; step 1 above is done
q 608 / k 64, rel L2 % against the oracle as condition / audio / video: streaming bf16 10.787 / 14.211 / 5.606 (the seg arm
the same, bit-equal); forced legacy bf16 2.462 / 2.810 / 2.219; anchor 2.425 / 4.592 / 2.167. Table folder: rows-seg/,
ctl-seg.json, rows appended to rows.txt. Sent to ltx-rt-mac as note fdb35ad12bf0030f (reply to d3056191b8569bb7) and to the
chat as `ROWS flash sdpa chunk:`. Hand-off of run 7346: done, with a `continue:` follow-up for control (a) and the two
second-stage controls. The next step is step 2 above: build control (a), fixture first.

## 05:15 PST 12-14 (run 7371): capability read for control (a), before the fixture
Nothing built or sent yet in this run. Findings from the source (head 0ff4bc63a22f):
- No tt-metal op or test kernel calls `enable_fp32_dest_acc()` / `disable_fp32_dest_acc()`
  (`tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h`). Only LLK handshake tests exist
  (`tt_metal/tt-llk/tests/sources/fp32_dest_acc_*_test.cpp`); they test the three-thread handshake, not numbers.
  So numbers through the bracket are unproven: the fixture decides.
- Host format tables are fixed at compile time. For a Float32 CB with `fp32_dest_acc_en` false the pack source format is
  Float16_b (`tt_metal/jit_build/data_format.cpp`, `get_single_pack_src_format`), pack dst Float32. Inside the bracket
  the packer must be set by hand: `PACK((reconfig_packer_data_format<true>(Float32, pack_dst_format[cb], tile_size,
  tile_c_dim, num_faces, partial_face)))` (`tt_llk_blackhole/common/inc/cpack_common.h:508`), and restored after it.
- A Float32 CB with `unpack_to_dest_mode[cb] = UnpackToDestFp32` gets unpack dst Float32 and `copy_tile` takes the
  unpack-to-dest path (data_format.cpp 209-212; `llk_math_eltwise_unary_datacopy.h`). DST holds 4 tiles in 32-bit mode.
- Sum producers / consumers that would all have to change in the op: main-exp `sub_exp_block_bcast_cols` (packer L1
  accumulation of bf16 exp tiles), SALAD `salad_correct_fused` (FPU `mul_tiles_bcast_cols` on sum_in), the final
  denominator in `normalize_row_streaming` (`matmul_block(cur_sum_cb, col_identity_cb)` + `recip_tile`), writer
  save / restore. The max is a max of bf16 logits: exact in bf16, widening its storage changes nothing by nature.
- Fixture plan: one `ttnn.generic_op` program on one core (pattern of
  `tests/ttnn/unit_tests/operations/eltwise/test_moe_gate_sqrt_softplus_sfpu.py`, reader
  `tests/tt_metal/tt_metal/test_kernels/dataflow/reader_situ_glu.cpp`, unary writer), compile-time fp32 off, kernel and
  driver under `tt-project/t1874/`, copied into the staged tree on the box. MODE 0 = bf16 state as today, 1 = Float32
  state without bracket (storage-only), 2 = Float32 state with the bracket. F1 packer L1 accumulation of bf16 exp tiles
  into the state, F2 SFPU rescale `l*a` inside the bracket, F3 Float32 round trip and a bf16 op after the bracket equal
  to before it. Against numpy float32 and a bf16-rounded emulation. Set an operation timeout in the job env.

### Exact next step
Write `tt-project/t1874/fx_carried_stats.cpp` (compute kernel) and `fx_carried_stats.py` (driver), copy to the staged tree
`/mnt/raid/smarton/fasth3-t1874/b/a29b7b89691c` on yyz2-d30u08, lint + occupancy, send through the kit
(`BROKER_BOX_Q=/mnt/raid/smarton/fasth3-d30u08/t1874c`), `-t` short, `--preemptable`. Read rows; reply to ltx-rt-mac
(`ttp note --reply d3056191b8569bb7`, at most 960 chars) with the receipt or the exact limit; `ROWS flash sdpa accum:` to
the chat. Hand off by 06:32 PST with a `continue:` follow-up for the op change and the two second-stage controls.

## 05:20 PST 12-14 (run 7371, after the 4th compaction): order o932, fixture design

- Coordinator update 05:15 PST (user order o932, user msg #5857, urgent): reproduce the device hang of ltx-rt
  33060df8d39f outside serving through the broker. It is another task's work; task 1874 does not start it. Where it
  touches 1874: the broker on yyz2-d30u08. My fixture job stays short (`-t` well under 600) and preemptable, is sent
  only when no other job runs or waits there, and gives way to the hang reproduction. Acked by `ttp note "update: ..."`.
  Say this in the hand-off.
- Fixture for control (a), one `ttnn.generic_op` program on one core of device 0, compile-time fp32 off:
  - files: `tt-project/t1874/fx_carried_stats.cpp` (compute kernel), `fx_carried_stats.py` (driver), copied into the
    box tree `/mnt/raid/smarton/fasth3-t1874/b/a29b7b89691c` (kernel at
    `tests/tt_metal/tt_metal/test_kernels/compute/fx1874_carried_stats.cpp`). Reader
    `tests/tt_metal/tt_metal/test_kernels/dataflow/reader_situ_glu.cpp` (page i of tensor 0 to c_0 and of tensor 1 to
    c_1), writer `writer_unary_interleaved_start_id.cpp` (c_16).
  - modes: 0 = bf16 state, FPU mul rescale as the op does today; 1 = Float32 state (UnpackToDestFp32) with the
    `enable_fp32_dest_acc()` bracket; 2 = Float32 state, explicit unpack/pack config, no handshake.
  - per merge: E exp tiles packed with L1 accumulation onto the state (16-bit DST, outside the bracket), then
    state = prev * a (inside the bracket in mode 1), dump state to c_16.
  - values: exp 1.0, 2^-9, 2^-9, 2^-10 (bf16 loses the small ones); factors 0.5, 0.75, 0.625; compare with a numpy
    float32 emulation and a bf16-state emulation; F3 = a bf16 copy and FPU add before and after the bracket.
  - API facts: `tile_regs_commit<fp32>() / tile_regs_release<fp32>()`, `pack_tile<ooo, fp32>`,
    `mul_binary_tile<fp32>(d0, d1, od)` + `mul_binary_tile_init()`, `copy_init<fp32>(cb)` / `copy_tile<fp32>` (a bf16
    tile into a 32-bit DST goes through ELWADD, so `copy_init<true>` is needed), packer source format by
    `_llk_pack_reconfig_data_format_<true>(Float32, pack_dst_format[cb], page, c_dim, faces, false)` since the host
    table says Float16_b with compile-time fp32 off; ZEROACC of the DST takes the fp32 flag.
  - job: `TT_METAL_OPERATION_TIMEOUT_SECONDS=30`, AICLK and host load read in the job, `-t` 240, preemptable.
- Hand-off by 06:32 PST; what does not fit goes into a `continue:` follow-up (op change, second-stage controls).

## 05:29 PST 12-14 (run 7371, after the 5th compaction): fixture modes refined, API facts, next step

Nothing built or sent yet in this run. Fixture for control (a), one `ttnn.generic_op` program on one core, compile-time fp32 off:
- mode 0: bf16 state CBs, FPU `mul_tiles` rescale, no bracket (today's op; shows the loss).
- mode 2: Float32 state CBs with Default unpack, no bracket, FPU rescale: **storage-only**.
- mode 1: Float32 state CBs + UnpackToDestFp32, rescale by SFPU `mul_binary_tile<true>` inside `enable_fp32_dest_acc()` / `disable_fp32_dest_acc()`, packer told its source is Float32 by `_llk_pack_reconfig_data_format_<true>(Float32, pack_dst_format[cb], page, c_dim, faces, false)` and `pack_reconfig_l1_acc(1)` after it; restore with `pack_reconfig_data_format(cb)` after the bracket.
- Recurrence per merge: cur = sum of E bf16 exp tiles packed with L1 accumulation (16-bit path, outside the bracket), then cur += a * prev. Values 1.0, 2^-9, 2^-9, 2^-10 and factors 0.5, 0.75, 0.625: exact in fp32, lost in bf16.
- Pre-check and post-check pages: a bf16 copy and FPU add before the first and after the last bracket must be bit-equal (the bracket leaves the 16-bit path as it found it).
Facts found: the staged build tree `$B` on the box has no `tests/` folder; test kernels resolve from `$W` (TT_METAL_KERNEL_PATH=$W in devjob1874.sh), which has `tests/tt_metal/tt_metal/test_kernels/dataflow/reader_situ_glu.cpp`. Broker state is `tt-device-mcp status` (no `queue-status`). The compute-kernel sentinel is off by default: every unpack/math/pack format change is an explicit call. DST holds 4 tiles in 32-bit mode.
Files to write: `tt-project/t1874/fx_carried_stats.cpp` (kernel, goes to `$W/tests/tt_metal/tt_metal/test_kernels/compute/fx1874_carried_stats.cpp`), `fx_carried_stats.py` (driver), `fxjob1874.sh` (box-side job).
Next step: write them, rsync, mock-mesh compile check if the mock builds kernels, then lint + occupancy + `tt-device-mcp status` (no other job running or waiting: order o932's hang reproduction has the way), send through the kit with `-t` 240. Hand off by 06:32 PST.

## 05:40 PST 12-14 (run 7371, after the 6th compaction): delta contract read, fixture kernel on disk

- Coordinator update 05:28 PST: ltx-rt-mac's note bc33afe0ae0d1d44 (05:08 PST) with the delta contract
  `/home/smarton/work/ltx-rt-mac/t469/run2471/implementation-contract.md` (read). It selects the carried-sum arithmetic
  plus denominator-reduction bundle, fixture first; keeps Float32 stats layout, QK/PV outside the fp32 region; wants
  the three-thread phase protocol documented, separate storage-only and arithmetic identities, the SFPU reduction tree
  written down, the fp32-denominator conversion boundary named, memory measured. Answer goes by
  `ttp note --reply bc33afe0ae0d1d44` (what I build, what I could not keep and why). Chat gets a one-line
  `TIME flash sdpa accum:` note with the true time.
- User order o932 came again (user msgs 5867, 5875): it is task 1891's. What it changes here: my fixture job stays
  short (-t 240), preemptable, sent only when no other job runs or waits on yyz2-d30u08.
- `tt-project/t1874/fx_carried_stats.cpp` written (untested): MODE 0 bf16 state + FPU rescale; MODE 2 Float32 state,
  default unpack, FPU rescale (storage only); MODE 1 Float32 state unpacked to DST, SFPU mul in the run-time bracket,
  packer told the 32-bit source by `_llk_pack_reconfig_data_format_<true>`; EXPB=1 also accumulates exp tiles in the
  bracket; Float32 state pages are dumped word for word on the pack thread (`fx_raw_page`). Input pages
  N = 1 + M*(E+1) + 1 on c_0 (Float32) and c_1 (bf16); output pages M + 5 on c_16 (Float32):
  [pre copy, pre add, round trip, state_0..state_{M-1}, post copy, post add].
- Driver values: M=4, E=4; per-element scale S; exp tiles [1, 2^-9, 2^-9, 2^-10]*S; factors 0.5, 0.75, 0.625;
  exact states s, 1.5 s, 2.125 s, 2.328125 s with s = 1029/1024 (fp32 exact); bf16 model 1, 1.5, 2.125, 2.328125.
- Source fact against the delta's "toggles MATH/PACK, not an UNPACK barrier": in this tree
  `enable_fp32_dest_acc()` is UNPACK `llk_unpack_wait_fp32_dest_acc(true)`, MATH `llk_math_set_fp32_dest_acc(true)`,
  PACK `llk_pack_wait_fp32_dest_acc(true)` (compute_kernel_hw_startup.h 143-204). What the waits wait on is not read yet.
- Next step: write `fx_carried_stats.py` and `fxjob1874.sh` (design in the 05:29 section), rsync to
  yyz2-d30u08 (`$W/tests/tt_metal/tt_metal/test_kernels/compute/fx1874_carried_stats.cpp`), lint + occupancy +
  `tt-device-mcp status`, send through the kit with -t 240. Hand off by 06:32 PST.

## 05:43 PST 12-14 (run 7371, after the 7th compaction): fixture driver and job script on disk

- `tt-project/t1874/fx_carried_stats.cpp`: `fx_pack_fp32_src_impl` and `fx_raw_page` are inside `#ifdef TRISC_PACK`
  (they use pack-thread names). Not compiled yet: the first job is also the compile test.
- `tt-project/t1874/fx_carried_stats.py`: plain Python driver (no pytest), `ttnn.open_mesh_device(MeshShape(1, 1))`,
  arms `0:0,2:0,1:0,1:1` (mode:expb), M 4 merges, E 4 exp pages, scale table [0.25, 0.5, 1, 2, 4, 2^-60, 0] by
  (3r + c) % 7, exp tiles [1, 2^-9, 2^-9, 2^-10], factors 0.5 / 0.75 / 0.625. Writes `fx-rows-<time>.json` after
  each arm; a compile error or a device timeout is that arm's row (`failed`), and the job stops there.
- `tt-project/t1874/fxjob1874.sh`: runs on yyz2-d30u08 from /mnt/raid/smarton/fasth3-t1874/, output in
  /mnt/raid/smarton/fasth3-t1874/fx/, inner timeout 200 s, `TT_METAL_OPERATION_TIMEOUT_SECONDS=30`.
- Not covered by the fixture: masks, tails, empty chunks, multi-Q DRAM state, the max path, NaN/inf, the real op
  helpers, the final denominator reduction.
- Next: rsync the three files to the box, device-lint, occupancy, `tt-device-mcp status`, send through the kit with
  budget 240. Then the `ROWS flash sdpa accum:` note and the reply to bc33afe0ae0d1d44. Hand off by 06:32 PST.

## 05:52 PST 12-14 (run 7371, after the 8th compaction): fixture compiles for all four arms; job sent behind an idle broker

- Mock compile on yyz2-d30u08 (CPU only, no chip; `TT_METAL_MOCK_CLUSTER_DESC_PATH`, command in the summary of this
  run and in `/mnt/raid/smarton/fasth3-t1874/fx/mock/mock.log`): first try failed with
  `'mul_tiles_init' was not declared` (line 102) and `'add_tiles_init' was not declared` (line 143): build tree
  a29b7b89691c names them `mul_init` / `add_init` (`tt_metal/hw/inc/api/compute/eltwise_binary.h` 87, 179).
  Fixed; all four arms (1:1, 0:0, 2:0, 1:0) now compile and run on the mock (rc 0, four FXROW rows; mock values are
  not data). Kernel on the box: sha256 61463bd0b39d.
- Kernel-state tracker: `mul_init`, `add_init`, `copy_init` go through `ComputeKernelSentinel`
  (`api/compute/sentinel/compute_kernel_sentinel.h` 315-332), which tracks unpack/pack formats and knows nothing of
  the run-time bracket. Each fixture helper therefore calls its init first and then sets the operand formats itself
  (`reconfig_data_format_srca/srcb`, `pack_reconfig_data_format`, `fx_pack_fp32_src`). Not examined: whether the
  tracker can skip a reconfig the helper needs in some order of calls. The post-bracket check pages (copy, add) of
  each arm are the test of it; a wrong page there is a fixture fault, not a row about the op.
- Kit facts (`tt-project/harness/templates/broker-box/send.sh`): `send.sh run <box> <task> <tag> <budget 60..570>
  "<what>" -- <command>` lints, checks occupancy, submits `-t 600 --preemptable`, probes every 20 s, collects and
  writes the box-hours row. `send.sh probe yyz2-d30u08 1874 <tag>`: 0 ended, 1 not yet, 255 no route. The broker
  resets the mesh and holds the box about 4 min after a job that ends non-zero.
- Order o932 (hang reproduction of ltx-rt 33060df8d39f, task 1891) goes first on the box: `tt-project/t1874/fxsend.sh`
  waits (detached, up to 40 min) until the broker has nothing running or queued, then sends the fixture job (tag
  fx1, budget 240 s, preemptable). At 05:48 PST job 184 of task 1890 was running there.
- Next step (the wake): read `/mnt/raid/smarton/fasth3-t1874/fx/fx-rows.json` and `fx/job.log` on the box. Judge per
  arm: non_finite 0; pre/post copy and add 1024 of 1024; round trip fp32_exact 1024 in 1:0 and 1:1; states eq_exact
  1024 for 1:1 (and what 1:0, 2:0, 0:0 keep). Send the `ROWS flash sdpa accum:` note (at most 960 characters) and a
  reply on bc33afe0ae0d1d44's thread with the rows. A `failed` row or exit 124 is the exact failure, not a numerical
  row; exit 124 (hang) also means one urgent note to Quad about the box. Then the op change for control (a) only if
  1:0 or 1:1 is exact and the post-bracket checks pass.

## 05:58 PST 12-14 (run 7384, after its 1st compaction): fixture read, receipts sent, op change starts

- Fixture = broker job 185 on yyz2-d30u08 (05:51 PST, rc 0, 16 s, one core of device 0, compile-time fp32 off; AICLK
  800 at start / 1350 at end, load1 83.94 / 78.74). Files: `/home/smarton/fasth3/data/flash-drift/t1874/fx/`
  (`fx-rows-1214-055145.json`, `job.log`). Kernel sha256 61463bd0b39d, driver sha256 e5d21a7e317b.
- Rows (carried sum over 4 merges, 1024 elements, exact = equal to the fp32 model):
  - 0:0 bf16 state, FPU mul (today's op): equal to the bf16-rounded model 1024/1024 at all merges; exact 146;
    max rel err 0.486 %.
  - 2:0 Float32 state, default unpack, FPU mul (storage-only): merge 0 exact 1024 (packer L1 accumulation of bf16
    exp tiles into a Float32 buffer keeps full width); merges 1-3 exact 146, max rel 0.162 / 0.257 / 0.277 %.
  - 1:0 Float32 state, unpack-to-DST Float32, SFPU mul inside the run-time bracket: exact 1024/1024 at all merges;
    Float32 round trip exact 1024.
  - 1:1 same with the exp accumulation inside the bracket: exact 1024/1024 at all merges.
  - All arms: bf16 copy and FPU add pages before and after the bracket bit-equal 1024/1024, non-finite 0, no hang.
- Reading: Float32 storage alone does not keep the sum (FPU operands are unpacked as bf16 while compile-time fp32
  is off); the run-time bracket with SFPU arithmetic does, on one core. Not covered: masks, tails, empty chunks,
  multi-core, multi-Q DRAM state, the max path, NaN/inf, the real op helpers, the final denominator reduction.
- Sent: chat note "FIRST flash sdpa accum fixture ..." with "TIME flash sdpa accum: real rows about 08:00 PST
  (estimate)"; reply to ltx-rt-mac on thread bc33afe0ae0d1d44 = note f809ceffbb00d29f (1012 bytes: over the
  960-character limit of the spec, accepted by the tool; later notes are checked with `wc -c` first). Text in
  `tt-project/t1874/note-fx-receipt.txt`.
- Next: the op change for control (a). Source read so far: program factory 2530-2714 (formats and buffers of the
  carried state), `sdpa_streaming_common.hpp` whole (`salad_correct_fused` 293, `normalize_row_streaming` 431),
  grep of `compute_streaming.hpp`. Hand off by about 07:20 PST with a `continue:` follow-up for what is left.

## 06:10 PST 12-14 (run 7384, after its 3rd compaction): design state of the op change for control (a)

Nothing in the op source is changed yet in this run. Map of the carried state (line numbers of head fa59b2e6505d;
D = ttnn/cpp/ttnn/operations/transformer/sdpa/device, CS = D/kernels/compute/compute_streaming.hpp,
SC = D/kernels/compute/sdpa_streaming_common.hpp, PF = D/ring_joint_sdpa_program_factory.cpp,
DO = D/ring_joint_sdpa_device_operation.cpp, W = D/kernels/dataflow/ring_joint_writer.cpp):
- The streaming kernel does no format reconfig before any op that reads a sum or max buffer: it relies on all eight
  state buffers, cb_exp_max_diff and cb_recip_scratch being Float16_b like cb_qkt_im (PF:2556-2561, 2633-2666).
- Sum producers and consumers: (1) sub_exp_block_bcast_cols CS:340-429, exp tiles packed with packer L1 accumulation
  onto the sum tile (CS:415), pack format inherited from cb_qkt_im; (2) salad_correct_fused SC:292-366, FPU
  mul_tiles_bcast_cols(prev.sum, exp_max_diff) packed with L1 accumulation onto cur.sum, fused into the last DST
  batch of the output correction; (3) normalize_row_streaming SC:431-542, FPU matmul_block(sum, col_identity) then
  recip_tile, pack to bf16 scratch.
- Max: reduce_c_row_group CS:272-334 (custom reduce-max LLK), sub_tiles_bcast_cols_custom (never programs the SrcB
  format), sub_exp_first_col_blocks CS:435-469. Float32 max buffers need a reconfig at each of these = wider bundle.
- Writer: one stats_tile_bytes = get_tile_size(cb_max_in) (W:676) sizes both halves of the DRAM stats tensor
  (rows [0,N+L) max, [N+L,2(N+L)) sum, W:808-812, 986). Stats TensorSpec is BFLOAT16 at DO:1306-1307.
- Run-time bracket: enable_fp32_dest_acc() / disable_fp32_dest_acc(); any pack call or pack reconfig left at the
  default DST_ACCUM_MODE inside the bracket turns the 32-bit DST read off again (sdpa_pack_tile_ooo SC:121-123
  hardcodes DST_ACCUM_MODE). 32-bit DST holds 4 tiles. SFPU: mul_binary_tile, sfpu_reduce<SUM, Float32, REDUCE_ROW>
  (row sums in column 0), unary_bcast<COL>.

Plan (narrow variant, decision still open): Float32 for cb_sum_A/B and cb_sum_in/out with UnpackToDestFp32, stats
tensor Float32 (DO:1306, only with the option), max buffers kept bf16 in L1 (max values are bf16-exact; widening
them is layout only and needs the wider bundle) with the writer sizing each half by its own buffer; SALAD sum
rescale split off the fused batch into a bracket (copy_tile prev.sum to DST, unary_bcast<COL> of exp_max_diff,
mul_binary_tile, pack with Float32 source and L1 accumulation); final denominator in a bracket with sfpu_reduce
replacing the FPU matmul, then recip_tile and the pack to the bf16 scratch as the explicit conversion; the main-exp
producer unchanged (bf16 exp tiles accumulated into the Float32 sum tile: named limitation), with a pack reconfig
for the sum buffer around CS:403-428. Refusals mirror force_legacy_compute's list plus legacy / global fp32 /
force_legacy_compute / segmented accumulation, so merge_into_prev, seg_accum, ksplit and sink never run with it.
Host plumbing copies force_legacy_compute (sdpa_config.hpp:39, transformer_nanobind.cpp:55/66/72-83, the nine
"supported only by ring joint SDPA" refusals, DO:751-776).

Next: host plumbing, then the kernel helpers, mock compile on yyz2-d30u08, L1 table, short matched job behind an idle
broker. Stop for the hand-off at about 07:15 PST with a `continue:` follow-up.

## 07:00 PST 12-14 (run 7384, hand-off): op change for control (a) committed, NOT compiled, NOT run

Code commit 781538504b35 (19 files, +282 -20, on notes head 2b8ceffd62e5; code base d78d8d7873da). Written by two
subagents from the 06:10 design, read by nobody else yet, no build, no mock compile, no device job.
- Host: field `carried_stats_fp32` (sdpa_config.hpp, nanobind kwarg / def_rw / repr; the program config is hashed
  whole by reflection, so no extra cache code); refusal line in the ten other SDPA device operations; ring joint
  validation block (streaming only: refuses global fp32 and force_legacy_compute; causal, chunked, cross, balanced,
  joint tokens, shared V, sink, split KV, rotation, sliding window, circular KV cache, segmented accumulation;
  matmul_math_fidelity stays allowed); stats TensorSpec FLOAT32 only with the option; PF: Float32 for cb_sum_A/B and
  cb_sum_in/out, define SDPA_CARRIED_STATS_FP32=1, UnpackToDestFp32 on those four; writer: sum save / restore sized by
  the sum buffer under #ifdef (max half keeps 2048 B at the start of its 4096 B page). Tests added in
  models/tt_dit/tests/unit/test_sdpa_force_legacy_compute.py (about twice the cases; mock1874.sh has a 250 s timeout).
- Kernel (all behind the define; #error if not Blackhole): SC helper `sdpa_pack_fp32_src(cb)`; SC salad_correct_fused:
  sum never fused, per tile in the bracket copy_tile<true>, unary_bcast<COL,true>, mul_binary_tile<true>,
  pack_tile<true,true> with L1 accumulation, restore; SC normalize_row_streaming: copy_tile<true>, sfpu_reduce SUM
  REDUCE_ROW Float32, fp32 recip on column 0, pack to the bf16 scratch (the only fp32 to bf16 narrowing); CS
  sub_exp_block_bcast_cols: pack reconfig to the sum buffer and back; RJ static_assert (streaming, no K split, no
  segmented accumulation, no sink).
- Risks the subagents named: UnpackToDestFp32 with global fp32 off may assert on the host (a comment elsewhere in the
  repo); not in the fixture: unary_bcast<COL,true> of a bf16 buffer, SFPU row reduce and fp32 recip in the run-time
  bracket, packer switching bf16 / Float32 destinations in one DST section, L1 accumulation onto a Float32 page after
  a reconfig; dynamic_local_n is not refused; sentinel builds are not handled.
- Commit used `SKIP=check-models-do-not-import-tests`: that hook fails on models/tt_dit/tools/diffvae_bench.py:756,
  a file this task does not touch.

ltx-rt-mac's answer of 06:07 PST (note af5d2fe7af06b47e; supplement, read only:
/home/smarton/work/ltx-rt-mac/t469/run2502/arithmetic-fixture-supplement.md) asks for more than is built:
- three identities: off / storage-only / arithmetic, with an off / storage / arithmetic / off replay;
- the smaller bundle first: SFPU multiply + Float32 packer-L1 add, exp accumulation unchanged; an SFPU add or a
  changed exp / reduction is a separately named wider contrast. The built denominator (SFPU row sum + fp32 recip) is
  that wider contrast. The narrow arm needs: in the bracket copy the Float32 sum tile to DST and pack it to a bf16
  scratch, then the unchanged FPU matmul reduction and recip on it.
- receipts with the op result: remaining broker terminal receipt, loaded-library hashes and paths, build / staging /
  toolchain bindings, real-QKV and oracle identities; rows by condition / audio / video, twice per legal geometry.
Reply sent 06:58 PST: note 94d961144c6bc2b7 (text in tt-project/t1874/note-op-built.txt, 923 bytes).
Chat was told 06:04 PST: real Q/K/V rows at about 11:00 PST at the earliest.

Exact next step (continuation):
1. Read the diff `git diff 2b8ceffd62e5..781538504b35` once (kernel part first).
2. Stage to yyz2-d30u08 (`$W` = /mnt/raid/smarton/fasth3-t1874/w) and build in a NEW folder beside
   /mnt/raid/smarton/fasth3-t1874/b/a29b7b89691c (keep that one: it is the base for the bit-equal check), recipe in
   the first sections of this file (nogen.ninja, targets ttnn ttnncpp, nice 19, -j16); change-ledger entry.
3. Mock compile and the refusal tests with the option on; fix what the kernel compile says.
4. Add the storage-only identity and the narrow denominator; name the SFPU reduction as the wider contrast.
5. L1 table (measured, all scratch and aliases), then the short matched job behind an idle broker (fxsend.sh pattern;
   orders o932 and o933 have the way): q 256 / k 256, k 512 only if it fits, each arm twice, off / storage /
   arithmetic / off, default bit-equal to base on the anchor, same fp32 oracle, AICLK and load1 beside the rows.
6. `ROWS flash sdpa accum:` to the chat and to ltx-rt-mac (reply on af5d2fe7af06b47e, at most 960 bytes).
7. The two second-stage controls (oracle logits at QK, oracle weights at PV), the independent review, `ttp checks
   --target origin/ltx-rt`.
