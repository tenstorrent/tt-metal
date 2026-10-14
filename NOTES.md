# t498 notes (LTX-2.5 Aug-17 Gemma-4 text encoder)

State at 2026-10-14 03:33 PDT (run 1858, split for context size):

## Done
- Code (branch ttp/t498-ltx-2-5-switch-to-the-aug-17-gemma-4-tex, base origin/ltx-rt f6547442b30):
  - 94825eb729e gemma4 encoder: key the weight cache on the text-encoder file (`sources=[text_encoder_path]`;
    before this, the new file with the same basename silently reused the stale cache).
  - df0b2742038 ltx25: loud warning on the stale encoder (size 26263860594 or chat_template len 18683),
    LTX25_TEXT_ENCODER_PATH env selects the file.
  - CPU tests: models/tt_dit/tests/encoders/gemma4/test_ltx25_text_encoder_cpu.py (3 pass).
- Deleted the project-made stale cache g15blx02 ~/fasth3/data/g15/dit-ltx25/gemma4-12b-with-proj-ltx-2.5-bf16
  (25 GB, built from the stale file by t158). ~/fasth3 footprint now ~54 GB.

## State at 2026-10-14 04:45 PDT (run 1872, after host reboot)
- Job 656 (arm old, try 1) failed in 2 s: `ImportError: _ttnncpp.so: cannot open shared object file` -- worktrees/t313 has no
  `build` symlink, so _ttnn.so's RUNPATH ($ORIGIN/../../build/lib) missed. Fix: run498.sh exports
  LD_LIBRARY_PATH=$B/build_Release/lib (CPU `import ttnn` verified). No C++ diff between f6547442b30 and t313 head.
- Job 672 (old.2) was queued before the reboot and survived it; chain498 relaunched (run 1872) adopts it, then arm new.
  Chain now allows 3 tries per arm.

## State at 2026-10-14 04:05 PDT (run 1861)
- blx01 download done: dl.rc 0, sha256 ef7243612fdae7a75cb4d5cee9433e81380675fb6c213bd98ae74a9cd16561d1 (matches), 26263858182 B.
- Copy to g15blx02 ~/fasth3/data/t498/text_encoders/ (rsync --bwlimit=100M, ionice both sides): run 1861 t498copy.
- A/B chain launched: `ttp detach chain498` (run 1861 chain498.rc/log), drivers in tt-project/t498/ (copies under
  tt-project/t498 in this branch). Chain re-checks sha on g15blx02 (t498/new.sha256), waits for fasth3-box-health
  g15blx02, then broker jobs: arm old (stale MLPerf encoder, default path) then arm new (LTX25_TEXT_ENCODER_PATH),
  -t 600 each, one rerun per arm. State: t498/chain498.state, log t498/chain498.log, marker t498/chain498.done.
- Video VAE in both arms: local 2.3 distilled-1.1 conv VAE (the 2.5 conv file is on no box now; t373 copy is gone).
- Old arm log must show the "STALE LTX-2.5 TEXT ENCODER" warning; new arm must not.

## Next (on wake)
1. `python3 tt-project/t498/cmp498.py` (from project root t498 dir): embedding PCC + timing lines. Stills: t498/out_*/ltx_av_fast_*_t3s.png.
2. If PCC well below 1 (expected: weights changed), judge stills; VBench 5 seeds only if in doubt.
3. Then steps 5-6 below.

## Older
## Running
- blx01 download (setsid, pid 598943 / curl 598947), 20.3 of 26.26 GB at 10:32 UTC:
  /var/tmp/fasth3/models/ltx-2.5-te-0817/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors(.part)
  On finish: sha256.txt, dl.log ends DONE, dl.rc = exit code. Expected sha ef7243612fdae7a75cb4d5cee9433e81380675fb6c213bd98ae74a9cd16561d1.
- ttp checks --detach (run 1858 checks.rc).

## Boxes (03:30 PDT)
- blx01 broker HELD (1/32 chip dropped), blx03 HELD (health-gate), g15blx02 HELD (eth/fabric fault), t496 job 632 queued there.

## Next
1. Verify dl.rc == 0 and sha256.txt matches.
2. Copy the file to g15blx02 ~/fasth3/data/t498/ (throttled: rsync --bwlimit=100M, ionice -c3 on blx01 side;
   needs /home >= 150 GB free, it has ~1.1 TB).
3. Job script per arm (one arm per job, -t 600, unmeasured), pattern tt-project/t496/run496.sh:
   TT_METAL_HOME=worktrees/t313 build, PYTHONPATH=$WT:$T313/ttnn:$T313/tools, own TT_METAL_CACHE under
   tt-project/t498/jit, TT_DIT_CACHE_DIR unset, LTX_VERSION=2.5 LTX25_DIFFVAE=0 SEED=10 RUN_VBENCH=0 RUN_CLIP=0,
   test models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py::test_pipeline_distilled[blackhole-bh_4x8sp1tp0_ring-True].
   Arm old: default (MLPerf stale file). Arm new: LTX25_TEXT_ENCODER_PATH=<copy>.
   Dump embeddings via a pytest plugin wrapping Gemma4TokenizerEncoderPair.encode (encoder_pair.py:401) -> torch.save.
   Lint with harness/templates/device-lint.sh g15blx02 ...; submit via chain_job (harness/templates/chain).
4. Compare embedding PCC, stills (ffmpeg -ss 3), timings; VBench 5 seeds only if in doubt.
5. If not worse: cherry-pick the 2 code commits onto origin/ltx-rt, standard e2e, ttp push --detach (ff-only).
6. Coordinator: recommend asking vtang to refresh the MLPerf LTX-2.5 snapshot (28dac7ac still has the stale encoder).

## State at 2026-10-14 09:36 PDT (run 1882, after 09:29 reboot)
- Job 656 (old.1) failed (missing lib path, fixed in run498.sh). Job 672 (old.2) still queued on g15blx02 broker.
- g15blx02 broker mid-recovery (fabric unverified, ledger change #53 open by trays).
- chain498 relaunched resumable (run 1882 chain498.rc/log); it adopts 672, then runs arm new.
- Next on wake: same as "Next (on wake)" above (cmp498.py, stills, then land).

## State at 2026-10-14 09:40 PDT (run 1883)
- Jobs 672 (old) and 771 (new) "completed" but the test SKIPPED: its skip gate checks the 2.3 checkpoint
  (default_ltx_checkpoint) even for LTX_VERSION=2.5, and run498.sh did not set LTX_CHECKPOINT. No A/B data.
- Fix: run498.sh exports LTX_CHECKPOINT=$LTX25_VIDEO_VAE (gate only; the 2.5 branch does not read it) and
  exits 6 unless pytest prints "1 passed". chain498 treats 6 as no-retry.
- Old state/log kept as t498/chain498.{state,log}.skip1. Chain relaunched (run 1883, resumable): old.1 = job 773, then new.
- Cold JIT (t498/jit empty) and no weight cache: first arm may hit 600 s; chain gives 3 tries per arm.
- Next on wake: cmp498.py with the python_env python (system python3 has no torch):
  /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t498/cmp498.py

## State at 2026-10-14 10:35 PDT (run 1885)
- Job 773 (old.1) killed (SIGKILL, exit 137) after 85 s during weight conversion (13/826 tensors), no timeout
  message; cause unknown (host rebooted ~10:28 PDT, dmesg lost). Broker post-job fabric check then UNHEALTHY (incident
  20261014T164712Z_unhealthy_773). Chain submitted old.2 = job 775 (still queued after reboot).
- Host rebooted ~10:28 PDT; chain498 lost. Relaunched resumable in run 1885; it waits on the g15blx02 broker
  recovery (trays outage, eth_frozen) and adopts job 775.
- Next on wake: same as before (cmp498.py, stills, then land).

## State at 2026-10-14 11:45 PDT (run 1891)
- Arm old try 2 (g15blx02 job 775) SIGKILLed (exit 137) after 11 s at "Starting devices in cluster" (17:39:32 UTC);
  log /var/log/tt-device-broker/2026-10-14_164559_775.log. Broker then reported "all 32 chips off the bus" (HELD degraded),
  and g15blx02 rebooted again at 18:37 UTC (11:37 PDT).
- That is the second drop in a row of the same config (old arm) on g15blx02 (773, 775). Charter: skip it there.
  Cancelled my queued try 3 (job 801). Disabled chain498 auto-resume (run 1885 chain498.resume.json renamed *.disabled-t498-skip).
- Waiting for blx03 or blx01 (back about 10-17): probe tt-project/t498/probe_box.sh.
- Next: run the A/B pair as ONE job on the ready box (memory decision: both arms in one job on blx01; on blx03 via
  harness/templates/blx03-runner/blx03-enqueue.sh). Encoder copy must be on that box: blx01 has it at /var/tmp/fasth3
  (downloaded there, sha ef724361...); blx03 needs a throttled copy to /var/tmp/fasth3. Then cmp498.py, stills, land.
