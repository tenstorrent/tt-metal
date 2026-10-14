# t496 notes (run 1850, 2026-10-14 03:10-03:40 PDT)

## State
- origin/ltx-rt = f6547442b30 (unchanged since 10-08; #313 pushed it 10-10).
- origin/ttp/t48-ltx25-integrated = 1c5a2127400 = origin/ltx-rt + 17 commits, a clean fast-forward (0 behind).
- Branch ttp/t496-... fast-forwarded to 1c5a2127400 (code). Notes commits sit on top: push the CODE sha, not HEAD.
- ttp/ltx-rt-next (local 7af2b738b14, origin 49ffb24aa8b) = ltx-rt + 3 #313 notes commits, checked out in
  worktrees/t313. Updating origin ttp/ltx-rt-next to the new code head is not a fast-forward (needs force): do not.
  Push the code sha straight to ltx-rt instead: `git push origin 1c5a2127400:refs/heads/ltx-rt` (plain FF).
- Build: tmp/t496/build.sh detached as t496-build; log state/runs/1850/t496-build.log, rc .../t496-build.rc.

## Inventory: t48 commits not on origin/ltx-rt (oldest first)
| commit | task | review | class (evidence) | default |
|---|---|---|---|---|
| 63e54d98036 ltx25: load 2.5 conv VAE split file | #337 | #346 pass | LTX-2.5 only; 2.3 path untouched | on (2.5) |
| 09a77e41d58 conv3d depth-to-space in writer (VAE upsample) | #336 | NONE | bit-identical (g15blx02 job 995, md5 5 seeds) | on |
| 98dd8fa26d3 conv3d residual in epilogue | #339 | #341 pass | bit-identical (blx01 job 390, md5 5 seeds) | on |
| ba3636df5ee conv3d residual test exact | #345 | #353 pass | test only | - |
| 8bf9dfab414, 301f66f27ee, 24043bae1ba, 20b40f459a9 conv_out unpatchify fusion | #362 | #364 pass | bit-identical | on |
| d2c3d298f96 fused YUV output path default | #365 | NONE | bit-identical (blx01 job 477, md5 5 seeds) | on |
| dad2d7a90cc T_out_block 2 for 4 layers | #363 | #367 pass | bit-identical (same reduction order) | on |
| 90ed8257bac sweep-list entry | #370 | #371 pass | test only | - |
| ad29a34c459 VAE tail timing spans | #373 | NONE | timing only | under TT_DIT_STAGE_TIMING |
| 5cf825b01ea defer yuv host assembly (fused path) | #373 | NONE | bit-identical (mp4 md5, jobs 538/581) | on |
| 7f7497e0de2 yuv assembly on export worker, LTX_AUDIO_OVERLAP on | #373 | NONE | bit-identical (mp4 md5) | on |
| 4d68c9f6903, aa2846bd191 conv3d sweep entries + watchdog | #376 | #379 pass | test only | - |
| 1c5a2127400 conv3d TT_FATAL on CB-ring overrun blockings | #380 | #382 pass | guard only | on |

Unreviewed: 09a77e41d58 (#336), d2c3d298f96 (#365), ad29a34c459 5cf825b01ea 7f7497e0de2 (#373). All have device
md5-identical evidence. Every later reviewed commit sits on 09a77e41d58, so dropping it means non-trivial rebases.
Plan: get them reviewed (follow-up review task, or an independent subagent review in the next run), then push the
whole range as a fast-forward (keeps t48 == ltx-rt, see mechanism below).

Other streams (not yet inventoried in detail): #296 classification (ltx-rt already has those gains per #313 GAINS.md);
FastH3 Turbo branches (#421 9e681130b89, ttp/fasth3-hyperflow #284, t477/t479/t482 worktrees): memory #450 says Turbo
never lands on t48; check each for review + whether it touches LTX default paths before listing 'not pushed, needs X'.
Known non-neutral, stay default-off: LTX_QUANT=all_bf8_lofi (#444), precomputed AdaLN (#407/#421), SLA/VSA (#453/#479: leave out).

## Device smoke test plan (g15blx02 broker, one job)
- Weights (read-only, project precedent #305): HF_HOME=/home/sulphur/hf HF_HUB_OFFLINE=1,
  LTX_CHECKPOINT=/home/sulphur/hf/hub/models--Lightricks--LTX-2.3/snapshots/76730e634e70a28f4e8d51f5e29c08e40e2d8e74/ltx-2.3-22b-distilled-1.1.safetensors
  GEMMA_PATH=/home/sulphur/hf/hub/models--google--gemma-3-12b-it-qat-q4_0-unquantized/snapshots/68f7ee4fbd59087436ada77ed2d62f373fdd4482
  (g15blx02 has no HF login; smarton's cache has only the upscaler.)
- Script pattern: tt-project/t305/run305.sh (setsid pytest group, -k 4x8sp1tp0nl2_ring_is_fsdp0, RUN_VBENCH=0 RUN_CLIP=0,
  TT_DIT_CACHE_DIR unset, TT_METAL_CACHE in a t496 dir, LTX_OUT_DIR). Drive with chainlib chain_job, CHAIN_SSH empty.
  Lint with templates/device-lint.sh g15blx02. -t: #313 job 356 took 276 s on blx01 -> -t 420.
- Quality: #313's videos are on blx01 (down). Reference: #313 job 356 (f6547442b30, default prompt, seed 10) mp4 md5
  starts df83c3e0 (gen0 == gen1). All 17 commits claim bit-identity, so the same md5 is the pass; else compare frames
  against tmp/t313 stills in worktrees/t313/tmp/t313/vis and judge.
- CPU checks: the list in worktrees/t313/tmp/t313/cpu_tests.txt plus test_rgb_to_yuv_patch_input.py /
  test_yuv_d2h_timing.py only if they have no mesh_device fixture (check first).

## Mechanism recommendation (draft)
t48 is today an exact fast-forward of ltx-rt (17 ahead, 0 behind). If nothing else writes ltx-rt, set
delivery.fast_forward_also (or mirror_remotes origin:ltx-rt) so each reviewed t48 landing also FF-pushes ltx-rt,
gated on one standard e2e per push (user update 2026-10-14). Requires: every t48 landing reviewed BEFORE ttp push
(#336/#365/#373 landed unreviewed; #341 called this a process slip).

# Run 1856 (2026-10-14 03:20-03:30 PDT)
- Build of 1c5a2127400 done (rc 0). origin/ltx-rt still f6547442b30, t48 still 1c5a2127400 at 03:20 PDT.
- Review (this run, independent of the authors) of the 5 unreviewed commits: PASS, no defects.
  09a77e41d58: d2s validation + per-device scatter correct (groups nest with C_out_block, trim on t_d, padded mode refused,
  new Conv3dParams fields hashed by reflection); only nit: >8 groups per block is a kernel static_assert, not a TT_FATAL
  (Python can_fold_depth_to_space guards it). d2c3d298f96: flag default flip only. ad29a34c459: spans only.
  5cf825b01ea: defer flag threaded to the fused path; DeferredYuvPlanar has shape/reshape/slice; _stats skips non-tensors;
  YuvVideoExport resolves .result(). 7f7497e0de2: LTX_AUDIO_OVERLAP default on, only when async export on.
- CPU checks (TT_VISIBLE_DEVICES empty): t313 cpu_tests.txt + test_yuv_d2h_timing.py + test_ltx25_conv_vae.py:
  204 passed, 4 skipped, 3 FAILED = test_unpatch_yuv_layout.py (stand-in lacked fuse_unpatch since 8bf9dfab414, #362).
  Fixed test-only in 0b015d1a794 (code commit); file now 3 passed. Log state/runs/1856/out/clip-1.log.
- Smoke test: tt-project/t496/run496.sh via chain496.sh (ttp detach chain496b, run 1856). g15blx02 broker job 630,
  started 03:23 PDT, -t 600 (cold JIT, unmeasured). Out: tt-project/t496/out (run.log, mp4), copy run_job630.log.
  Chain state t496/chain496.state; marker t496/chain496.done. No drops so far.
- NEXT: (1) read t496/run_job630.log: PASSED, timing table (quote verbatim), md5 vs df83c3e0 (#313 job 356).
  If md5 differs: extract a still (frame 72) and judge; compare content to tmp/t313 vis still.
  (2) Build push head: git switch -c ttp/ltx-rt-next-496 1c5a2127400 (or detached), cherry-pick 0b015d1a794 -> new sha X.
  (3) git fetch; if origin/ltx-rt still f6547442b30: git push origin X:refs/heads/ltx-rt (plain FF). Also push X to
  origin ttp/ltx-rt-next-496 (old ttp/ltx-rt-next would need a force: do not).
  (4) Report; mechanism recommendation below. Clean build_Release/build dirs in this worktree and t496/jit afterwards.

## Job 630 incident (14 Oct 2026, 10:24:45 UTC, g15blx02, smarton's job, chips: none off the bus)
- pytest was SIGKILLed 86 s into the run, during JIT kernel compile (BuildKernels lines). There was no Python error line, and run496.sh's own guards did not trip.
  - The broker log shows `run496.sh: line 31: 1425002 Killed timeout ... pytest`.
- The kernel journal has no OOM-kill, and the host has 501 GB of RAM available. The timeout was 580 s, so the timeout did not fire.
  - The kill came from outside our job. The sender is unknown.
- Post-job health gate: fabric was UNHEALTHY ("bus and links fine, mesh cannot run a program"). 0 of 32 chips were off the bus. The broker held the mesh degraded and did not reset it.
  - Incident evidence is saved at /var/lib/tt-device-broker/health/incidents/20261014T102618Z_unhealthy_630.
- Treated as a drop. chain496b auto-submitted the retry, job 632 (smoke.2), at 10:25:07 UTC. It is queued behind the broker recovery.
- Next step: when chain496b ends, read t496/chain496.log and run_try2.log.
  - On pass: check the md5 against df83c3e0 and quote the timing table. Then cherry-pick 0b015d1a794 onto 1c5a2127400 to get X. Fetch, check that origin/ltx-rt is still f6547442b30, then `git push origin X:refs/heads/ltx-rt` and push X to ttp/ltx-rt-next-496.
  - If 632 also dies the same way, that is the second drop in a row for this config on g15blx02: skip the box and hand off.

# Run 1860 (2026-10-14 03:43 PDT)
- Job 632 was NOT a drop: it died 0.1 s in on run496.sh's own guard ('[t496] tree differs from 1c5a2127400'), because
  the worktree carries the test-only fix 0b015d1a794. Drop count for this config on g15blx02 stays at 1 (job 630).
  After 632 the broker again held the device degraded (gate/post-job fabric), recovery hold job 645.
- Push head built: local branch ttp/ltx-rt-next-496 = 762cb541151 = 1c5a2127400 + 0b015d1a794 (same tree change,
  made with commit-tree; author kept). Code tree of worktree HEAD == 762cb541151 (notes excluded). No rebuild needed
  (only a Python test file differs from the built tree).
- origin/ltx-rt still f6547442b30; origin ttp/t48-ltx25-integrated still 1c5a2127400 (local t48 ref is stale at a9898c4c850).
- run496.sh WANT=762cb541151; chain496.sh now one try, step smoke.3 (a second drop = skip the box per the rule).
  Relaunched: ttp detach chain496c (run 1860). Waits for fasth3-box-health g15blx02 before submitting.
- NEXT: when chain496c ends, read t496/chain496.log and t496/run_job<ID>.log. On PASS + md5 df83c3e0...: quote timing,
  extract a still (frame 72), git fetch; if origin/ltx-rt == f6547442b30: git push origin 762cb541151:refs/heads/ltx-rt
  and 762cb541151:refs/heads/ttp/ltx-rt-next-496. On a second drop: hand off (skip g15blx02; blx01/blx03 down to ~10-17).

# Run 1871 (2026-10-14 04:25 PDT, after host reboot 04:22 PDT)
- Broker job 657 (smoke.3, run496.sh at 762cb541151) survived the reboot, still queued (#1) behind a broker
  degraded hold (gate/startup, fabric unverified; #536 recovery). Not a drop: it never started.
- chain496c died with the reboot; relaunched the same driver as chain496d (run 1871): it adopts job 657 from
  chain496.state, no duplicate submitted.
- origin/ltx-rt still f6547442b30, origin t48 still 1c5a2127400. 63e54d98036 (conv-VAE loader, sulphur #923) is an
  ancestor of 762cb541151, so it is in the push.
- NEXT unchanged (see run 1860).

# Run 1875 (2026-10-14 04:32 PDT): second drop, g15blx02 skipped for this config
- Job 657 (smoke.3, 762cb541151) started 11:30:26 UTC after hold 687 ended (device RECOVERED), was SIGKILLed 32 s in
  (11:30:58 UTC) while loading the upsampler safetensors. No Python error, no [t496] guard; broker cause:
  'run496.sh: line 31: 273059 Killed timeout ... pytest'. Post-job gate: eth-heartbeat FROZEN (active-eth core),
  incident /var/lib/tt-device-broker/health/incidents/20261014T113107Z_unhealthy_657, broker hold 688. Kill sender unknown
  (only jobs 630 and 657 had exit 137 in today's broker log).
- Drop log: (1) 2026-10-14 10:24:45 UTC, g15blx02, job 630, chips none off bus / fabric unhealthy, smarton (t496);
  (2) 2026-10-14 11:30:58 UTC, g15blx02, job 657, active-eth core frozen, 0 chips off bus, smarton (t496).
- Same config dropped twice in a row on g15blx02 -> skipped there (charter drop rule, spec step 4). blx01 held degraded
  (1/32 chips off the bus), blx03 out until tray 2 is replaced. Nothing pushed; origin/ltx-rt still f6547442b30.
- NEXT (when blx01 or blx03 passes fasth3-box-health): port run496.sh to that box (build 762cb541151 there under
  ~/fasth3 or /var/tmp/fasth3, weights from that box's cache), one broker job via chainlib, then push per run 1860 NEXT.

## Run 1887 (2026-10-14, ~10:50 PDT): smoke moved to exabox
- All three blx boxes in known outages (coordinator 10:34 PDT); g15blx02 skipped for this config after 2 drops.
- Drivers in tt-project/t496x/ (copied to exabox-login:/data/smarton/fasth3/t496/): stage496.sh (worktree of 762cb541151
  at t496/src from t496.bundle, submodules, graphviz into t496/pydeps), build496.sbatch (no device),
  run496x.sbatch + e2e496.sh (weights copied from /mnt/models NFS to node-local /home/smarton/fasth3/t496 inside the job,
  node-side device lint, then the standard test test_pipeline_distilled -k bh_4x8sp1tp0_ring, pytest timeout 560, outer 580),
  submit496.sh (qualify.sh: dit node idle >=2 h; refuses while any job of ours is queued; cancels if pending >60 s),
  chain496x.sh (chainlib, slurm backend; stage -> build b1 -> smoke.1/smoke.2; marker chain496x.rc / chain496x.done).
- Login-node lint refuses only "/ on slurm-login-01 92%" (login-node artifact, same as #482); the job runs lint on the node, exit 5 if refused.
- Chain started: ttp detach --remote exabox-login chain496x (pid 3605198). It first waits for the hand-started stage (pid 3586198).
- Next: on wake read /data/smarton/fasth3/t496/chain496x.log and out-<jobid>/run.log; quote timing section verbatim,
  md5 of mp4 vs df83c3e0 (#313 job 356), still frame 72; if pass, push 762cb541151 to origin ltx-rt (only if origin/ltx-rt is
  still f6547442b30) and origin ttp/ltx-rt-next-496, then the sulphur notes; clean up t496/src, out-*, pydeps on exabox.

## Run 1888 (2026-10-14 10:50 PDT)
- chain496x (try 1) ended rc 1 in stage: python_env has no pip ('No module named pip'). No Slurm job was submitted.
- Fix: stage496.sh installs graphviz with `uv pip install --python python_env/bin/python --target t496/pydeps`;
  removed the stale wait on pid 3586198 from chain496x.sh. Stage rerun by hand: STAGE496_RC=0 at 762cb541151.
- Relaunched: ttp detach --remote exabox-login --dir /data/smarton/fasth3/t496 chain496x (pid 3629815). Old log kept
  as chain496x.try1.log. At 10:50 PDT, b1 (build) was refused because no dit node had been idle for 2 h. chainlib retries.
- origin/ltx-rt still f6547442b30.
- NEXT unchanged (run 1887).
