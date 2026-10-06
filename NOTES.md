# t140 — eval pack, 4x8 1080p (blx03)

Branch ttp/t140-eval-pack-4x8. Overlay staged at g14blx03:/var/tmp/fasth3/t140/src (REV file), C++ build from blx03 ~/fasth3/t48.
Collect-only of test_pipeline_distilled -k bh_4x8sp1tp0_ring passes (1/8).

Driver: /var/tmp/fasth3/t140/src/tmp/t140/driver.sh, launched via tt-project/harness/templates/blx03-launch.sh t140.
- Waits for the t136 and t141 drivers to finish (or 2 h idle), then runs tmp/t140/configs.txt, one broker job per config,
  each after the blx03 health gate. Job ids: /var/tmp/fasth3/t140/jobs.txt. Per-config output: /var/tmp/fasth3/t140/<label>/.
- Done marker: `T140_DRIVER_DONE` in /var/tmp/fasth3/t140/driver.log. Relaunching skips configs with T140_EXIT=0.

Next step after the marker:
1. rsync g14blx03:/var/tmp/fasth3/t140/<label>/ (run.log, mp4, png, broker slices) to tt-project/t140/.
2. `python3 tmp/t140/post.py tt-project/t140` -> summary.md/json (warm e2e, stages, PCC/PSNR vs baseline).
3. 5-seed phase: write a second configs file (baseline + 1-2 best + any PCC/PSNR drop) with LTX_E2E_SEEDS=0,1,2,3,4,
   relaunch with CONFIGS=<file>. Compare per seed vs baseline.
4. Table + recommended default set + videos/stills; commit, push, clean /var/tmp/fasth3/t140 bulk.

Run 2 (2026-10-06 03:12 UTC): blx03 rebooted 03:02 and killed the first driver before any t140 job. Relaunched at
1016c3aac47 (waits for every other smarton job, not only t136/t141; pair cutoff 30 min idle). blx03 pid 31022.
If the probe wakes and the log has no DONE line, the driver died (reboot): relaunch it the same way; it resumes.

Run 3 (2026-10-06 03:45 UTC): blx03 power-cycled 03:42 and killed driver pid 31022 again before any t140 job.
Relaunched (same src ae7aaf3b1d2), blx03 pid 8381. The launcher's ssh hung after launch (killed by timeout after 2 min); driver unaffected.

Drops logged:
- 2026-10-06 02:17-02:19 UTC, blx03 job 212 (smarton, t136 run_ab.sh), chips 8-15 (tray 2) off PCIe, chip 15 UNHEALTHY;
  job 216 (t141) abandoned; resets 214/215 failed, health-gate 217 glx_reset; blx03 rebooted ~02:26 UTC. No t140 job was running.
- 2026-10-06 ~03:02 UTC: blx03 rebooted (cause not seen; no t140 job running). Killed t140 driver pid 16601.
- 2026-10-06 03:10 UTC: blx03 job 246 (smarton, t141 e2e) killed -9; chips 8-15 (tray 2) left the bus; broker post-job gate
  escalated to glx_reset. No t140 job running.
- 2026-10-06 03:16-03:42 UTC: recovery from the job-246 drop failed: bridge-reset of chips 8-15 (tray 2) failed 4x
  (broker jobs 254/256/258/260), the broker's galaxy-reset health gates failed (255/257/259/261), broker power-cycled the
  galaxy (job 263, 03:42 UTC, 32/32 chips off). Killed t140 driver pid 31022. No t140 job was running.

Run 4 (2026-10-06 05:20 UTC): legacy driver pid 8381 submitted baseline as broker job 296 at 05:03:34 UTC; it dropped
(see drops). blx03 power-cycled 05:11 and killed the driver. Per #153 migration, all 8 configs are now specs on the serial
runner (g14blx03:~/fasth3/runner), in configs.txt order: IDs t140-<cfg>-r1, CONFIG t140-<cfg>, specs in
tmp/t140/runner-specs/. Seeded /var/tmp/fasth3/runner/configs/t140-baseline with job 296, so one more baseline drop means
skip (two in a row). Build: blx03 ~/fasth3/t48 @ bf7db12a14 (perf = c4409b1fa2), Python overlay src ae7aaf3b1d2.
Wake: retry_when on t140-all-r1 (last). On wake read g14blx03:/var/tmp/fasth3/runner/done/t140-*.done; with no marker for
pending IDs run `ssh g14blx03 bash ~/fasth3/runner/runner-start.sh` and wait again. Then steps 1-4 above (5-seed phase as
one spec per config, CONFIG t140-<cfg>-5seed).
- 2026-10-06 05:05:17 UTC: blx03 job 296 (smarton, t140 baseline, OUR job) killed -9 ~90 s in; chips 8-15 (tray 2) left
  PCIe. Bridge-resets 298/299 failed, health-gate 300 (glx_reset) failed, broker power-cycle job 302 at 05:11 UTC, recovered
  05:13 (startup 304, fabric-check 305 OK). Baseline drop #1.

Run 5 (2026-10-06 06:40 UTC, standard wake): light wake fired on t140-baseline-r1.done = skipped.
- 2026-10-06 05:22:39 UTC: blx03 job 311 (smarton, t140-baseline-r1, OUR job) killed by broker recovery; chips 8-15 (tray 2)
  left PCIe. Baseline drop #2 (after 296) -> runner skipped baseline at 06:00 (two in a row). Power-cycle job 327 at 05:58.
- 2026-10-06 06:01:32 UTC: blx03 job 331 (smarton, t140-exact_shard-r1, OUR job) killed by broker recovery; chips 8-15
  (tray 2) left PCIe. exact_shard drop #1. Broker upgrade 06:09, blx03 rebooted 06:34; runner restarted 06:37 (pid 9160).
- Runner bug: on restart it re-recorded job 331 as a second drop (broker-kill, chips unknown), so configs/t140-exact_shard
  had "331 331" and would have skipped exact_shard after one real drop (baseline's list was also "296 311 311"). I deduped
  configs/t140-exact_shard to one line at 06:39 UTC. record_drop should ignore a job id already in drops.seen (followup).
- Baseline reference, since the in-pack baseline was skipped: #138 job 099 (same default flags, ~/fasth3/t48 c4409b1fa2,
  perf-equal to bf7db12a14 per #156), output tt-project/t-e2e/t138/ltx_av_fast_1920x1088_1.mp4, e2e 6.238 s. post.py must
  take that run as the baseline. A same-tree baseline rerun goes at the end as t140-baseline-r2 if tray 2 allows.
- Every full-mesh job since 02:17 (ours 212/224/246/296/311/331) has dropped tray 2 within ~2-20 min. Expect more skips.
Queue state 06:39: running t140-exact_shard-r1 (waiting for broker), queued lofi, gate, adaln, agmm, hostcopy, all (-r1).
Wake: same retry_when on t140-all-r1.
