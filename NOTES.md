# t503 notes (continue t498: LTX-2.5 Aug-17 Gemma-4 encoder A/B)

## State 2026-10-14 12:15 PDT (run 1897)
- Code: t498's 94825eb729e/df0b2742038 cherry-picked on origin/ltx-rt f6547442b30 (this branch). CPU tests 3 pass.
- Boxes 12:10 PDT: blx01 HELD degraded (until ~10-17), g15blx02 skipped (2 drops, jobs 773/775), blx03 healthy
  (back from a reboot 12:10 PDT after chips 8-15 left PCIe at 12:02 PDT, live LTX job 243 killed; not ours).
- blx03 had no LTX-2.5 weights. stage503 (run 1897, detached) copies MLPerf 28dac7ac DiT/upsampler/audio VAE/old encoder
  to blx03 /var/tmp/fasth3/t503/ltx25 (+2.5 conv VAE symlink to /var/tmp/fasth3/ltx25_vae), new encoder to
  /var/tmp/fasth3/t503/te0817, code+build (t313 build, same C++ as f6547442b30, overlaid with this branch) to
  blx03 ~/fasth3/t503/tt-metal. ~96 GB on blx03 /var/tmp: delete /var/tmp/fasth3/t503 when the task ends.
- drv503 (run 1897, detached) waits for staging, then queues runner specs t503-ab-r1 and t503-ab-r2 (same script,
  resumable: an arm with ARM_OK is skipped, weight caches persist in /var/tmp/fasth3/t503/cache; r2 exits 9 at once
  if r1 failed fast).
- tdiff503 (run 1897 tdiff503.log): per-tensor diff of old vs new file.

## 2026-10-14 12:27 PDT (run 1898)
- g15blx02 rebooted 12:22 PDT mid-staging (DiT copy lost). Relaunched stage503 (resumable) and drv503 under run 1898;
  probe503.sh now watches run 1898's drv503.rc.

## Next on wake
1. ssh g14blx03 cat /var/tmp/fasth3/runner/done/t503-ab-r{1,2}.done; logs in /var/tmp/fasth3/t503/out_{old,new}/run.log.
2. Copy out_* (emb_*.pt, *_t3s.png, run.log) back, run cmp498.py-style PCC (tt-project/t498/cmp498.py <dir>).
3. Judge stills; if neutral or better: land on ltx-rt (standard e2e first), note sulphur.

## 2026-10-14 12:50 PDT (run 1900)
- stage503 "failed" rc=141 was a false alarm: final `tee | grep -q` SIGPIPE under pipefail. All files verified on blx03
  (sizes match MLPerf; new encoder sha ef72...61d1). Fixed stage503.sh (grep >/dev/null).
- Queued t503-ab-r1 and t503-ab-r2 on blx03's runner by hand (drv503 had exited 4 on the false alarm).
  probe503.sh now checks only runner/done/t503-ab-r2.done.

## 2026-10-15 01:20 PDT (run 1955)
- Drop: 2026-10-14 19:47:29 UTC, blx03, broker job 250 (ours, t503-ab-r1), chips unknown; blx03 host reboot
  (chips left PCIe, live LTX jobs 229/236/243 also killed). blx03 rebooted again ~08:13 UTC 10-15; runner died with it.
- 01:16 PDT: blx03 broker HELD degraded (startup: 1/32 chip off bus, bridge-reset chip 19 failed). blx01 busy with a
  trays repro (job 722). g15blx02 skipped for this pair.
- Exabox not used: no fasth3 workspace/build/weights there, and ~/ has 66 GB free vs ~96 GB of weights. Staging + build
  would take hours; blx03 already has everything staged.
- Restarted blx03 runner (pid 8491); it will rerun t503-ab-r1 (one drop so far) then r2 when the broker is healthy.
- Probe now inline ssh (harness flagged the wrapper script as naming no ssh host).

## 2026-10-15 04:15 PDT (run 1959)
- The A/B never ran. Broker job 250 (t503-ab-r1, 2026-10-14 19:45 UTC) died in 26 s: JIT link of fabric_erisc_router
  failed, `ld: cannot find .../runtime/hw/lib/blackhole/substitutes.o` (stage503 rsync had --exclude='*.o', which also
  dropped runtime/hw/lib and sfpi crt objects), then segfault rc=139. The broker post-job fabric gate then went
  UNHEALTHY and held blx03 degraded (19:47:59 UTC); our crash mid fabric init may have contributed.
- The runner logged this as 3 "drops" of the same job 250 (failed, then vanished twice on re-adoption after the
  reboots) and skipped the config. Not real drops: no rerun ever happened.
- Fix: copied the 42 runtime *.o files from t313 to blx03 ~/fasth3/t503/tt-metal/runtime; stage503.sh now keeps
  /runtime/**. Removed our configs/t503-ltx25-te-ab; queued t503-ab-r3 and t503-ab-r4 (same script).
- Probe: runner/done/t503-ab-r4.done. Then follow "Next on wake" above.
- Diffs for the ltx-rt #327 peer request: /home/smarton/fasth3/tt-metal/tt-project/state/runs/1959/diffs/<sha>.diff (or git -C /home/smarton/fasth3/tt-metal show <sha>) (61284950f0d/24ca98f193b are the same
  patches as t498's 94825eb729e/df0b2742038 by patch-id).

## 2026-10-15 06:10 PDT (run 1962)
- r3/r4 never ran either: broker jobs 452 (12:54 UTC) and 453 (12:57 UTC) exited 9 in 1.5 s from run503.sh's own guard
  ("[t503] earlier attempt failed fast: arm=old rc=139 wall=26s"): $R/last_fail from the job-250 crash was still there.
  The runner counted these as 2 drops and skipped the config. Not drops: the device was never touched, health gate green.
- Fix: removed /var/tmp/fasth3/t503/last_fail, configs/t503-ltx25-te-ab and the partial JIT cache (jit/tt-metal-cache*,
  106 MB, from the failed fabric link). Queued t503-ab-r5 and t503-ab-r6 (same spec) behind t511's jobs.
- Probe: runner/done/t503-ab-r6.done. Then follow "Next on wake" above.

## 2026-10-15 08:40 PDT (run 1967)
- r5/r6 have not run yet. Probe woke because blx03 rebooted (~15:35 UTC, 08:35 PDT) and the runner died with it.
- Before that: t511-ab-r2 (broker job 482, t511's job, not ours) dropped 15:30 UTC, chips 8-15 / tray 2; broker held
  degraded and reset. Earlier 14:24-14:36 UTC broker hold + escalate reset, 15:09 UTC broker upgrade.
- Restarted runner (pid 12726, 15:39 UTC). r5/r6 still in queue/. Peer note 19032b3029081a22 was already answered
  in run 1959 (bf0b3b5e9fc83e47).
- Probe unchanged: runner/done/t503-ab-r6.done.

## 2026-10-26 23:58 PDT (run 2143) - moved to blx04
- Prereqs OK: state/user-backup-done present, conv VAE staged (stage554 OK, sha 685b06ee), fasth3-box-health blx04 passes.
  Trays hold dc07f63d retired (coordinator 23:52 PDT); blx06 off until ~10-28 08:00 PDT.
- chain503.sh now allows 4 warm-resume attempts (jit/cache were empty: cold start) - root commit c87a83da7cc.
- Launched `ttp detach --resumable chain503` (run 2143). First submit refused by blx04-submit.sh's own guard: it refused
  any non-empty TTP_NO_DEVICE, but the harness sets TTP_NO_DEVICE=0 (= holds a device). Fixed to refuse only =1
  (root commit 945fa021d4b). chainlib retries refused submits every 300 s, so the running chain picks up the fix.
- Logs: state/runs/2143/chain503.log, t554/chain503.log, t554/chain503.state; outputs ~/fasth3/data/t503/out_{old,new}
  (run.log, emb from plug498, mp4, _t3s.png).
- Next on wake: if rc=0, compare prompt-embedding PCC (out_old vs out_new emb), then PSNR of the mp4s and the t3s frames;
  md5 must differ across arms (memory: identical md5 = invalid A/B). If any job failed: quote last 20 lines + first error line
  of out_*/run.log; tray drop or broker degrade -> ttp note --to tt-buddy (job id, PDT), hand off blocked on blx04 health.

## 2026-10-27 02:10 PDT (run 2154)
- Chain run 2143 failed: blx04 broker job 316 (00:13-00:21 PDT), arm old, rc=1, not a device fault (post-job health
  gate all green). First error: `ValueError: missing Torch state keys: conv_in.weight, ... per_channel_mean, per_channel_std`.
  run503.sh pointed LTX25_VIDEO_VAE at the bare conv VAE (keys decoder./encoder.); ltx-rt loaders want vae.-prefixed keys.
  Jobs 323/331/353 were run503's own last_fail guard (exit 9), so the retries were useless.
- Fix (root commit 2dfb09faa84): run503.sh + spec use ~/fasth3/data/t511/vae/ltx-2.5-video-vae-conv-bf16-vaeprefix.safetensors
  (stage554 makes it). Moved aside last_fail, out_old, chain503.state/log (*.job316). blx04 health passed.
- Relaunched chain503 (ttp detach --resumable, run 2154): job 356 submitted 02:08 PDT.
- Next on wake: read ~/fasth3/data/t503/out_{old,new}/run.log; PCC via tt-project/t498/cmp498.py style; then stills.
  If a retry exits 9 again, read last_fail before resubmitting.

## 2026-10-27 05:05 PDT (run 2158)
- Chain run 2154 failed 4x (blx04 broker jobs 356/379/395/401, 02:08-05:00 PDT), all the same deterministic code fault in the
  old arm, not a device fault (post-job health gate green each time). The DiT (3322 tensors) loads, then the weight-cache write
  (cache.py:230 _publish_cache -> module.save) hits a Parameter with no data: "RuntimeError: parameter has no data".
  Log: ~/fasth3/data/t503/out_old.job401/run.log.
- Fix (root commit 556dcca39bc): run503.sh unsets TT_DIT_CACHE_DIR, as run511.sh does (its uncached runs passed on blx04
  in 416-501 s). Each arm now needs its own job: an arm starts only with >=520 s left; chain503 tries ab.1..ab.3
  (ab.1 = old arm, ab.2 = new arm, ab.3 spare). Moved last_fail/out_old/chain state aside as *.job401.
- Relaunched chain503 (ttp detach --resumable, run 2158) 05:03 PDT; first submits wait behind another smarton job on blx04.
- Next: when chain503.rc exists, compare out_old/out_new (emb_*.pt PCC via cmp498.py, stills, md5 must differ).
- Idea for summary (not queued): the DiT cache-save bug (a Parameter left unloaded after load_torch_state_dict) on
  df0b2742038 needs its own look; the chain retried a deterministic failure 4x.

## 2026-10-27 06:10 PDT (run 2161): A/B result
- Chain run 2158 rc 0. Old arm OK (out_old), ab.2 job 415 failed exit 7 (log not read, budget), ab.3 job 418 ran the new arm OK (343 s wall).
- md5 differ across arms (old 1340be4d..., new 6e533a5a...): A/B valid.
- Prompt-embedding PCC old vs new: 0.9890-0.9996 (4096-wide 0.9890/0.9996, 2048-wide 0.9946/0.9973).
- 3 s still PSNR old vs new: 15.93 dB on both videos: the content changes visibly. Not quality-neutral by PCC/PSNR.
- Verdict: do not make the new encoder default; it stays opt-in. No ltx-rt push, no VBench (budget spent).
