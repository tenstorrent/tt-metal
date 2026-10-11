# t388 — stage FastH3 #288/#330 on blx01 (resume notes)

State 2026-10-10 21:55 PDT:
- Copy blx03 -> blx01 /var/tmp/fasth3: models/MiniMax-H3 (135G), models/hyperflow (2.7G),
  models/lightx2v-h3-turbo (1.3G) done; cache/dit-h3hf (152G) resumed throttled at 21:47 PDT
  (ionice -c3, nice 19, --bwlimit=100M on both ends, #311 steer). Log: blx03 /var/tmp/fasth3/t388/driver2.log.
- Tree: blx01 /var/tmp/fasth3/t288/b at ba23bc2e275 (t284 Release build reused; only .py differs). venv /var/tmp/fasth3/t48/python_env.
- Chain driver (g15blx02, ttp detach chain388): waits for the copy, then submits specs/blx01/fill.txt via
  tt-project/t288/blx01-submit.sh and waits for the job. Log: tt-project/t388/chain.log, ends "T388_CHAIN_DONE <rc>".

Next: read chain.log. Fill completed -> hand off done with the commands below. Fill hit the warm deadline /
timed out -> one more fill (same spec). Failed -> quote the job log's last 20 lines + first error line.

#288 (one at a time, each after the previous ended):
  tt-project/t288/blx01-submit.sh tt-project/t288/specs/blx01/off.txt
  tt-project/t288/blx01-submit.sh tt-project/t288/specs/blx01/on-cache.txt
  tt-project/t288/blx01-submit.sh tt-project/t288/specs/blx01/on.txt
#330: tt-project/t288/blx01-submit.sh tt-project/t330/specs/blx01/t2va.txt, then extract frame 0 of its
  output to blx01 /var/tmp/fasth3/t330/kf_t2va_f0.png and submit tt-project/t330/specs/blx01/fl2va.txt.

Cleanup once #288/#330 are done: blx01 /var/tmp/fasth3/{models/MiniMax-H3,models/hyperflow,
models/lightx2v-h3-turbo,cache/dit-h3hf,cache/tt-metal-cache-h3hf,t288,t330,t286}; blx03 /var/tmp/fasth3/t388.

## 2026-10-10 22:10 PDT (run 1481)
- Copy done 04:53 UTC, sizes verified equal on both ends (bytes): MiniMax-H3 144051204702, hyperflow 2795360203,
  lightx2v-h3-turbo 1383677916, dit-h3hf 163070689760. blx01 / after copy 83% (160G free); 22:07 PDT 86% (133G free).
- Fill 1 = blx01 job 626 (04:53-05:03 UTC, 535 s): failed on our own guard, not a device fault:
  "RuntimeError: [t286] warm deadline 500 s passed in Warming audio decode lengths". Startup to audio warm 113 s
  (caches loaded fine, VAE warm 28 s); audio decode lengths cold JIT ~60 s each, 7/12 done. Post-job health OK.
  JIT cache /var/tmp/fasth3/cache/tt-metal-cache-h3hf now 3.8G (persists).
- Fill 2 = blx01 job 628 (same spec), submitted 05:06 UTC. Expect the 7 cached lengths fast, 5 cold (~300 s).
  If it hits the deadline again in a later stage, run fill 3 (each fill keeps its compiled kernels).

## 2026-10-10 22:30 PDT (run 1485)
- Fill 2 = blx01 job 628 (05:06-05:16 UTC, 579 s): exit 124, killed by run288's own pytest timeout (570 s).
  Audio decode lengths all 12 warmed (+2180 programs, 5:53, 7 cached ones ~4 s each, 5 cold ~60 s).
  Then "Warming prompt encoder keyframe layouts 0/3" from 05:13:31 (~394 s in, under the 500 s deadline);
  its first item was still compiling at 570 s, so the between-items guard never fired.
- INCIDENT (log): 2026-10-11 05:17:58 UTC, blx01, after our job 628 (smarton). Post-job gate: host-pci,
  ARC heartbeat, snapshot and eth OK, 0/32 chips off the bus; fabric check UNHEALTHY ("links fine, mesh
  cannot run a program", job 630). Broker hold 631 + its own recovery; live LTX job 629 queued behind it.
  Likely cause: the timeout killed python with the mesh open (fill 1, which ended on the clean guard
  exception, left the box healthy). Evidence dir on blx01: /var/lib/tt-device-broker/health/incidents/20261011T051758Z_unhealthy_none.
  Lesson: the warm deadline must leave a whole cold item's time (~250 s) before the 570 s kill.
- Fill 3 spec tt-project/t288/specs/blx01/fill-d300.txt: same as fill but T286_WARM_DEADLINE_S=300.
  Chain tt-project/t388/chain388b.sh (ttp detach chain388b, run 1485) waits for the broker's recovery to
  clear, submits, waits; log tt-project/t388/chainb.log, ends "T388B_DONE <rc>".
- JIT cache 7.8G after fill 2; blx01 / 86% (129G free).

## 2026-10-10 22:35 PDT (run 1486)
- Broker recovered by itself after the 05:17:58 UTC incident (chain saw it clear 05:23:34 UTC).
- Fill 3 = blx01 job 635 (05:23-05:29 UTC, 340 s): exit 1 on our own guard, clean:
  "RuntimeError: [t286] warm deadline 300 s passed in Warming vision merge sequence lengths".
  Audio lengths all cached (47 s), keyframe layouts 3/3 compiled (3:32). Post-job gate: all OK, fabric healthy.
  JIT cache 9.4G; blx01 / 86% (127G free).
- Fill 4 = same spec, chain388b.sh run as `ttp detach chain388c` (run 1486); log chainb.log, ends T388B_DONE <rc>.
  Next: completed -> hand off done. Guard again in a later stage -> fill 5 (same spec).

## 2026-10-10 22:50 PDT (run 1487) — staging done
- Fill 4 = blx01 job 639 (05:31-05:38 UTC, 324 s), exit 1. Cold warmup is now complete: audio lengths 47 s
  (cached), keyframe layouts 36 s, vision merge 2 s, bucket buffers 120320/41984, 12 audio traces;
  "[t286] construction warmup done at 287 s", then an 8-step denoise at 1.42 s/it (clamped clock, relative).
  It then failed in the test, not the device: first error line
  "E ValueError: this adapter samples a fixed 9-point grid (8 forwards); num_inference_steps=3 cannot be honoured".
  Cause: common_av.run_warm_generation (ba23bc2e27, line 492) forces num_inference_steps=3 for its quiet
  warm pass; the hyperflow adapter (MiniMaxH3HyperFlow.assert_forwards, pipeline_minimax_h3_turbo.py:237)
  refuses any count but 9. Every #288 arm (POINT=hyperflow, NFE=8) hits this; it is a bug on
  ttp/t288-adaln-ab, not a staging issue. #330 uses the lightx2v 4-step adapter (NFE=4), likely unaffected.
- Post-job gate all OK, fabric healthy. JIT cache 11G; blx01 / 86% (126G free).
- No more fills needed. Fix the warm-pass step count on ttp/t288-adaln-ab (pass the caller's steps, or None
  for fixed-grid adapters), pull it into /var/tmp/fasth3/t288/b, then run the #288 arms.
