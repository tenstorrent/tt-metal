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
