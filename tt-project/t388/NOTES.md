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
