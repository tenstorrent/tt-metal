#!/bin/bash
# One device job: start the real server, wait until ready, run a few requests (and optionally the API tests), stop it.
#   LANE=all bash tools/snapjob.sh smoke 2400 900 -- bash serving/smoke_real.sh [api|prefix|sampling]
# sampling: device sampler test (min_p + grammar, eager + traced) before the server; then chat traffic under the card
# setup (both mistral parsers) in temp0 / topk / card_k32 / card (top_k unset + min_p: device, bound counters) modes
# (every decode and prefill step must be device-sampled), one nominp run that must stay on the host and records the
# min_p mass beyond rank 32 on real logits (NEMOCHONK_MINP_PROBE), then the GPQA-style min_p probe (gpqa_minp_probe.py).
# prefix: prefix_check.py (logprobs => host-sampled steps), then prefix_grammar_check.py (no logprobs: every step on
# the device under the grammar, warm == cold, host share 0).
set -u
ROOT=/home/ttuser/bringup-nemochonk-claude
M=$ROOT/tt-metal/models/autoports/mistralai_nemochonk_nano_95b_a7b_preview
PORT=$(python3 -c "import socket;s=socket.socket();s.bind(('127.0.0.1',0));print(s.getsockname()[1])")
export PORT NEMOCHONK_STATS_PATH=${NEMOCHONK_STATS_PATH:-$ROOT/runs/nemochonk-claude/stats_smoke.json}
source $ROOT/tt-metal/python_env/bin/activate
if [ "${1:-}" = sampling ]; then
  # isolate sampling from prefix caching (separately validated by the prefix mode)
  export PREFIX_CACHING=${PREFIX_CACHING:-0} NEMOCHONK_PREFIX_CACHING=${NEMOCHONK_PREFIX_CACHING:-0}
  OUT=$ROOT/runs/nemochonk-claude/sampling/real_$(date -u +%H%M)
  mkdir -p $OUT
  export NEMOCHONK_STATS_PATH=$OUT/stats.json NEMOCHONK_MINP_PROBE=$OUT/minp_probe.jsonl
  echo "[smoke] sampler device test"
  (cd ${SNAP:-$ROOT/tt-metal} && timeout 900 python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.test_sampler_card) 2>&1 \
    | grep -E "^(ok|FAIL|RESULT)" | tee $OUT/sampler_card.txt
fi
bash $M/serving/serve.sh &
SPID=$!
trap 'kill -INT $SPID 2>/dev/null; sleep 20; kill -KILL $SPID 2>/dev/null' EXIT
for i in $(seq 1 360); do
  curl -s -m 5 http://127.0.0.1:$PORT/v1/models | grep -q NemoChonk && break
  kill -0 $SPID 2>/dev/null || { echo "[smoke] server died"; exit 1; }
  sleep 10
done
echo "[smoke] server ready on $PORT after $((i*10)) s"
req() { curl -s -m 900 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d "$1"; echo; }
t0=$(date +%s.%N)
req '{"model":"mistralai/NemoChonk-Nano-95B-A7B-Preview","messages":[{"role":"user","content":"What is 17 * 23? Answer with the number only."}],"max_tokens":64,"temperature":0,"reasoning_effort":"low"}' | python3 -c "import json,sys;d=json.load(sys.stdin);print('[smoke] A', repr(d['choices'][0]['message']), d['usage'])" 2>&1
t1=$(date +%s.%N); echo "[smoke] A took $(echo "$t1-$t0"|bc) s"
req '{"model":"mistralai/NemoChonk-Nano-95B-A7B-Preview","messages":[{"role":"user","content":"Name three primary colors."}],"max_tokens":200,"temperature":0.7,"top_k":20,"seed":7,"reasoning_effort":"low"}' | python3 -c "import json,sys;d=json.load(sys.stdin);m=d['choices'][0]['message'];print('[smoke] B reasoning', repr((m.get('reasoning') or m.get('reasoning_content') or '')[:300]));print('[smoke] B content', repr(m['content'][:300]), d['usage'])" 2>&1
t2=$(date +%s.%N); echo "[smoke] B took $(echo "$t2-$t1"|bc) s"
cat "$NEMOCHONK_STATS_PATH" 2>/dev/null; echo
if [[ " $* " == *" prefix "* ]]; then
  python3 $M/serving/prefix_check.py $PORT
  cat "$NEMOCHONK_STATS_PATH" 2>/dev/null; echo
  POUT=$ROOT/runs/nemochonk-claude/sampling/prefix_$(date -u +%H%M); mkdir -p $POUT
  python3 $M/serving/prefix_grammar_check.py $PORT $NEMOCHONK_STATS_PATH $POUT/prefix_grammar.json
  cat "$NEMOCHONK_STATS_PATH" 2>/dev/null; echo
fi
if [[ " $* " == *" bench "* ]]; then  # served speed: 128/128 at 1 user, then cold TTFT at long prompts and a 4K-ctx decode
  B=$ROOT/runs/nemochonk-claude/bench_$(date +%H%M)
  mkdir -p $B
  python $M/tools/served_bench.py --url http://127.0.0.1:$PORT --model mistralai/NemoChonk-Nano-95B-A7B-Preview --json-out $B/point128.json point128 2>&1 | tail -15
  python $M/tools/served_bench.py --url http://127.0.0.1:$PORT --model mistralai/NemoChonk-Nano-95B-A7B-Preview --json-out $B/sweep_b1.json sweep --batch 1 --prompt 2048,8192,32768 --out 128 --repeats 1 2>&1 | tail -15
  cat "$NEMOCHONK_STATS_PATH" 2>/dev/null; echo
fi
if [[ " $* " == *" bench16 "* ]]; then  # served speed at batch 16 (server MAX_NUM_SEQS=16) and 1 for comparison
  B=$ROOT/runs/nemochonk-claude/bench16_$(date +%H%M)
  mkdir -p $B
  python $M/tools/served_bench.py --url http://127.0.0.1:$PORT --model mistralai/NemoChonk-Nano-95B-A7B-Preview --json-out $B/sweep_b16.json sweep --batch 1,16 --prompt 128,4096 --out 128 --repeats 2 2>&1 | tail -15
  cat "$NEMOCHONK_STATS_PATH" 2>/dev/null; echo
fi
if [[ " $* " == *" reasonprobe "* ]]; then  # evidence for the empty-content API failures (reasoning_probe.py)
  python3 $M/serving/reasoning_probe.py $PORT $ROOT/runs/nemochonk-claude/reasonprobe_$(date +%H%M).json 2>&1 | tail -60
fi
if [[ " $* " == *" apilow "* ]]; then  # probe run: reasoning_effort low injected (serving/api_reasoning_low.py)
  PYTHONPATH=$M/serving:${PYTHONPATH:-} bash $M/tools/api_tests.sh $PORT mistralai/NemoChonk-Nano-95B-A7B-Preview $ROOT/runs/nemochonk-claude/apilow_$(date +%H%M) -p api_reasoning_low 2>&1 | tail -30
fi
if [[ " $* " == *" api "* ]]; then
  bash $M/tools/api_tests.sh $PORT mistralai/NemoChonk-Nano-95B-A7B-Preview $ROOT/runs/nemochonk-claude/api_$(date +%H%M) 2>&1 | tail -30
fi
if [ "${1:-}" = sampling ]; then
  CHK="python3 $M/serving/card_sampling_check.py --url http://127.0.0.1:$PORT --model mistralai/NemoChonk-Nano-95B-A7B-Preview --stats $NEMOCHONK_STATS_PATH --long-words 1500"
  $CHK --mode temp0 --repeats 2 --max-tokens 24 --out $OUT/temp0.json 2>&1 | tail -3
  $CHK --mode topk --repeats 1 --max-tokens 24 --out $OUT/topk.json 2>&1 | tail -3
  $CHK --mode card_k32 --repeats 1 --max-tokens 24 --out $OUT/card_k32.json 2>&1 | tail -3
  # top_k unset + min_p: on the device (supports_device_min_p_unset_top_k), counted by the bound watch
  $CHK --mode card --repeats 1 --max-tokens 48 --out $OUT/card.json 2>&1 | tail -3
  # top_k unset, min_p 0: must stay on the host (exact); the probe reads the real logits
  $CHK --mode nominp --repeats 1 --max-tokens 48 --expect-host --out $OUT/nominp_host_probe.json 2>&1 | tail -2
  python3 - $NEMOCHONK_MINP_PROBE <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
if rows:
    s = sorted(r["minp_mass_beyond"] for r in rows)
    over = sum(r["survivors"] > 32 for r in rows)
    print(f"[smoke] min_p=0.005 probe: {len(rows)} rows, survivors>32 in {over}, mass beyond rank 32 of the min_p "
          f"distribution: mean {sum(s)/len(s):.3e} p99 {s[int(0.99*(len(s)-1))]:.3e} max {s[-1]:.3e}; "
          f"full-softmax mass beyond 32: mean {sum(r['full_mass_beyond'] for r in rows)/len(rows):.3e}")
PY
  cat "$NEMOCHONK_STATS_PATH"; echo
  python3 $M/serving/gpqa_minp_probe.py $PORT $NEMOCHONK_STATS_PATH $NEMOCHONK_MINP_PROBE $OUT/gpqa_minp.json \
    ${GPQA_MAX_TOKENS:-768} 2>&1 | tail -3
fi
