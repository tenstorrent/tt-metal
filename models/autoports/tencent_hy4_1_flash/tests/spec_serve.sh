#!/bin/bash
# spec_serve.sh [port]: tests/spec_serve.py and serve/checks/stress.py on the stand-in without and with speculative rounds. Host only. HY41_SPEC: drafts (default 4)
M=$(cd "$(dirname "$0")/.." && pwd); CK=$(cd "$M/../../.." && pwd); P=${1:-8137}; D=${HY41_SERVE_DIR:-$CK/../work/serve/spec_test}; mkdir -p "$D"; N=models.autoports.tencent_hy4_1_flash
cd "$CK" || exit 1; source python_env/bin/activate; export HF_HOME=${HF_HOME:-$CK/../hf} OMP_NUM_THREADS=1 HY41_SERVE_DIR=$D HY41_STATS_PATH=$D/stats.json PYTHONPATH=$M/serve/host_ttnn:$CK
export HY41_FAKE_DECODE_MS=${HY41_FAKE_DECODE_MS:-1:6.2,16:15} HY41_FAKE_CHUNK_MS=5 HY41_FAKE_CHUNK_MS_PER_1K=5
SNAP=$(ls -d "$HF_HOME"/hub/models--tencent--Hy4.1-flash/snapshots/* | head -1); rc=0
for w in plain spec; do
  if [ $w = plain ]; then export HY41_BACKEND=$N.serve.fake_backend:FakeBackend; else export HY41_BACKEND=$N.tests.spec_backend:SpecFake HY41_SPEC=${HY41_SPEC:-4}; fi
  rm -f "$D/stats.json"
  HY41_FAKE_POOL_TOKENS=32768 HY41_FAKE_SNAPSHOTS=8 python -m $N.serve.vllm_main --model "$SNAP" --port $P --max-model-len 16384 --pid-file "$D/server.pid" >"$D/$w.log" 2>&1 </dev/null & S=$!
  for i in $(seq 120); do curl -s -f -o /dev/null http://127.0.0.1:$P/health && break; kill -0 $S 2>/dev/null || { echo "RES server exited"; tail -5 "$D/$w.log" | cut -c1-300; exit 1; }; sleep 1; done
  if [ $w = plain ]; then python -m $N.tests.spec_serve --port $P --save "$D/plain.json" || rc=1; else python -m $N.tests.spec_serve --port $P --against "$D/plain.json" || rc=1; fi
  for u in 1 2 24; do python -m $N.serve.checks.stress --port $P --users $u --requests $((u > 2 ? 160 : 60)) --distinct 8 --out "$D/stress_${w}_$u.json" >/dev/null; r=$?; [ $r = 0 ] || rc=1; echo "RES $w: stress with $u users rc $r"; done
  kill -0 $S 2>/dev/null || { echo "RES $w: the server has died"; rc=1; grep -E "Error|check|RuntimeError" "$D/$w.log" | tail -5 | cut -c1-300; }
  curl -s -m 20 -o /dev/null -X POST "http://127.0.0.1:$P/pause?mode=abort&clear_cache=false"; kill -TERM $S; wait $S
done
echo "RES rc $rc"; exit $rc
