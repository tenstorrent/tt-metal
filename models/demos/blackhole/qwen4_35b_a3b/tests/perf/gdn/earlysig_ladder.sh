#!/bin/bash
# b2-gdn L-C (QWEN4_GDN_EARLY_SIG=N: sigmoid(z) of the first N z tiles at kernel start) chip ladder (UNRUN until a chip slot; sim rungs: sim/run_earlysig_sim.sh + earlysig_mutants.sh):
# ONE chip, ONE lone job, SIGTERM only, op timeout 30 s.   chips.sh acquire b2-gdn <ttl> <chip>;  chips.sh run b2-gdn -- bash <this> smoke|bench [B]
# smoke  snapout_smoke.py rows 4 / 8 / 16 (p3) with N = 1..4, 2 chained steps, each COMPARED with the STOCK sim digests (sim/snapout/digests_r*_p3.json)
# bench  per N in 2 1 4 3: wp1_bench.py --only R0,RN,RE<N>,RN2,RE<N>b at B (default 4): replay-only in-situ A/B (both gdn_step calls of the chain), alternating windows, profiler off   [plan: ~5 us per layer at
#        B = 4 (D-85 expected), gate >= 50 % = 2.5 us].  L1: N x 4 KiB on top of the 866,240 B stock CB end vs the 876,544 B persistent start (10,304 B spare): N <= 2 fits in the model as is, N = 3 / 4 need
#        QWEN4_GDN_DEPTH_IN_ITEMS=1 (the standalone bench has no persistent L1 and runs every N)
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
D=/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn; OUT=${OUT:-$D/logs/earlysig}; mkdir -p "$OUT"
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-30}
# D-98: WATCH=1 runs the SMOKE under the watcher (interval 1 s, count the dumps; on a hang retry once with TT_METAL_WATCHER_DISABLE_CB_SANITIZE=1); timing never runs with the watcher.
[ "${WATCH:-0}" = 1 ] && export TT_METAL_WATCHER=1
wdumps() { local f; f=$(ls -t "${TT_METAL_HOME:-.}"/generated/watcher/watcher.log 2>/dev/null | head -1); echo "watcher dumps: $([ -n "$f" ] && grep -c 'Dump #' "$f" || echo 'log not found')"; }
case ${1:-smoke} in
  smoke) rc=0
    for rows in 4 8 16; do for n in 2 1 4 3; do
      echo "== snapout_smoke rows=$rows QWEN4_GDN_EARLY_SIG=$n"
      QWEN4_GDN_P3=1 QWEN4_GDN_EARLY_SIG=$n timeout -s TERM 300 "$PY" $T/snapout_smoke.py --label chip_earlysig_r${rows}_n$n --rows $rows --steps 2 --digests $D/sim/snapout/digests_r${rows}_p3.json 2>&1 | tee "$OUT/smoke_r${rows}_n$n.log" | grep -E '^\{"ev": "step"|SNAPOUT|Error|error'
      [ "${PIPESTATUS[0]}" = 0 ] || rc=1
    done; done; [ "${WATCH:-0}" = 1 ] && wdumps; exit $rc;;
  bench) B=${2:-4}
    for n in 2 1 4 3; do
      env -u TT_METAL_WATCHER QWEN4_GDN_PRESET=p3 QWEN4_GDN_DEPTH_OUT=2 timeout -s TERM 600 "$PY" $T/wp1_bench.py --label earlysig_bench_b${B}_n$n --rows $B --only R0,RN,RE$n,RN2,RE${n}b --secs 6 2>&1 | tee "$OUT/bench_b${B}_n$n.log" | grep -E '"unit"|wp1_summary|Error|error'
      "$PY" - "$OUT/bench_b${B}_n$n.log" "$B" "$n" <<'PYEOF' | tee "$OUT/earlysig_gain_b${B}_n$n.json"
import json, sys
log, B, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
s = [json.loads(l) for l in open(log) if l.startswith('{"ev": "wp1_summary"')][-1]
saved = [v for k, v in s.items() if k.startswith(f"earlysig_saved_us_n{n}_")]
est = 5.0 if B == 4 else 0.0
mean = sum(saved) / len(saved)
print(json.dumps(dict(ev="earlysig_gain", B=B, N=n, tag="replay-only", saved_us_per_layer=round(mean, 2), windows=saved, programs_removed=0, est_saved_us=est,
                      ratio=round(mean / est, 3) if est else None, gate_ratio=0.5, saved_ms_per_round_30_layers=round(mean * 30 / 1000, 3))))
PYEOF
    done;;
  *) echo "usage: $0 smoke|bench [B]"; exit 1;;
esac
