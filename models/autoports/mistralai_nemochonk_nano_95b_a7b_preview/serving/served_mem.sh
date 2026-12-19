#!/bin/bash
# One device job: the served warm-up at the RC config (serve.sh defaults: MAX_MODEL_LEN 1M, MAX_NUM_SEQS 16, every
# default flag) through to ready, one 128-in / 128-out request, then exit; DRAM accounting on (NEMOCHONK_MEM_LOG=1,
# tt/memwatch.py): the allocator view per bank after weights, KV pool, decode build, snapshot pool, decode traces, and
# the peak of every warm-up phase / shape and of the first request.
#   LANE=all bash tools/snapjob.sh served_mem 5400 1800 -- bash serving/served_mem.sh
set -u
set -o pipefail
ROOT=/home/ttuser/bringup-nemochonk-claude
M=${SNAP:-$ROOT/tt-metal}/models/autoports/mistralai_nemochonk_nano_95b_a7b_preview
OUT=$ROOT/runs/nemochonk-claude/served_mem_$(date -u +%H%M)
mkdir -p $OUT
export NEMOCHONK_MEM_LOG=1 NEMOCHONK_STATS_PATH=$OUT/stats.json
# the MQA stable path's row cap and key-chunked path: the model's defaults (cap 32M elements since 02944439a60); set
# NEMOCHONK_MQA_ST_ELEMS / NEMOCHONK_MQA_ST_KCHUNK in the job only to measure a non-default.
# Measurement only: warm the MQA start-dependent shapes up to 1M keys (served default 65536, beyond compiled lazily),
# so the per-T0 peaks include the long-context MQA temporaries (one MQA layer on a scratch cache).
export NEMOCHONK_WARM_P0_MAX=${NEMOCHONK_WARM_P0_MAX:-1048576}
echo "[served_mem] NEMOCHONK_MQA_ST_ELEMS=${NEMOCHONK_MQA_ST_ELEMS:-default} NEMOCHONK_MQA_ST_KCHUNK=${NEMOCHONK_MQA_ST_KCHUNK:-default} NEMOCHONK_WARM_P0_MAX=$NEMOCHONK_WARM_P0_MAX NEMOCHONK_KV_TOKENS=${NEMOCHONK_KV_TOKENS:-} NEMOCHONK_DRAM_RESERVE_GIB=${NEMOCHONK_DRAM_RESERVE_GIB:-} NEMOCHONK_RESERVE_CHECK=${NEMOCHONK_RESERVE_CHECK:-early}"
source $ROOT/tt-metal/python_env/bin/activate
MODEL=mistralai/NemoChonk-Nano-95B-A7B-Preview
PORT=$(python3 -c "import socket;s=socket.socket();s.bind(('127.0.0.1',0));print(s.getsockname()[1])")
export PORT
SPID=
trap '[ -n "$SPID" ] && { kill -INT $SPID 2>/dev/null; sleep 20; kill -KILL $SPID 2>/dev/null; }' EXIT
t0=$(date +%s)
bash $M/serving/serve.sh > $OUT/server.log 2>&1 &
SPID=$!
rc=0
ready=0
for i in $(seq 1 540); do
  curl -s -m 5 http://127.0.0.1:$PORT/v1/models | grep -q NemoChonk && { ready=1; break; }
  kill -0 $SPID 2>/dev/null || break
  [ $((i % 6)) = 0 ] && echo "[served_mem] waiting $((i*10)) s: $(grep -aE '^\[nemochonk\]|^warm_p0' $OUT/server.log | tail -1 | cut -c1-160)"
  sleep 10
done
if [ $ready = 1 ]; then
  echo "[served_mem] RES server ready after $(( $(date +%s) - t0 )) s"
  python $M/tools/served_bench.py --url http://127.0.0.1:$PORT --model $MODEL --rows-out $OUT/rows.jsonl \
    sweep --batch 1 --prompt 128 --out 128 --warmup 0 --repeats 1 2>&1 | tail -3 || rc=1
  sleep 2
  kill -INT $SPID 2>/dev/null; wait $SPID 2>/dev/null; SPID=
else
  echo "[served_mem] RES FAIL: server not ready (died or timed out after $(( $(date +%s) - t0 )) s)"
  grep -aE "Out of Memory|TT_FATAL|TT_THROW|does not fit" $OUT/server.log | head -5 | cut -c1-600
  rc=1
fi
# the startup reserve check raised: one measurement pass with the lead's lever (32 GDP snapshots, -0.21 GiB), the
# reserve itself unchanged, so the slot still yields the warm-up peaks (the default stays the lead's decision)
if [ $ready = 0 ] && grep -aq "KV pool does not fit" $OUT/server.log && [ -z "${NEMOCHONK_SNAPSHOTS:-}" ]; then
  echo "[served_mem] DRAM accounting of the failed start:"
  grep -aE "^\[nemochonk\] (mem|allocate caches|prefix caching|KV pool|DRAM free)|does not fit" $OUT/server.log | cut -c1-600
  echo "[served_mem] RES retry with NEMOCHONK_SNAPSHOTS=32 (measurement only)"
  SPID=; sleep 30
  export NEMOCHONK_SNAPSHOTS=32
  mv $OUT/server.log $OUT/server_snap64.log
  t0=$(date +%s)
  bash $M/serving/serve.sh > $OUT/server.log 2>&1 &
  SPID=$!
  for i in $(seq 1 540); do
    curl -s -m 5 http://127.0.0.1:$PORT/v1/models | grep -q NemoChonk && { ready=1; break; }
    kill -0 $SPID 2>/dev/null || break
    [ $((i % 6)) = 0 ] && echo "[served_mem] waiting $((i*10)) s: $(grep -aE '^\[nemochonk\]|^warm_p0' $OUT/server.log | tail -1 | cut -c1-160)"
    sleep 10
  done
  if [ $ready = 1 ]; then
    echo "[served_mem] RES (snapshots 32) server ready after $(( $(date +%s) - t0 )) s"
    python $M/tools/served_bench.py --url http://127.0.0.1:$PORT --model $MODEL --rows-out $OUT/rows.jsonl \
      sweep --batch 1 --prompt 128 --out 128 --warmup 0 --repeats 1 2>&1 | tail -3
    sleep 2
    kill -INT $SPID 2>/dev/null; wait $SPID 2>/dev/null; SPID=
  else
    echo "[served_mem] RES FAIL (snapshots 32): server not ready"
    grep -aE "Out of Memory|TT_FATAL|TT_THROW|does not fit" $OUT/server.log | head -5 | cut -c1-600
  fi
fi
echo "[served_mem] DRAM accounting (per bank; 8 banks per chip):"
grep -aE "^\[nemochonk\] (mem|allocate caches|prefix caching|KV pool|DRAM free)|Getting max_tokens_all_users|num_gpu_blocks|does not fit" $OUT/server.log | cut -c1-420
echo "[served_mem] worst peaks (GiB per chip over the phase's start state = what the phase needs free; per bank max alloc, min largest free):"
grep -aE "^\[nemochonk\] mem peak" $OUT/server.log | grep -v " 0 ops" | sed -E 's/.*mem peak (.*): ([0-9]+) ops, max alloc per bank ([0-9.]+) MB \(\+[0-9.]+ over the start = ([0-9.]+) GiB per chip.* at ([^)]*)\), min largest free ([0-9.]+) MB.*/\4 GiB over start, \3 MB max alloc, \6 MB min largest free, at \5: \1/' | sort -rn | head -12
W=$(grep -aE "^\[nemochonk\] mem peak (prefill_row|warm_p0_shapes|first prefill)" $OUT/server.log | grep -v " 0 ops" | sed -nE 's/.*over the start = ([0-9.]+) GiB per chip.*/\1/p' | sort -rn | head -1)
grep -aq "mem peak .* 0 ops" $OUT/server.log && echo "[served_mem] WARNING: some peaks saw 0 ops (hook not firing there)"
[ -n "$W" ] && echo "[served_mem] RES worst prefill peak over the start ${W} GiB per chip; x 1.15 = $(python3 -c "print(f'{$W * 1.15:.3f}')") GiB"
grep -aE "^\[nemochonk\] DRAM free per chip" $OUT/server.log | cut -c1-400
echo "[served_mem] out $OUT rc=$rc"
exit $rc
