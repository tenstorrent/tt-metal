#!/bin/bash
# tt-project/t1906/box/r1906.sh <job> <plan file> <fl|ref> <flash|lightx2v|erosmax>: one timing job of task 1906 on
# yyz2-d30u08: the same plan (inputs, seeds) run twice in one broker job, one process per device parameter set:
#   first    `proposed` (the default; the set the serving project proposed for H3: FABRIC_1D_RING, 8192 B fabric packet
#            payload, l1_small 65536, a 640 MiB trace region) or, with a 5th argument `tree`, the tree's own 4x8 row
#            (the same without a trace region; job fl2 ran that)
#   serving  the serving worker's values (the fabric's default 4352 B payload, l1_small 32768, a 640 MiB trace region)
# The broker kit runs it (templates/broker-box/send.sh -> job.sh -> quiet.sh job -> this); it opens the device only
# inside that broker job. Tree c1386094baad over build a29b7b89691c, 10 s 1344x768, the switches serving sets
# (drive1906.py, from task 1901's r1901.sh). `ref lightx2v` is the voice path: the ref2v 4-step adapter, voice split off.
# Then the kit's fresh rows per set and the clip digests of the two sets side by side.
# Codes: 0 all clips of both sets; 7 a set stopped on time (rows so far are kept); 75 nothing opened.
set -u
T=/mnt/raid/smarton/fasth3-d30u08
K=$T/t1906 W=$T/tree-c1386094baad B=$T/build-a29b7b89691c F=/mnt/raid/smarton/fasth3-t1793/flash
JOB=${1:?job name} PLAN=$K/${2:?plan file} MODE=${3:?fl or ref} MODEL=${4:?flash, lightx2v or erosmax} FIRST=${5:-proposed}
case $FIRST in proposed) FMESH=proposed ;; tree) FMESH= ;; *) echo "r1906: first set $FIRST: proposed or tree"; exit 75 ;; esac
AD=$T/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
ADR=$T/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
V1T=$T/models/v1/v1t.safetensors UP=$T/models/upscaler/upscaler.safetensors
[ "$MODE" != ref ] || AD=$ADR
case $MODEL in
  flash) need="$F" mextra="MINIMAX_H3_FLASH_PATH=$F T1809_FLASH=$F" ;;
  lightx2v) need="$AD" mextra="T1901_ADAPTER=$AD MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0" ;;
  erosmax) need="$V1T $UP"
    mextra="H3_TRANSFORMER_LAYOUT=comfy_pruned H3_TRANSFORMER_FILE=$V1T H3_SOL_ATTN=0 H3_VAE_TILE_OVERLAP=32 MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi MINIMAX_H3_LOWRES_UPSCALER=$UP" ;;
  *) echo "r1906: model $MODEL: flash, lightx2v or erosmax"; exit 75 ;;
esac
JOB=${JOB//[!A-Za-z0-9._-]/}
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "r1906: host $(hostname -s) is not yyz2-d30u08: nothing opened"; exit 75; }
for f in "$PLAN" $K/drive1906.py $K/stage_marks.py $K/fresh_rows.py $W/COMMIT $W/pytest.ini $B/build_Release/lib $need; do
  [ -e "$f" ] || { echo "r1906: $f is missing: nothing opened"; exit 75; }
done
case $MODE in
  fl) extra="T1809_FORWARDS=4" ;;
  ref) extra="MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 T1809_FORWARDS=4 MINIMAX_H3_AUDIO_T_SHARD=0" ;;
  *) echo "r1906: mode $MODE: fl or ref"; exit 75 ;;
esac
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "r1906: the devices are hidden from this shell; nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
else MASK=; fi
now=$(date +%s)
left=$((${BROKER_JOB_DEADLINE:-$((now + 560))} - now - 8))
[ $left -le 560 ] || left=560
[ $left -ge 400 ] || { echo "r1906: $left s left of the budget, two sets need 400: nothing opened"; exit 75; }
END=$((now + left - 30)) SHA=$(cut -c1-12 $W/COMMIT)
mkdir -p $K/out $K/jobs $K/cwd $K/home $T/tmp/job || exit 75
aiclk() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' '; }
echo "r1906 $JOB: tree $SHA build $(basename $B) mode $MODE model $MODEL first set $FIRST plan $(basename $PLAN) left $left s load1 $(cut -d' ' -f1 /proc/loadavg) aiclk $(aiclk)quiet ${QUIET_SH:+yes}"
cd $K/cwd || exit 75
CH=
trap 'echo "r1906: asked to end: SIGTERM to the run (pid $CH)"; STOP=1; [ -z "$CH" ] || kill -TERM $CH 2> /dev/null' TERM INT HUP
STOP=0 worst=0

one() { # one <set name> <T1901_MESH value> <deadline epoch>: one process, one mesh open
  local set=$1 mesh=$2 dl=$3 t0 o log rc i=0 span
  t0=$(date +%s) o=$K/out/$JOB-$set log=$K/jobs/$JOB-$set.log
  span=$((dl - t0 + 30))
  [ ! -e $o ] || mv $o $o.old-$now
  mkdir -p $o
  echo "r1906 $JOB set $set: start at $((t0 - now)) s, $((dl - t0)) s to its deadline, load1 $(cut -d' ' -f1 /proc/loadavg) aiclk $(aiclk)"
  env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$K/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
    LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit $MASK \
    MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 $extra \
    $mextra T1901_MODEL=$MODEL T1901_MESH=$mesh T1809_ROOT=$o T1809_MODE=$MODE T1809_ARM=$JOB-$set T1901_PLAN=$PLAN \
    T1809_DEADLINE=$dl T1906_FIRST_NEED=70 T1809_SHA=$SHA T1809_JOB=${BROKER_JOB_TAG:-$JOB} \
    QUIET_SH=${QUIET_SH:-} QUIET_DIR=${QUIET_DIR:-} QUIET_TAG=${QUIET_TAG:-} \
    nice -n 5 timeout --foreground -k 10 $((span + 25)) $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest \
    -sv -p no:cacheprovider $K/drive1906.py -k test_t1901 --timeout=$((span + 20)) > $log 2>&1 &
  CH=$!
  while kill -0 $CH 2> /dev/null; do # a line every 20 s: the broker reaps a job that is silent for 300 s
    sleep 5 &
    wait $!
    i=$((i + 1))
    [ $((i % 4)) -ne 0 ] || echo "hb $(($(date +%s) - now)) s $set load1 $(cut -d' ' -f1 /proc/loadavg): $(tail -n 1 $log 2> /dev/null | tr -d '\r' | cut -c1-120)"
  done
  wait $CH
  rc=$?
  CH=
  echo "r1906 $JOB set $set: run ended rc $rc after $(($(date +%s) - t0)) s (at $(($(date +%s) - now)) s of the job); load1 $(cut -d' ' -f1 /proc/loadavg) aiclk $(aiclk); log $log"
  grep -a -E 'T1901 (LOAD|STOP|FAILED|TRACE|WATCH)' $log | cut -c1-700 | tail -n 8
  [ ! -s $o/results.jsonl ] || $T/venv/bin/python -I $K/fresh_rows.py $o/results.jsonl 2>&1 | cut -c1-240
  if [ -e $o/done ]; then return 0; fi
  if [ -e $o/stopped ]; then echo "r1906 set $set: $(head -c 200 $o/stopped)"; [ $worst -ne 0 ] || worst=7; return 7; fi
  tail -n 20 $log | cut -c1-300
  [ $rc -ne 0 ] || rc=6
  worst=$rc
  return $rc
}

# The second set keeps 215 s: about 80 s of load, 70 s for its first clip, the timed clips and the close.
one $FIRST "$FMESH" $((END - 215))
[ $STOP -eq 1 ] || one serving serving $END
trap - TERM INT HUP
$T/venv/bin/python -I - $K/out/$JOB-$FIRST/results.jsonl $K/out/$JOB-serving/results.jsonl $FIRST << 'E' 2>&1 | cut -c1-240
import json, os, sys
rows = []
for path in sys.argv[1:3]:
    rows.append({(r.get("tag"), r.get("seed")): r for r in map(json.loads, open(path))} if os.path.isfile(path) else {})
for key in sorted(set(rows[0]) | set(rows[1]), key=str):
    a, b = rows[0].get(key, {}), rows[1].get(key, {})
    same = lambda f: "missing" if not (a.get(f) and b.get(f)) else "equal" if a[f] == b[f] else "DIFFER"
    print(f"SETS {key[0]} seed {key[1]}: wall {sys.argv[3]} {a.get('wall_s')} serving {b.get('wall_s')} s; frames {same('sha')} "
          f"({a.get('sha')} / {b.get('sha')}); sound {same('sound_sha')}")
E
echo "r1906 $JOB: ended after $(($(date +%s) - now)) s, code $worst"
[ $worst -ne 0 ] || [ $STOP -eq 0 ] || worst=7
exit $worst
