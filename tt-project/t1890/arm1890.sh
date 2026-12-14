#!/bin/bash
# t1890 arm on yyz2-d30u08 (run by the broker-box job.sh, or with `collect` for an import check with devices hidden).
#   arm1890.sh <arm> [collect]     arm: t6 = first + last, no voice (fl2va_bf16); v6 = first + last + voice (ref2va_bf16)
#   v6s = v6 with the text + sound sink (text_indices and both sound spans) in place of the prefix sink, rig patch only
# One clip of the hedgehog case (seed 42, 243 frames, 1344x768, Flash at 6 forwards) under schedule S with the dumps of
# drive1890.py. Modelled on the voice packet's arm1870.sh: same tree, build, weights, inputs and base driver.
# Codes: 0 done, 7 stopped on time, 75 nothing opened, 6 failed.
set -u
ARM=${1:?arm}; WHAT=${2:-run}
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1890; S=/mnt/raid/smarton/fasth3-t1793
W=$T/tree-bd5ff4ccf50e; B=$T/build-a29b7b89691c; F=$S/flash
FULL=bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae
CELL=hedgehog FORW=6 SINK=
case $ARM in
  t6) MODE=fl EDGE=45 ;;
  v6) MODE=ref EDGE=47 ;;
  v6s) MODE=ref EDGE=47 SINK="T1890_SINK=text_audio T1890_SINK_FILE=$Q/in/sink-text_audio-v6.npy" ;;  # part C: text + sound sink
  *) echo "unknown arm $ARM: nothing opened"; exit 75 ;;
esac
O=$Q/out/$ARM; D=$O/dump; IN=$Q/in/$CELL
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "not yyz2-d30u08: nothing opened"; exit 75; }
for f in "$W/COMMIT" "$W/pytest.ini" "$B/build_Release/lib" "$T/venv/bin/python" "$Q/bin/drive1890.py" \
  "$Q/bin/drive1842.py" "$Q/DEV.sha256" "$IN/prompt.txt" "$IN/first.png" "$IN/last.png" "$IN/voice.wav" \
  "$F/ref2va_bf16" "$F/fl2va_bf16" "$T/models/minimax-h3/vae"; do
  [ -e "$f" ] || { echo "missing $f: nothing opened"; exit 75; }
done
[ "$(cat "$W/COMMIT")" = $FULL ] || { echo "tree is not $FULL: nothing opened"; exit 75; }
[ -z "$SINK" ] || [ -e "$Q/in/sink-text_audio-v6.npy" ] || { echo "missing the sink file: nothing opened"; exit 75; }
(cd "$Q" && sha256sum -c --quiet DEV.sha256) || { echo "staged files differ from DEV.sha256: nothing opened"; exit 75; }
mkdir -p "$O" "$Q/home" "$Q/cwd" "$T/tmp/job" || exit 75
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $Q/bin/drive1890.py -k test_t1890"
NOW=$(date +%s); DL=${BROKER_JOB_DEADLINE:-$((NOW + 540))}
cd "$Q/cwd" || exit 75
run_env() {
  local mask=$1; shift
  exec env -i PATH="$T/venv/bin:/usr/local/bin:/usr/bin:/bin" HOME="$Q/home" TMPDIR="$T/tmp/job" \
    LANG=C.UTF-8 LD_LIBRARY_PATH="$B/build_Release/lib" TT_METAL_HOME="$B" TT_METAL_KERNEL_PATH="$W" \
    PYTHONPATH="$W:$B/ttnn:$B/tools" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE="$T/cache/jit" \
    TT_DIT_CACHE_DIR="$T/cache/dit" $mask MINIMAX_H3_MODEL_PATH="$T/models/minimax-h3" MINIMAX_H3_DYNAMIC_LENGTH=0 \
    LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_LOWRES_STEPS=0 \
    H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=2 H3_SOL_DENSE_LAYERS=2 T1882_EDGE_LAST=2 \
    MINIMAX_H3_FLASH_PATH="$F" T1809_FLASH="$F" T1809_CELL=voice T1809_ROOT="$O" T1809_IN="$IN" T1809_MODE=$MODE \
    T1809_ARM="$ARM" T1809_OVR= T1809_DEADLINE=$((DL - 40)) T1809_SHA=bd5ff4ccf50e T1809_JOB="${BROKER_JOB_TAG:-$ARM}" \
    T1809_CMP= T1809_FORWARDS=$FORW T1890_BASE="$Q/bin/drive1842.py" T1890_DUMP="$D" T1890_SHA=$FULL \
    T1890_BUILD=7521c0d87053 T1890_FORWARD=3 T1890_INTERIOR=2 T1890_EDGE=$EDGE $SINK "$@"
}
if [ "$WHAT" = collect ]; then
  run_env TT_VISIBLE_DEVICES= nice -n 19 timeout -k 10 150 $PYT --collect-only -q 2>&1 | tail -n 6 | cut -c1-300
  exit "${PIPESTATUS[0]}"
fi
[ ! -e "$D/DONE" ] || { echo "arm $ARM: DONE already: nothing opened"; exit 0; }
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "devices are hidden here: nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
else
  MASK=
fi
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "$N chips, not 32: nothing opened"; exit 75; }
left=$((DL - NOW - 15)); [ "$left" -ge 300 ] || { echo "only $left s left: nothing opened"; exit 75; }
rm -f "$O/stop" "$O/stopped" "$O/failed"
RUNLOG=$O/run-$NOW.log
clk() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort | uniq -c | tr -s ' \n' ' '; }
echo "arm $ARM (task 1890, schedule S capture) starts $(date -u +%FT%TZ): load1 $(cut -d' ' -f1 /proc/loadavg), aiclk (count value) $(clk), $left s"
run_env "$MASK" nice -n 5 timeout --foreground -k 10 "$left" $PYT --timeout=$((left - 5)) > "$RUNLOG" 2>&1 &
PID=$!
trap 'touch "$O/stop"; kill -TERM $PID 2> /dev/null' TERM INT HUP
trap ':' PIPE
while kill -0 $PID 2> /dev/null; do
  sleep 20 &
  wait $! 2> /dev/null
  echo "hb $(($(date +%s) - NOW)) s: $(ls "$D" 2> /dev/null | wc -l) dump files; $(tail -n 1 "$RUNLOG" 2> /dev/null | cut -c1-140)"
done
wait $PID; rc=$?
echo "--- first error lines of $RUNLOG"; grep -n -m 5 -E "Error|Traceback|FAILED|refus" "$RUNLOG" | cut -c1-300
echo "--- T1890 lines"; grep -E "T1890 (capture|finish|roles|sol request|dump error)" "$RUNLOG" | tail -n 16 | cut -c1-400
echo "--- last 20 lines"; tail -n 20 "$RUNLOG" | cut -c1-300
echo "arm $ARM: pytest rc $rc after $(($(date +%s) - NOW)) s; load1 $(cut -d' ' -f1 /proc/loadavg), aiclk (count value) $(clk)"
[ ! -e "$D/DONE" ] || exit 0
if [ -e "$O/stopped" ] || [ -e "$O/stop" ]; then exit 7; fi
exit 6
