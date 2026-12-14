#!/bin/bash
# t1897 device fixture on yyz2-d30u08 (run by the broker-box job.sh, or with `collect` for an import check with
# devices hidden).
#   arm1897.sh [collect]
# One 4x8 mesh open by fix1897.py: the Sol route constants moved in place between the prefix sink and explicit sink
# block sets, and the route program on task 1890's saved device means (arms v6 and v6s). No weights, no render, no
# transformer. Modelled on t1890/arm1890.sh: same build, venv and environment, less the model and render variables.
# Then, when 150 s or more are left, the branch's own device test of a named sink (its result is the INTREE line).
# Codes: 0 done (pytest passed and out/fix.json is there, whatever its rows say), 7 stopped on time, 75 nothing
# opened, 6 failed.
set -u
WHAT=${1:-run}
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1897
W=$Q/tree; B=$T/build-a29b7b89691c
FULL=4fad409bc6e82be66d6f297c5d3a86d8dc178448
O=$Q/out; P=f3-k002-
V6=$T/t1890/out/v6/dump; V6S=$T/t1890/out/v6s/dump; SINK=$T/t1890/in/sink-text_audio-v6.npy
case $WHAT in
  run | collect) ;;
  *) echo "unknown action $WHAT: nothing opened"; exit 75 ;;
esac
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "not yyz2-d30u08: nothing opened"; exit 75; }
FILES="$W/COMMIT $W/pytest.ini $W/conftest.py $B/build_Release/lib $T/venv/bin/python $Q/bin/fix1897.py $SINK"
FILES="$FILES $V6/${P}qbar.u16.npy $V6/${P}kc.u16.npy"
for d in "$V6" "$V6S"; do
  FILES="$FILES $d/meta.json $d/${P}mask.bits.npy"
  for k in base q_full ones shsel const_or valid_blocks geo full_cols sink_cols prefix_rows; do
    FILES="$FILES $d/${P}const-$k.npy"
  done
done
for f in $FILES; do
  [ -e "$f" ] || { echo "missing $f: nothing opened"; exit 75; }
done
[ "$(cat "$W/COMMIT")" = $FULL ] || { echo "tree is not $FULL: nothing opened"; exit 75; }
if [ -e "$Q/DEV.sha256" ]; then
  (cd "$Q" && sha256sum -c --quiet DEV.sha256) || { echo "staged files differ from DEV.sha256: nothing opened"; exit 75; }
fi
mkdir -p "$O" "$Q/home" "$Q/cwd" "$T/tmp/job" || exit 75
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $Q/bin/fix1897.py -k test_t1897"
# The candidate's own device test of a named sink (synthetic Q and K, no files): a second step when time is left.
INT=($T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider
  $W/models/tt_dit/tests/models/minimax_h3/test_sol_prepass_minimax_h3.py
  -k "(test_sol_prepass_named_sink_in_place or (test_sol_prepass_new_length_in_place and named_sink)) and 4x8sp1")
NOW=$(date +%s); DL=${BROKER_JOB_DEADLINE:-$((NOW + 540))}
cd "$Q/cwd" || exit 75
run_env() {
  local mask=$1; shift
  exec env -i PATH="$T/venv/bin:/usr/local/bin:/usr/bin:/bin" HOME="$Q/home" TMPDIR="$T/tmp/job" \
    LANG=C.UTF-8 LD_LIBRARY_PATH="$B/build_Release/lib" TT_METAL_HOME="$B" TT_METAL_KERNEL_PATH="$W" \
    PYTHONPATH="$W:$B/ttnn:$B/tools" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE="$T/cache/jit" \
    TT_DIT_CACHE_DIR="$T/cache/dit" $mask T1897_OUT="$O/fix.json" T1897_V6="$V6" T1897_V6S="$V6S" \
    T1897_SINK="$SINK" T1897_TRACE="${T1897_TRACE:-1}" T1897_SHA=$FULL T1897_DEADLINE=$((DL - 45)) "$@"
}
if [ "$WHAT" = collect ]; then
  run_env TT_VISIBLE_DEVICES= nice -n 19 timeout -k 10 150 $PYT --collect-only -q 2>&1 | tail -n 6 | cut -c1-300
  rc=${PIPESTATUS[0]}
  run_env TT_VISIBLE_DEVICES= nice -n 19 timeout -k 10 150 "${INT[@]}" --collect-only -q 2>&1 | tail -n 6 | cut -c1-300
  rc2=${PIPESTATUS[0]}
  echo "collect rc $rc and $rc2"
  [ "$rc" = 0 ] && [ "$rc2" = 0 ]
  exit
fi
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "devices are hidden here: nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
else
  MASK=
fi
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "$N chips, not 32: nothing opened"; exit 75; }
left=$((DL - NOW - 15)); [ "$left" -ge 240 ] || { echo "only $left s left: nothing opened"; exit 75; }
rm -f "$O/fix.json" "$O/fix.json.tmp" "$O/stop"
RUNLOG=$O/run-$NOW.log
rows() { grep -a -c '^ROW ' "$RUNLOG" 2> /dev/null; }
echo "t1897 fixture starts $(date -u +%FT%TZ): load1 $(cut -d' ' -f1 /proc/loadavg), $left s"
run_env "$MASK" nice -n 5 timeout --foreground -k 10 "$left" $PYT --timeout=$((left - 5)) > "$RUNLOG" 2>&1 &
PID=$!
trap 'touch "$O/stop"; kill -TERM $PID 2> /dev/null' TERM INT HUP
trap ':' PIPE
while kill -0 $PID 2> /dev/null; do
  sleep 20 &
  wait $! 2> /dev/null
  echo "hb $(($(date +%s) - NOW)) s: $(rows) rows; $(tail -n 1 "$RUNLOG" 2> /dev/null | cut -c1-140)"
done
wait $PID; rc=$?
echo "--- last 30 lines of $RUNLOG"; tail -n 30 "$RUNLOG" | cut -c1-300
echo "--- ROW and LIB lines"; grep -a -E '^(ROW|LIB) ' "$RUNLOG"
echo "t1897 fixture: pytest rc $rc after $(($(date +%s) - NOW)) s; $(rows) rows, $(grep -a -c '^ROW .*"ok": false' "$RUNLOG") not ok; load1 $(cut -d' ' -f1 /proc/loadavg)"
if [ -e "$O/stop" ] || [ "$rc" = 124 ] || [ "$rc" = 137 ]; then exit 7; fi
if [ "$rc" != 0 ] || [ ! -e "$O/fix.json" ]; then exit 6; fi
left=$((DL - $(date +%s) - 15))
if [ "$left" -lt 150 ]; then echo "INTREE not run: only $left s left"; exit 0; fi
INLOG=$O/intree-$NOW.log
run_env "$MASK" nice -n 5 timeout --foreground -k 10 "$left" "${INT[@]}" --timeout=$((left - 5)) > "$INLOG" 2>&1 &
PID=$!
while kill -0 $PID 2> /dev/null; do
  sleep 20 &
  wait $! 2> /dev/null
  echo "hb $(($(date +%s) - NOW)) s: in-tree test; $(tail -n 1 "$INLOG" 2> /dev/null | cut -c1-140)"
done
wait $PID; irc=$?
echo "--- last 25 lines of $INLOG"; tail -n 25 "$INLOG" | cut -c1-300
echo "INTREE rc $irc: $(grep -a -E '(passed|failed|error|skipped|deselected).* in [0-9.]+s' "$INLOG" | tail -n 1 | cut -c1-200)"
if [ -e "$O/stop" ] || [ "$irc" = 124 ] || [ "$irc" = 137 ]; then exit 7; fi
# 0 passed, 1 a test failed, 4 and 5 nothing ran: the mesh was closed (or never opened). Any other end may have left it open.
case $irc in 0 | 1 | 4 | 5) exit 0 ;; esac
exit 6
