#!/bin/bash
# tt-project/t1870/arm1870.sh <arm> [collect]: one arm of task 1870 on yyz2-d30u08. It is the command that
# templates/broker-box/job.sh runs for tt-buddy's broker (no direct device job, no lock of our own; message id 5651).
# Arms: v6 v4 = first + last + voice (ref2va) at 6 and 4 forwards; t6 t4 = the twin with no voice (first + last);
# p6 = the prompt-form arm of FastH3's own (the base card's tagged prompt form), 6 forwards, with the voice.
# Every arm: seed 42 (<arm>s43, <arm>s44: seed 43 or 44, arms v6 t6 v4 t4), 243 frames, 1344x768, one pass (MINIMAX_H3_LOWRES_STEPS=0), H3_SOL_ATTN=0, one untimed clip
# of seed 41 first. Codes: 0 the dump is DONE; 7 stopped on time (send again, it starts the arm's clip again);
# 75 nothing opened; 6 failed. `collect` only imports the driver under pytest --collect-only with the devices masked.
set -u
ARM=${1:?arm}
WHAT=${2:-run}
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1870
S=/mnt/raid/smarton/fasth3-t1793
W=$T/tree-bd5ff4ccf50e
B=$T/build-a29b7b89691c
F=$S/flash
FULL=bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae
CELL=hedgehog MODE=ref FORW=6 RGB=0 # RGB=1: the same latent once more through the device VAE as float RGB
SEED=42 KIND=$ARM # <arm>s43 and <arm>s44: the same arm at seed 43 or 44 (v6 t6 v4 t4 only; no RGB decode)
case $ARM in
  [vt][64]s43) SEED=43 KIND=${ARM%s43} ;;
  [vt][64]s44) SEED=44 KIND=${ARM%s44} ;;
esac
case $KIND in
  v6) [ $SEED != 42 ] || RGB=1 ;;
  t6) MODE=fl; [ $SEED != 42 ] || RGB=1 ;;
  v4) FORW=4 ;;
  t4) MODE=fl FORW=4 ;;
  p6) CELL=hedgehog-tagged ;;
  *) echo "arm1870: no arm $ARM"; exit 2 ;;
esac
O=$Q/out/$ARM
D=$O/dump
IN=$Q/in/$CELL
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "arm1870: not yyz2-d30u08: nothing opened"; exit 75; }
for f in "$W/COMMIT" "$W/pytest.ini" "$B/build_Release/lib" "$T/venv/bin/python" "$Q/bin/drive1870.py" \
  "$Q/bin/drive1842.py" "$Q/DEV.sha256" "$IN/prompt.txt" "$IN/first.png" "$IN/last.png" "$IN/voice.wav" \
  "$F/ref2va_bf16" "$F/fl2va_bf16" "$T/models/minimax-h3/vae"; do
  [ -e "$f" ] || { echo "arm1870: missing $f: nothing opened"; exit 75; }
done
[ "$(cat "$W/COMMIT")" = $FULL ] || { echo "arm1870: $W is not $FULL: nothing opened"; exit 75; }
(cd "$Q" && sha256sum -c --quiet DEV.sha256) || { echo "arm1870: the kit differs from DEV.sha256: nothing opened"; exit 75; }
mkdir -p "$O" "$Q/home" "$Q/cwd" "$T/tmp/job" || exit 75
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $Q/bin/drive1870.py -k test_t1870"
NOW=$(date +%s)
DL=${BROKER_JOB_DEADLINE:-$((NOW + 540))}
cd "$Q/cwd" || exit 75
run_env() { # run_env <mask assignment or empty> <command ...>: only in a subshell (`&` or a pipe), it execs
  local mask=$1
  shift
  exec env -i PATH="$T/venv/bin:/usr/local/bin:/usr/bin:/bin" HOME="$Q/home" TMPDIR="$T/tmp/job" \
    LANG=C.UTF-8 LD_LIBRARY_PATH="$B/build_Release/lib" TT_METAL_HOME="$B" TT_METAL_KERNEL_PATH="$W" \
    PYTHONPATH="$W:$B/ttnn:$B/tools" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE="$T/cache/jit" \
    TT_DIT_CACHE_DIR="$T/cache/dit" $mask MINIMAX_H3_MODEL_PATH="$T/models/minimax-h3" MINIMAX_H3_DYNAMIC_LENGTH=0 \
    LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
    MINIMAX_H3_FLASH_PATH="$F" T1809_FLASH="$F" T1809_CELL=voice T1809_ROOT="$O" T1809_IN="$IN" T1809_MODE=$MODE \
    T1809_ARM="$ARM" T1809_OVR= T1809_DEADLINE=$((DL - 40)) T1809_SHA=bd5ff4ccf50e T1809_JOB="${BROKER_JOB_TAG:-$ARM}" \
    T1809_CMP= T1809_FORWARDS=$FORW T1870_BASE="$Q/bin/drive1842.py" T1870_DUMP="$D" T1870_SHA=$FULL \
    T1870_BUILD=7521c0d87053 T1870_RGB=$RGB T1870_SEED=$SEED "$@"
}
if [ "$WHAT" = collect ]; then # no device: the devices stay hidden, the driver is only imported
  run_env TT_VISIBLE_DEVICES= nice -n 19 timeout -k 10 150 $PYT --collect-only -q 2>&1 | tail -n 6 | cut -c1-300
  exit "${PIPESTATUS[0]}"
fi
[ ! -e "$D/DONE" ] || { echo "arm $ARM: the dump is DONE already: nothing opened"; exit 0; }
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "arm1870: the devices are hidden here (not the broker's job): nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
else
  MASK=
fi
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { echo "arm1870: $N chips in /dev/tenstorrent, 32 wanted: nothing opened"; exit 75; }
left=$((DL - NOW - 15))
[ "$left" -ge 300 ] || { echo "arm1870: $left s left, 300 wanted: nothing opened"; exit 75; }
rm -f "$O/stop" "$O/stopped" "$O/failed"
RUNLOG=$O/run-$NOW.log
clk() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort | uniq -c | tr -s ' \n' ' '; }
echo "arm $ARM ($MODE, $FORW forwards, seed $SEED, cell $CELL) starts $(date -u +%FT%TZ): load1 $(cut -d' ' -f1 /proc/loadavg), aiclk (count value) $(clk), $left s"
run_env "$MASK" nice -n 5 timeout --foreground -k 10 "$left" $PYT --timeout=$((left - 5)) > "$RUNLOG" 2>&1 &
PID=$!
trap 'touch "$O/stop"; kill -TERM $PID 2> /dev/null' TERM INT HUP
trap ':' PIPE
while kill -0 $PID 2> /dev/null; do
  sleep 20 &
  wait $! 2> /dev/null
  echo "hb $(($(date +%s) - NOW)) s: $(ls "$D" 2> /dev/null | wc -l) dump files; $(tail -n 1 "$RUNLOG" 2> /dev/null | cut -c1-140)"
done
wait $PID
rc=$?
echo "--- first error lines of $RUNLOG"
grep -n -m 5 -E "Error|Traceback|FAILED|refus" "$RUNLOG" | cut -c1-300
echo "--- last 20 lines"
tail -n 20 "$RUNLOG" | cut -c1-300
echo "arm $ARM: pytest rc $rc after $(($(date +%s) - NOW)) s; load1 $(cut -d' ' -f1 /proc/loadavg), aiclk (count value) $(clk)"
[ ! -e "$D/DONE" ] || exit 0
if [ -e "$O/stopped" ] || [ -e "$O/stop" ]; then exit 7; fi
exit 6
