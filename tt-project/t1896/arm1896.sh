#!/bin/bash
# tt-project/t1896/arm1896.sh <tag> <arms | collect | selftest>: one job of task 1896 (the voice-row substitution
# control) on yyz2-d30u08. It is the command that templates/broker-box/job.sh runs for tt-buddy's broker (no direct
# device job, no lock of our own; message id 5651).
# arms: a comma list, ONE transformer forward (forward 0) per arm, all in one process: D first and then any of
# sham R Z (job a1: D,sham,R,Z), or R0 / Z0 only (job a2: R0,Z0). Flash first + last + voice (ref2va), hedgehog
# seed 42, 243 frames, 1344x768, the six-forward schedule, one pass (MINIMAX_H3_LOWRES_STEPS=0), H3_SOL_ATTN=0, no warm
# clip, no decode. Six forwards in total over every job (<Q>/forwards.log); a tag runs once (out/<tag>/dump/started).
# Codes: 0 the dump is DONE; 7 no DONE and a stop was asked (preempted or out of time; nothing goes on from a
# checkpoint here: a started tag is used, send a NEW tag); 75 nothing opened; 6 failed.
# collect: only imports the driver under pytest --collect-only. selftest: the driver's flow with stand-ins
# (python drive1896.py), dump and ledger under out/selftest-<epoch>. Both with the devices hidden, no forward counted.
set -u
[ $# -eq 2 ] || { echo "arm1896: usage: arm1896.sh <tag> <arms | collect | selftest>: nothing opened"; exit 75; }
TAG=$1
WHAT=$2
[[ $TAG =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "arm1896: bad tag $TAG: nothing opened"; exit 75; }
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1896
S=/mnt/raid/smarton/fasth3-t1793
W=$T/tree-0ef5cfaa8ead
B=$T/build-a29b7b89691c
F=$S/flash
FULL=0ef5cfaa8ead29bf1e51078c78cf12f53c338ca8
IN=$T/t1870/in/hedgehog # task 1870's cell: read only
NOW=$(date +%s)
case $WHAT in
  collect) DEV=0 ARMS=D,sham,R,Z O=$Q/out/collect ;;
  selftest) DEV=0 ARMS=D,sham,R,Z O=$Q/out/selftest-$NOW ;;
  *) DEV=1 ARMS=$WHAT O=$Q/out/$TAG ;;
esac
D=$O/dump
LEDGER=$Q/forwards.log
[ $DEV = 1 ] || LEDGER=$O/forwards.log # collect and selftest never see the real ledger
arms_ok() { # the driver's own rule: no arm twice; D first and then any of sham R Z, or R0 / Z0 only
  [[ $1 =~ ^D(,(sham|R|Z)){0,3}$ || $1 =~ ^(R0|Z0)(,(R0|Z0))?$ ]] && [ -z "$(tr , '\n' <<< "$1" | sort | uniq -d)" ]
}
arms_ok "$ARMS" || { echo "arm1896: arms $ARMS: D first and then any of sham R Z, or R0 / Z0 only, none twice: nothing opened"; exit 75; }
used() { # the forwards in the ledger, counted as the driver counts them (lines that are not blank)
  local n
  n=$(grep -c '[^[:space:]]' "$LEDGER" 2> /dev/null)
  echo "${n:-0}"
}
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "arm1896: not yyz2-d30u08: nothing opened"; exit 75; }
for f in "$W/COMMIT" "$W/pytest.ini" "$B/build_Release/lib" "$T/venv/bin/python" "$Q/bin/drive1896.py" \
  "$Q/bin/drive1842.py" "$Q/bin/rows1896.py" "$Q/DEV.sha256" "$Q/in/R.npy" "$Q/in/D.npy" "$Q/in/D32.npy" \
  "$IN/prompt.txt" "$IN/first.png" "$IN/last.png" "$IN/voice.wav" "$F/ref2va_bf16" "$T/models/minimax-h3/vae"; do
  [ -e "$f" ] || { echo "arm1896: missing $f: nothing opened"; exit 75; }
done
[ "$(cat "$W/COMMIT")" = "$FULL" ] || { echo "arm1896: $W is not $FULL: nothing opened"; exit 75; }
(cd "$Q" && sha256sum -c --quiet DEV.sha256) || { echo "arm1896: the kit differs from DEV.sha256: nothing opened"; exit 75; }
mkdir -p "$O" "$Q/home" "$Q/cwd" "$T/tmp/job" || { echo "arm1896: mkdir failed: nothing opened"; exit 75; }
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $Q/bin/drive1896.py -k test_t1896"
DL=${BROKER_JOB_DEADLINE:-$((NOW + 540))}
cd "$Q/cwd" || { echo "arm1896: no $Q/cwd: nothing opened"; exit 75; }
run_env() { # run_env <mask assignment or empty> [NAME=VALUE ...] <command ...>: only in a subshell (`&` or a pipe), it execs
  local mask=$1
  shift
  # MINIMAX_H3_STEP_CACHE stays unset: the driver refuses it (the step cache would go around the forward hook)
  # shellcheck disable=SC2086 # $mask is one assignment or nothing
  exec env -i PATH="$T/venv/bin:/usr/local/bin:/usr/bin:/bin" HOME="$Q/home" TMPDIR="$T/tmp/job" \
    LANG=C.UTF-8 LD_LIBRARY_PATH="$B/build_Release/lib" TT_METAL_HOME="$B" TT_METAL_KERNEL_PATH="$W" \
    PYTHONPATH="$W:$B/ttnn:$B/tools" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE="$T/cache/jit" \
    TT_DIT_CACHE_DIR="$T/cache/dit" $mask MINIMAX_H3_MODEL_PATH="$T/models/minimax-h3" MINIMAX_H3_DYNAMIC_LENGTH=0 \
    LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 \
    MINIMAX_H3_AUDIO_T_SHARD=0 MINIMAX_H3_FLASH_PATH="$F" T1809_FLASH="$F" T1809_CELL=voice T1809_MODE=ref \
    T1809_FORWARDS=6 T1809_ROOT="$O" T1809_IN="$IN" T1809_ARM="$TAG" T1809_OVR= T1809_DEADLINE=$((DL - 40)) \
    T1809_SHA=0ef5cfaa8ead T1809_JOB="${BROKER_JOB_TAG:-$TAG}" T1809_CMP= T1870_BASE="$Q/bin/drive1842.py" \
    T1896_OUT="$D" T1896_ARMS="$ARMS" T1896_ROWS="$Q/in" T1896_LEDGER="$LEDGER" T1896_TREE="$FULL" "$@"
}
if [ "$WHAT" = collect ]; then # no device: the devices stay hidden, the driver is only imported
  # shellcheck disable=SC2086 # $PYT is a command line
  run_env TT_VISIBLE_DEVICES= nice -n 19 timeout -k 10 150 $PYT --collect-only -q 2>&1 | tail -n 6 | cut -c1-300
  exit "${PIPESTATUS[0]}"
fi
if [ "$WHAT" = selftest ]; then # no device: stand-ins for the pipeline and the forward, a ledger of its own
  run_env TT_VISIBLE_DEVICES= T1896_SELFTEST=1 nice -n 19 timeout -k 10 200 "$T/venv/bin/python" -u "$Q/bin/drive1896.py" 2>&1 |
    tail -n 8 | cut -c1-400
  exit "${PIPESTATUS[0]}"
fi
[ ! -e "$D/started" ] || { echo "arm1896: tag $TAG is used ($(head -c 60 "$D/started" | tr '\n' ' ')): take a new tag: nothing opened"; exit 75; }
NARMS=$(tr , '\n' <<< "$ARMS" | wc -l)
[ $(($(used) + NARMS)) -le 6 ] || { echo "arm1896: $(used) forwards in the ledger + $NARMS arms is over 6: nothing opened"; exit 75; }
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "arm1896: the devices are hidden here (not the broker's job): nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
else
  MASK=
fi
# shellcheck disable=SC2010 # the chip nodes are plain numbers
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { echo "arm1896: $N chips in /dev/tenstorrent, 32 wanted: nothing opened"; exit 75; }
left=$((DL - NOW - 15))
[ "$left" -ge 300 ] || { echo "arm1896: $left s left, 300 wanted: nothing opened"; exit 75; }
rm -f "$O/stop" "$O/stopped" "$O/failed"
RUNLOG=$O/run-$NOW.log
clk() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort | uniq -c | tr -s ' \n' ' '; }
echo "arm1896 $TAG (arms $ARMS: one forward each; ref, voice, seed 42) starts $(date -u +%FT%TZ): ledger $(used) of 6, load1 $(cut -d' ' -f1 /proc/loadavg), aiclk (count value) $(clk), $left s"
# shellcheck disable=SC2086 # $PYT is a command line
run_env "$MASK" nice -n 5 timeout --foreground -k 10 "$left" $PYT --timeout=$((left - 5)) > "$RUNLOG" 2>&1 &
PID=$!
trap 'touch "$O/stop"; kill -TERM $PID 2> /dev/null' TERM INT HUP
trap ':' PIPE
while kill -0 $PID 2> /dev/null; do
  sleep 20 &
  wait $! 2> /dev/null
  # shellcheck disable=SC2012 # a count of plain names
  echo "hb $(($(date +%s) - NOW)) s: $(ls "$D" 2> /dev/null | wc -l) dump files; $(tail -n 1 "$RUNLOG" 2> /dev/null | cut -c1-140)"
done
wait $PID
rc=$?
echo "--- first error lines of $RUNLOG"
grep -n -m 5 -E "Error|Traceback|FAILED|refus" "$RUNLOG" | cut -c1-300
echo "--- last 20 lines"
tail -n 20 "$RUNLOG" | cut -c1-300
echo "arm1896 $TAG: pytest rc $rc after $(($(date +%s) - NOW)) s; ledger $(used) of 6; load1 $(cut -d' ' -f1 /proc/loadavg), aiclk (count value) $(clk)"
# the base driver writes $O/stopped on the normal path too (its Stop ends the request): it says nothing here
if [ -e "$D/DONE" ]; then
  echo "arm1896 $TAG: DONE ($(tr '\n' ' ' < "$D/DONE"))"
  exit 0
fi
if [ -e "$O/stop" ]; then
  echo "arm1896 $TAG: no DONE, a stop was asked (preempted or out of time); the tag is $([ -e "$D/started" ] && echo used || echo "not started")"
  exit 7
fi
echo "arm1896 $TAG: no DONE: failed; the tag is $([ -e "$D/started" ] && echo used || echo "not started")"
exit 6
