#!/bin/bash
# tt-project/t1870/arm1870p.sh <tag> <D,R | collect | selftest | selfbreak1 | selfbreak2 | selfbreak3>: the one job
# of task 1870's bound D and R pair (contract: ltx-rt-mac note 9309bb51d2fda920) on yyz2-d30u08, run by the broker
# kit's job.sh. Flash first + last + voice (ref2va), hedgehog seed 42, 243 frames 1344x768, tree 0ef5cfaa8ead, Sol
# off, the set-up of jobs 259 and 265: one transformer forward per arm at forward 0, no scheduler step, no decode,
# no clip. Two forwards in total (<Q>/forwards-p.log, a new ledger: the six-forward ledger of task 1896 is not
# opened or written); a tag runs once (out/<tag>/dump/started).
# Codes: 0 the dump is DONE; 7 no DONE and a stop was asked (preempted or out of time; nothing goes on from a
# stopped tag: no second job is sent); 6 failed; 75 nothing opened.
# collect: pytest --collect-only of the driver. selftest / selfbreak<n>: the driver's own flow with stand-ins
# (python drive1870p.py), dump and ledger under out/<what>-<epoch>. All with the devices hidden, no forward counted.
set -u
[ $# -eq 2 ] || { echo "arm1870p: usage: arm1870p.sh <tag> <D,R | collect | selftest | selfbreak1|2|3>: nothing opened"; exit 75; }
TAG=$1
WHAT=$2
[[ $TAG =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "arm1870p: bad tag $TAG: nothing opened"; exit 75; }
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1870/p
OLD_LEDGER=$T/t1896/forwards.log # jobs 259 and 265: named in the record, never opened here
PARENT=cfce12888e58c3c4ad3cd104fcbef91d12ac13e3 # the tree commit's parent
S=/mnt/raid/smarton/fasth3-t1793
W=$T/tree-0ef5cfaa8ead
B=$T/build-a29b7b89691c
F=$S/flash
FULL=0ef5cfaa8ead29bf1e51078c78cf12f53c338ca8
IN=$T/t1870/in/hedgehog # task 1870's cell: read only
NOW=$(date +%s)
case $WHAT in
  collect) DEV=0 ARMS=D,R O=$Q/out/collect ;;
  selftest | selfbreak[123]) DEV=0 ARMS=D,R O=$Q/out/$WHAT-$NOW ;;
  *) DEV=1 ARMS=$WHAT O=$Q/out/$TAG ;;
esac
D=$O/dump
LEDGER=$Q/forwards-p.log
[ $DEV = 1 ] || LEDGER=$O/forwards.log # collect and selftest never see the real ledger
[ "$ARMS" = D,R ] || { echo "arm1870p: arms $ARMS: exactly D,R: nothing opened"; exit 75; }
used() { # the forwards in the ledger, counted as the driver counts them (lines that are not blank)
  local n
  n=$(grep -c '[^[:space:]]' "$LEDGER" 2> /dev/null)
  echo "${n:-0}"
}
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "arm1870p: not yyz2-d30u08: nothing opened"; exit 75; }
for f in "$W/COMMIT" "$W/pytest.ini" "$B/build_Release/lib" "$T/venv/bin/python" "$Q/bin/drive1870p.py" "$Q/bin/drive1896.py" \
  "$Q/bin/drive1842.py" "$Q/bin/arm1870p.sh" "$Q/DEV.sha256" "$Q/in/R.npy" "$Q/in/D.npy" "$Q/in/D32.npy" \
  "$IN/prompt.txt" "$IN/first.png" "$IN/last.png" "$IN/voice.wav" "$F/ref2va_bf16" "$T/models/minimax-h3/vae"; do
  [ -e "$f" ] || { echo "arm1870p: missing $f: nothing opened"; exit 75; }
done
[ "$(cat "$W/COMMIT")" = "$FULL" ] || { echo "arm1870p: $W is not $FULL: nothing opened"; exit 75; }
(cd "$Q" && sha256sum -c --quiet DEV.sha256) || { echo "arm1870p: the kit differs from DEV.sha256: nothing opened"; exit 75; }
mkdir -p "$O" "$Q/home" "$Q/cwd" "$T/tmp/job" || { echo "arm1870p: mkdir failed: nothing opened"; exit 75; }
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $Q/bin/drive1870p.py -k test_t1870p"
DL=${BROKER_JOB_DEADLINE:-$((NOW + 540))}
cd "$Q/cwd" || { echo "arm1870p: no $Q/cwd: nothing opened"; exit 75; }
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
    T1870P_OUT="$D" T1870P_ARMS="$ARMS" T1870P_ROWS="$Q/in" T1870P_LEDGER="$LEDGER" T1870P_TREE="$FULL" \
    T1870P_TREE_PARENT="$PARENT" T1870P_OLD_LEDGER="$OLD_LEDGER" "$@"
}
if [ "$WHAT" = collect ]; then # no device: the devices stay hidden, the driver is only imported
  # shellcheck disable=SC2086 # $PYT is a command line
  run_env TT_VISIBLE_DEVICES= nice -n 19 timeout -k 10 150 $PYT --collect-only -q 2>&1 | tail -n 6 | cut -c1-300
  exit "${PIPESTATUS[0]}"
fi
if [ $DEV = 0 ]; then # no device: stand-ins for the pipeline and the forward, a ledger of its own
  BRK=; case $WHAT in selfbreak*) BRK=${WHAT#selfbreak} ;; esac
  run_env TT_VISIBLE_DEVICES= T1870P_SELFTEST=1 T1870P_SELFBREAK="$BRK" nice -n 19 timeout -k 10 200 "$T/venv/bin/python" -u "$Q/bin/drive1870p.py" 2>&1 |
    tail -n 8 | cut -c1-400
  exit "${PIPESTATUS[0]}"
fi
[ ! -e "$D/started" ] || { echo "arm1870p: tag $TAG is used ($(head -c 60 "$D/started" | tr '\n' ' ')): take a new tag: nothing opened"; exit 75; }
NARMS=$(tr , '\n' <<< "$ARMS" | wc -l)
[ $(($(used) + NARMS)) -le 2 ] || { echo "arm1870p: $(used) forwards in the ledger + $NARMS arms is over 2: nothing opened"; exit 75; }
if [ -n "${TT_VISIBLE_DEVICES+x}" ]; then
  [ -n "$TT_VISIBLE_DEVICES" ] || { echo "arm1870p: the devices are hidden here (not the broker's job): nothing opened"; exit 75; }
  MASK="TT_VISIBLE_DEVICES=$TT_VISIBLE_DEVICES"
else
  MASK=
fi
# shellcheck disable=SC2010 # the chip nodes are plain numbers
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { echo "arm1870p: $N chips in /dev/tenstorrent, 32 wanted: nothing opened"; exit 75; }
# the quiet option (send.sh with BROKER_BOX_QUIET=1): wait at its gate (at most 150 s, only while the load is high)
[ -z "${QUIET_SH:-}" ] || bash "$QUIET_SH" gate || true
left=$((DL - $(date +%s) - 15))
[ "$left" -ge 300 ] || { echo "arm1870p: $left s left, 300 wanted: nothing opened"; exit 75; }
rm -f "$O/stop" "$O/stopped" "$O/failed"
RUNLOG=$O/run-$NOW.log
clk() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort | uniq -c | tr -s ' \n' ' '; }
echo "arm1870p $TAG (arms $ARMS: one forward each; ref, voice, seed 42) starts $(date -u +%FT%TZ): ledger $(used) of 2, load1 $(cut -d' ' -f1 /proc/loadavg), aiclk (count value) $(clk), $left s"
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
[ -z "${QUIET_SH:-}" ] || bash "$QUIET_SH" mark end || true
echo "--- first error lines of $RUNLOG"
grep -n -m 5 -E "Error|Traceback|FAILED|refus" "$RUNLOG" | cut -c1-300
echo "--- last 20 lines"
tail -n 20 "$RUNLOG" | cut -c1-300
echo "arm1870p $TAG: pytest rc $rc after $(($(date +%s) - NOW)) s; ledger $(used) of 2; load1 $(cut -d' ' -f1 /proc/loadavg), aiclk (count value) $(clk)"
# a manifest of the dump: sha256 of each file as the job left it
(cd "$D" 2> /dev/null && find . -maxdepth 1 -type f ! -name 'SHA256SUMS*' -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS.tmp &&
  mv SHA256SUMS.tmp SHA256SUMS && echo "arm1870p $TAG: $(wc -l < SHA256SUMS) dump files in $D/SHA256SUMS")
# the base driver writes $O/stopped on the normal path too (its Stop ends the request): it says nothing here
if [ -e "$D/DONE" ]; then
  echo "arm1870p $TAG: DONE ($(tr '\n' ' ' < "$D/DONE"))"
  exit 0
fi
if [ -e "$O/stop" ]; then
  echo "arm1870p $TAG: no DONE, a stop was asked (preempted or out of time); the tag is $([ -e "$D/started" ] && echo used || echo "not started")"
  exit 7
fi
echo "arm1870p $TAG: no DONE: failed; the tag is $([ -e "$D/started" ] && echo used || echo "not started")"
exit 6
