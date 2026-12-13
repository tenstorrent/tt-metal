#!/bin/bash
# job1722f.sh <tag> [budget s] [arms]: task 1722's encoder-only split (split1722.py) on f201, the body of one broker
# job (tt-device-mcp run-bg -t 600 --preemptable). Env and guards as the lane's job1709.sh: the lane's build
# build-a29b7b89691c, its venv, its kernel cache cache/jit, weights read in place from models/minimax-h3; tree
# t1722/tree-2e1ce1686eb7. Restartable: one row per arm in t1722/out/split/results.jsonl as each arm ends, and a later
# job runs only the arms that have no row yet (arm served runs every time: the other arms compare with its rows).
# Writes t1722/res/<tag>: DONE | STOPPED <arms left> | REFUSED <why> | FAILED. Exit 0 but for FAILED (6) and usage (2).
# No reset, no chip write, no sudo. A SIGTERM goes to the driver by its pid; it closes the device itself; never SIGKILL.
set -uo pipefail
JOB=${1:?tag}; BUDGET=${2:-240}; WANT=${3:-staged,dispatch,nologs,short,tshard8,traced}
[ "$(hostname -s)" = om-f2-gbh01 ] || { echo "job1722f: this is $(hostname -s), not f201"; exit 2; }
case $JOB in *[!A-Za-z0-9_.-]*) echo "tag: letters, digits, _ . -"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 120 ] && [ "$BUDGET" -le 570 ] || { echo "budget 120..570 s"; exit 2; }
case $WANT in ''|*[!a-z0-9,]*) echo "arms: names joined by commas"; exit 2 ;; esac
T=/home/smarton/fasth3-f201; Q=$T/t1722; B=$T/build-a29b7b89691c; W=$Q/tree-2e1ce1686eb7; JIT=$T/cache/jit
O=$Q/out/split; CWD=$Q/tmp/cwd; START=$(date +%s)
say() { echo "job1722f $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
mkdir -p $Q/res $Q/jobs $O $Q/tmp/job $CWD || exit 6
LOG=$Q/jobs/$JOB-$(date +%m%d-%H%M%S).log
fin() { echo "$*" > $Q/res/$JOB; say "RESULT1722 $*"; }
has() { grep -aq "\"arm\": \"$1\"" $O/results.jsonl 2> /dev/null; }
left_arms() {  # the wanted arms that have no finished row yet
  local a out=
  for a in ${WANT//,/ }; do
    case $a in
    short) has short200 && continue ;;
    tshard8) { has tshard8_short336 || grep -aq '"arm": "tshard8", "error"' $O/results.jsonl 2> /dev/null; } && continue ;;
    traced) { [ "$(grep -ac '"arm": "traced"' $O/results.jsonl 2> /dev/null)" -ge 4 ] 2> /dev/null || grep -aq '"arm": "traced", "error"' $O/results.jsonl 2> /dev/null; } && continue ;;
    *) has $a && continue ;;
    esac
    out=${out:+$out,}$a
  done
  echo "$out"
}
holders() {  # read only, as job1709.sh: a process with a chip open (same account), or a chip tool by its name
  local d p c
  for d in /proc/[0-9]*; do
    p=${d#/proc/}; [ "$p" != $$ ] || continue
    c=$( { tr '\0' ' ' < $d/cmdline; } 2> /dev/null | cut -c1-110)
    [ -n "$c" ] || continue
    if [ -r $d/fd ]; then
      ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $c"
    else
      case $c in
        *ltx_server.precache_daemon*) ;;
        *tt-burnin*|*tt_burnin*|*tt-flash*|*ltx_server*|*h3_worker*|*glx_reset*) echo "name $p $c" ;;
      esac
    fi
  done
  return 0
}
ARMS=$(left_arms)
[ -n "$ARMS" ] || { fin "DONE every wanted arm has its row"; exit 0; }
[ -e $T/READY ] || { fin "REFUSED the lane has no READY file"; exit 0; }
for f in $T/DONE-build $B/ttnn/ttnn/_ttnn.so $T/venv/bin/python $W/COMMIT $W/conftest.py $W/pytest.ini \
  $W/models/tt_dit/models/audio_vae/minimax_h3/encoder_minimax_h3_audio.py $T/models/minimax-h3/audio_vae \
  $T/home $JIT $Q/split1722.py $Q/in/ref-a5.wav $Q/in/ref-a8.wav; do
  [ -e $f ] || { fin "REFUSED missing ${f#$T/}"; exit 0; }
done
for f in $Q/conftest.py $CWD/conftest.py; do [ ! -e $f ] || { fin "REFUSED $f is there"; exit 0; }; done
exec 9> $T/job.lock
flock -n 9 || { fin "REFUSED busy: another FastH3 job holds job.lock"; exit 0; }
H=$(holders)
[ -z "$H" ] || { fin "REFUSED busy: the chips are held: $(echo "$H" | head -n 2 | tr '\n' ' ')"; exit 0; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]')
[ "$N" = 32 ] || { fin "REFUSED chips: $N of 32 in /dev/tenstorrent"; exit 0; }
DL=$((START + BUDGET - 30)); left=$((DL - $(date +%s)))
cd $CWD || exit 6
say "start $JOB: arms $ARMS, $left s to the deadline, tree $(cut -c1-12 $W/COMMIT), ${B##*/}, load $(cut -d' ' -f1-3 /proc/loadavg), log ${LOG#$T/}"
TERMED=; trap 'TERMED=1' TERM HUP INT; trap ':' PIPE
env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$Q/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools \
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TT_METAL_CACHE=$JIT TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_DYNAMIC_LENGTH=0 MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 LTX_TRACED=1 \
  T1722_OUT=$O T1722_DEADLINE=$DL T1722_SHA=$(cut -c1-12 $W/COMMIT) T1722_JOB=$JOB T1722_ARMS=$ARMS \
  T1722_BOX="f201 (160 W power limit)" T1722_A5=$Q/in/ref-a5.wav T1722_A8=$Q/in/ref-a8.wav nice -n 5 \
  $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider --timeout=$((left + 40)) \
  $Q/split1722.py -k test_t1722 > $LOG 2>&1 &
PID=$!
SENT=
while kill -0 $PID 2> /dev/null; do
  sleep 0.5 & wait $!
  if [ -z "$SENT" ] && { [ -n "$TERMED" ] || [ $(date +%s) -ge $((START + BUDGET - 5)) ]; }; then
    say "stopping the driver: SIGTERM to pid $PID ($([ -n "$TERMED" ] && echo "a signal to this job body" || echo "the budget of $BUDGET s"))"
    kill -TERM $PID 2> /dev/null; SENT=1
  fi
done
wait $PID; rc=$?
grep -a 'T1722_ROW' $LOG | cut -c1-330 | tail -n 24
say "end $JOB after $(($(date +%s) - START)) s, driver rc $rc, load $(cut -d' ' -f1-3 /proc/loadavg)"
REST=$(left_arms)
if [ -z "$REST" ]; then fin "DONE"; exit 0; fi
if [ $rc = 0 ] || [ -n "$SENT" ] || grep -aqE '^=+ .*(1 passed|KeyboardInterrupt)' $LOG; then fin "STOPPED arms left: $REST"; exit 0; fi
say "FAILED rc $rc; first error lines, then the last 20 lines"
grep -anE 'Error|Traceback|FAILED|TT_FATAL|TT_THROW|refus|not found' $LOG | head -n 4 | cut -c1-300; tail -n 20 $LOG | cut -c1-300
fin "FAILED rc $rc, arms left: $REST"; exit 6
