#!/bin/bash
# devjob.sh [-t TIMEOUT_S] [-w WATCHDOG_S] [-n NAME] -- CMD... : run one device job on the QB2.
# - one at a time: an flock; waits for its turn. Refuses if a process that is not ours-by-lock holds the boards.
# - timeout, and a hang watchdog: no new output for WATCHDOG_S -> tt-triage dump, kill, reset.
# - tt-smi -r only after an unclean exit, then 60 s wait.
# - one line per job in ~/bringup-muse-opus56/work/jobs.tsv: name, commit(+dirty), start, end, rc, log, command.
set -u
W=$HOME/bringup-muse-opus56/work; mkdir -p $W/joblogs; LOCK=$W/dev.lock
T=1800 WD=420 N=job
while [ $# -gt 0 ]; do case $1 in -t) T=$2; shift 2;; -w) WD=$2; shift 2;; -n) N=$2; shift 2;; --) shift; break;; *) break;; esac; done
CK=$(cd "$(dirname "$0")/../../../.." && pwd)
exec 9>$LOCK; flock 9
for i in 1 2 3 4 5 6; do h=$(lsof -t /dev/tenstorrent/* 2>/dev/null | sort -u | tr '\n' ' '); [ -z "$h" ] && break; sleep 5; done
[ -n "$h" ] && { echo "devjob: boards held by pid(s) $h outside the lock; not starting" >&2; exit 97; }
S=$(date -u +%FT%TZ); L=$W/joblogs/$(date -u +%m%d-%H%M%S)-$N.log
C=$(cat "$CK/SNAP_COMMIT" 2>/dev/null || echo "$(git -C "$CK" rev-parse --short HEAD)$([ -n "$(git -C "$CK" status --porcelain -uno)" ] && echo +dirty)")
export TT_METAL_HOME=${TT_METAL_HOME:-$CK} PYTHONPATH=${PYTHONPATH:-$CK} TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-warning}
echo "devjob: $N commit $C log $L"
setsid "$@" > >(tee "$L") 2>&1 9>&- &
P=$!; t0=$(date +%s); why=
while kill -0 $P 2>/dev/null; do sleep 2; now=$(date +%s)
  m=$(stat -c %Y "$L" 2>/dev/null || echo $now)
  [ $((now - t0)) -gt $T ] && why=timeout; [ $((now - m)) -gt $WD ] && [ $((now - t0)) -gt $WD ] && why=hang
  if [ -n "$why" ]; then echo "devjob: $why, triage then kill" | tee -a "$L"
    timeout 180 "$CK/python_env/bin/python" "$CK/tools/tt-triage.py" > "$L.triage" 2>&1 9>&-
    kill -TERM -- -$P 2>/dev/null; sleep 5; kill -KILL -- -$P 2>/dev/null; break; fi
done
wait $P; rc=$?; [ -n "$why" ] && rc=124; sleep 1
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$N" "$C" "$S" "$(date -u +%FT%TZ)" "$rc${why:+($why)}" "$L" "$*" >> $W/jobs.tsv
# a test that fails says so (OUT FAIL) and has closed the mesh; every other failure, a server stopped in a hang too, counts as unclean
if [ $rc -ge 124 ] || { [ $rc -ne 0 ] && { ! tail -n 60 "$L" | grep -q '^OUT FAIL' || grep -qE 'TT_THROW|TT_FATAL|Aborted|Segmentation' "$L"; }; }; then
  echo "devjob: unclean exit rc=$rc, resetting boards"
  for i in 1 2 3 4 5 6; do [ -z "$(lsof -t /dev/tenstorrent/* 2>/dev/null)" ] && break; sleep 5; done
  if [ -z "$(lsof -t /dev/tenstorrent/* 2>/dev/null)" ]; then timeout 300 tt-smi -r >> "$L" 2>&1 9>&-; echo "devjob: reset rc=$?"; sleep 60
  else echo "devjob: boards still held; no reset"; fi
fi
echo "devjob: $N done rc=$rc"; exit $rc
