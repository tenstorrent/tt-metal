#!/bin/bash
# t1609 on f201: the CPU replay, one process at a time, 16 threads, nice 19, host CPUs only. Resumes from disk.
set -u
R=/home/smarton/fasth3-f201/t1609
cd $R || exit 1
export T1609_SITE=$R/site-ref T1609_SRC=$R/src OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
ARGS="--root $R --weights /home/smarton/fasth3-f201/models/flash/fl2va_bf16 --threads 16"
st() {
  echo "== $(date +%H:%M:%S) $1"
  nice -n 19 /home/smarton/fasth3-f201/venv/bin/python -I -S $R/replay1609.py $1 $ARGS
  local rc=$?
  echo "== $(date +%H:%M:%S) $1 rc $rc"
  return $rc
}
if [ $# -gt 0 ]; then st "$1"; exit $?; fi
st fwd32 || exit 1
st halves; h=$?          # 3: a block's device files are not copied yet; the second halves call takes it
[ $h -eq 0 ] || [ $h -eq 3 ] || exit 1
st fwd16 || exit 1
st halves || exit 1
st curve || exit 1
echo "== $(date +%H:%M:%S) all done"
