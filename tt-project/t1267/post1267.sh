#!/bin/bash
# post1267.sh <A|B|all>: task #1267's read of the CPU/twin pairs by RULE.txt, CPU only (no device, no broker job).
#   A = 448x256 x 124 frames, B = 1344x768 x 39 frames, all = both. Reads what is on disk: a missing side is said in
#   the part, never an error. Then VBench's three fast dimensions on the served exports (fasth3-score's 4 shared
#   places; a clip already scored is skipped), then TABLE.txt from the parts.
# chain1267.sh calls it between its arms (read_step); by hand it runs through fasth3-cpu. 4 threads, nice 19.
set -u
G=/home/smarton/fasth3/tt-metal; T=$G/tt-project/t1267
D=${T1267_DATA:-/home/smarton/fasth3/data/t1267}; O=${T1267_OUT:-/home/smarton/fasth3/private/lx-fl-cpu}
PY=$G/python_env/bin/python
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
case "${1:-all}" in
  all) sizes="A B"; vbt=1300 ;;
  A|B) sizes=$1; vbt=800 ;;
  *) echo "usage: post1267.sh <A|B|all>"; exit 2 ;;
esac
mkdir -p "$D/post" "$O/pairs"; cd "$D/post" || exit 3
rc=0
for s in $sizes; do
  nice -n 19 "$PY" -I -B "$T/post1267.py" "$s" || { echo "POST1267 size $s failed"; rc=5; }
done
if [ "${T1267_NO_VB:-0}" != 1 ]; then
  list=$D/post/vb.list; : > "$list"
  for s in $sizes; do
    [ -s "$O/pairs/$s/cpu.x264.mp4" ] && [ -s "$O/pairs/$s/twin.x264.mp4" ] || continue
    for k in cpu twin; do
      l=$O/pairs/$s/vb-$k.log
      grep -q '^VB ' "$l" 2>/dev/null || echo "$O/pairs/$s/$k.x264.mp4 t1267-$s-$k subject_consistency,background_consistency,imaging_quality $l" >> "$list"
    done
  done
  if [ -s "$list" ]; then
    timeout -k 30 $vbt "$G/tt-project/harness/bin/fasth3-score" --local --list "$list" > "$D/post/vb.out" 2>&1 || echo "POST1267 scoring ended $?"
  fi
fi
nice -n 19 "$PY" -I -B "$T/post1267.py" table || rc=5
exit $rc
