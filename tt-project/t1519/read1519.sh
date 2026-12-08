#!/bin/bash
# read1519.sh [step ...]: the measures of task 1519's device pan clips (read1519.py). CPU only, no device, no scoring.
# Steps, run in the order given: export bgstab chroma pairs table, or all (the default: those five in that order).
#   T1519_ROOT  where the clips are (default /home/smarton/fasth3/data/t1519: out/v1tp/v1tp-<token>.yuv and .json)
#   T1519_OUT   where the outputs go (default /home/smarton/fasth3/private/erosmax-colour/t1519)
# Run it again at any time: a clip that is not there is named and skipped, an output that exists is kept.
# Each step is one fasth3-cpu call (one process at a time, 4 threads). Started under fasth3-cpu itself, the steps
# run in that call: a second fasth3-cpu inside the first would wait for the first's lock and never start.
# Every line also goes to $T1519_OUT/read.log, with the seconds of each step.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
F=/home/smarton/fasth3
PY=$F/tt-metal/python_env/bin/python
CPU=$F/tt-metal/tt-project/harness/bin/fasth3-cpu
export T1519_ROOT=${T1519_ROOT:-$F/data/t1519} T1519_OUT=${T1519_OUT:-$F/private/erosmax-colour/t1519}
X=$T1519_OUT
[[ $(readlink /proc/$$/fd/8 2>/dev/null) == */state/fasth3-score/cpu.t* ]] && CPU=
[ $# -ge 1 ] || set -- all
steps=()
for s in "$@"; do
  case $s in
    all) steps+=(export bgstab chroma pairs table) ;;
    export|bgstab|chroma|pairs|table) steps+=("$s") ;;
    *) echo "read1519.sh: unknown step $s (export bgstab chroma pairs table all)" >&2; exit 2 ;;
  esac
done
mkdir -p "$X" || exit 1
rc=0
for s in "${steps[@]}"; do
  t0=$SECONDS
  $CPU "$PY" -I -u "$D/read1519.py" "$s" 2>&1 | tee -a "$X/read.log"; r=${PIPESTATUS[0]}
  echo "READ1519 step $s: rc $r, $((SECONDS - t0)) s ($(date '+%H:%M:%S %Z'))" | tee -a "$X/read.log"
  [ "$r" = 0 ] || rc=$r
done
exit $rc
