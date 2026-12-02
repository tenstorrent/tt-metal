#!/bin/bash
# judge.sh <a> <n> [<step>...]: judge1159.py steps for one 6 s step-cache pair, one process at a time through fasth3-cpu
# (CPU only). Steps default to: stills wins cross numbers. A crop step is written crops:<label>:<x>:<y>:<w>:<h>, a strip of frames 96..152 strip:<label>:<x>:<y>:<w>:<h>.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
A=${1:?a}; N=${2:?n}; shift 2
[ $# -gt 0 ] || set -- stills wins cross numbers
cd /home/smarton/fasth3/data/t1143/tmp
for s in "$@"; do
  case "$s" in
    crops:*|strip:*) IFS=: read -r step label x y w h <<< "$s"; "$D/../harness/bin/fasth3-cpu" $PY -I "$D/judge1159.py" "$step" "$A" "$N" "$label" "$x" "$y" "$w" "$h" ;;
    *) "$D/../harness/bin/fasth3-cpu" $PY -I "$D/judge1159.py" "$s" "$A" "$N" ;;
  esac
done
