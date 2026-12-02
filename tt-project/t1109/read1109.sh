#!/bin/bash
# read1109.sh sheets <label>   one sheet a seed for the stills read: Turbo end / the label's clip / Mystic 0.25 end
# read1109.sh bgkept <label>   bgkept on the label's exports, only after strips/READS.txt holds a line for each clip
#                              (the read is written before the measure, RULE.txt); then the label counts as read
# read1109.sh clips <clip.mp4>...   the same for named clips (the relayer's ends), no label marker
# CPU only, through fasth3-cpu; bgkept.py (the relayer's, read only) runs from another folder with python -I.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1109; P=/home/smarton/fasth3/tt-metal/tt-project
OUT=/home/smarton/fasth3/private/fine-noise/repaint-ltx-rt; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
E=$OUT/strips/relayer
mode=${1:?sheets|bgkept|clips}; shift
measure() {
  local c n
  for c in "$@"; do n=$(basename "$c" .mp4)
    grep -q "^$n: " $OUT/strips/READS.txt || { echo "READ1109 no stills read of $n in $OUT/strips/READS.txt: write it first"; exit 2; }
    grep -q "\"clip\": \"$n.mp4\"" $OUT/bgkept.jsonl 2>/dev/null && { echo "READ1109 $n already measured"; continue; }
    (cd $R/tmp && $P/harness/bin/fasth3-cpu $PY -I /home/smarton/chat-run/bgkept.py "$c") | tee -a $OUT/bgkept.jsonl
  done
}
case $mode in
sheets)
  L=${1:?label}; mkdir -p $OUT/strips/sheets
  for c in $OUT/strips/$L-*.jpg; do [ -e "$c" ] || continue
    s=$(basename "$c" .jpg); s=${s##*-s}; rows=()
    [ ! -e $E/turbo8-ex4-i2v-10s_$s.jpg ] || rows+=("Turbo (relayer, served API, another box)=$E/turbo8-ex4-i2v-10s_$s.jpg")
    rows+=("$(basename "$c" .jpg) (this box)=$c")
    [ ! -e $OUT/strips/s025-f8-d-s$s.jpg ] || [ $L = s025 ] || rows+=("Mystic 0.25 (this box)=$OUT/strips/s025-f8-d-s$s.jpg")
    [ ! -e $E/mystic8d-ex4-i2v-10s_$s.jpg ] || rows+=("Mystic 0.25 (relayer, served API, another box)=$E/mystic8d-ex4-i2v-10s_$s.jpg")
    (cd $R/tmp && $P/harness/bin/fasth3-cpu $PY -I $D/strip1109.py --sheet $OUT/strips/sheets/$(basename "$c") "${rows[@]}")
  done ;;
bgkept)
  L=${1:?label}; clips=($OUT/clips/$L-*.mp4); [ -e "${clips[0]}" ] || { echo "READ1109 no export of $L"; exit 3; }
  measure "${clips[@]}"; touch $R/out/read-$L.done ;;
clips) measure "$@" ;;
*) echo "usage: read1109.sh sheets|bgkept <label> | clips <clip.mp4>..."; exit 2 ;;
esac
