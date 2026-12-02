#!/bin/bash
# read1117.sh sheets <label>   one sheet a clip for the stills read: the full-prompt strip of the same model and seed
#                              (task #1109's row) above the clip without the clause. Labels: s000nc (Turbo), s025nc (Mystic 0.25).
# read1117.sh bgkept <label>   bgkept on the label's exports, only after strips/READS.txt holds a line for each clip
#                              (the read is written before the measure, RULE.txt); then the label counts as read
# read1117.sh final   sheet-clause-turbo.jpg and sheet-clause-mystic.jpg (every pair, top to bottom) and TABLE.txt
#                     (table1117.py over table-head.txt; task #1109's last table is kept as TABLE-task1109-final.txt)
# CPU only, through fasth3-cpu; bgkept.py (the relayer's, read only) runs from another folder with python -I.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1117; P=/home/smarton/fasth3/tt-metal/tt-project
OUT=/home/smarton/fasth3/private/fine-noise/repaint-ltx-rt; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
STRIP=$P/t1109/strip1109.py
mode=${1:?sheets|bgkept|final}; shift
full() {  # the full-prompt strip of a no-clause strip: same model, 8 forwards all dense, same seed
  local s=${1##*-s}; s=${s%.jpg}
  case $(basename "$1") in
    s000nc-*) [ -e $OUT/strips/s000r-f8-d-s$s.jpg ] && echo $OUT/strips/s000r-f8-d-s$s.jpg || echo $OUT/strips/s000-f8-d-s$s.jpg ;;
    s025nc-*) echo $OUT/strips/s025-f8-d-s$s.jpg ;;
  esac
}
pair() {  # the two sheet rows of a no-clause strip
  local c=$1 f; f=$(full "$c")
  [ ! -e "$f" ] || echo "full prompt: $(basename "$f" .jpg) (this box)=$f"
  echo "without the plant clause: $(basename "$c" .jpg) (this box)=$c"
}
sheet() { (cd $R/tmp && $P/harness/bin/fasth3-cpu $PY -I $STRIP --sheet "$@"); }
case $mode in
sheets)
  L=${1:?label}; mkdir -p $OUT/strips/sheets
  for c in $OUT/strips/$L-*.jpg; do [ -e "$c" ] || continue
    mapfile -t rows < <(pair "$c"); sheet $OUT/strips/sheets/$(basename "$c") "${rows[@]}"
  done ;;
bgkept)
  L=${1:?label}; clips=($OUT/clips/$L-*.mp4); [ -e "${clips[0]}" ] || { echo "READ1117 no export of $L"; exit 3; }
  for c in "${clips[@]}"; do n=$(basename "$c" .mp4)
    grep -q "^$n: " $OUT/strips/READS.txt || { echo "READ1117 no stills read of $n in $OUT/strips/READS.txt: write it first"; exit 2; }
    grep -q "\"clip\": \"$n.mp4\"" $OUT/bgkept.jsonl 2>/dev/null && { echo "READ1117 $n already measured"; continue; }
    (cd $R/tmp && $P/harness/bin/fasth3-cpu $PY -I /home/smarton/chat-run/bgkept.py "$c") | tee -a $OUT/bgkept.jsonl
  done
  touch $R/out/read-$L.done ;;
final)
  for a in s000nc=turbo s025nc=mystic; do rows=()
    for s in 42 44 43 51 53 54 45 46 47 48 49 50 52; do c=$OUT/strips/${a%%=*}-f8-d-s$s.jpg; [ -e $c ] || continue
      while IFS= read -r l; do rows+=("$l"); done < <(pair $c)
    done
    [ ${#rows[@]} = 0 ] || sheet $OUT/sheet-clause-${a#*=}.jpg "${rows[@]}"
  done
  [ -e $OUT/TABLE-task1109-final.txt ] || cp -p $OUT/TABLE.txt $OUT/TABLE-task1109-final.txt
  (cd $R/tmp && $PY -I $D/table1117.py $OUT/TABLE.txt $D/table-head.txt) ;;
*) echo "usage: read1117.sh sheets|bgkept <label> | final"; exit 2 ;;
esac
