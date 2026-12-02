#!/bin/bash
# read1109.sh sheets <label>   one sheet a seed for the stills read: Turbo end / the label's clip / Mystic 0.25 end
#                              (s000r, Turbo on seeds 45 upward, has no ends: its clips three a sheet, and sheet-turbo-rate.jpg)
# read1109.sh bgkept <label>   bgkept on the label's exports, only after strips/READS.txt holds a line for each clip
#                              (the read is written before the measure, RULE.txt); then the label counts as read
# read1109.sh clips <clip.mp4>...   the same for named clips (the relayer's ends), no label marker
# read1109.sh final   sheet-s42.jpg (every arm of seed 42, top to bottom) and TABLE.txt (table1109.py over table-head.txt)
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
  sheet() { (cd $R/tmp && $P/harness/bin/fasth3-cpu $PY -I $D/strip1109.py --sheet "$@"); }
  if [ $L = s000r ]; then
    all=(); rows=(); k=1
    for c in $OUT/strips/$L-*.jpg; do [ -e "$c" ] || continue
      rows+=("Turbo file, 8 forwards all dense: $(basename "$c" .jpg) (this box)=$c"); all+=("${rows[-1]}")
      [ ${#rows[@]} -lt 3 ] || { sheet $OUT/strips/sheets/$L-$k.jpg "${rows[@]}"; rows=(); k=$((k + 1)); }
    done
    [ ${#rows[@]} = 0 ] || sheet $OUT/strips/sheets/$L-$k.jpg "${rows[@]}"
    [ ${#all[@]} = 0 ] || sheet $OUT/sheet-turbo-rate.jpg "${all[@]}"
    exit 0
  fi
  for c in $OUT/strips/$L-*.jpg; do [ -e "$c" ] || continue
    s=$(basename "$c" .jpg); f=${s#*-f}; f=${f%%-*}; s=${s##*-s}; rows=()
    [ ! -e $E/turbo8-ex4-i2v-10s_$s.jpg ] || rows+=("Turbo (relayer, served API, another box)=$E/turbo8-ex4-i2v-10s_$s.jpg")
    case $L in hf | lx)  # an adapter's clip: this box's Turbo end beside it, at the clip's forward count if there is one
      t=$OUT/strips/s000-f$f-d-s$s.jpg; [ -e $t ] || t=$OUT/strips/s000-f8-d-s$s.jpg
      [ ! -e $t ] || rows+=("Turbo, $(basename $t .jpg) (this box)=$t") ;;
    esac
    rows+=("$(basename "$c" .jpg) (this box)=$c")
    [ ! -e $OUT/strips/s025-f8-d-s$s.jpg ] || [ $L = s025 ] || rows+=("Mystic 0.25 (this box)=$OUT/strips/s025-f8-d-s$s.jpg")
    [ ! -e $E/mystic8d-ex4-i2v-10s_$s.jpg ] || rows+=("Mystic 0.25 (relayer, served API, another box)=$E/mystic8d-ex4-i2v-10s_$s.jpg")
    (cd $R/tmp && $P/harness/bin/fasth3-cpu $PY -I $D/strip1109.py --sheet $OUT/strips/sheets/$(basename "$c") "${rows[@]}")
  done ;;
bgkept)
  L=${1:?label}; clips=($OUT/clips/$L-*.mp4); [ -e "${clips[0]}" ] || { echo "READ1109 no export of $L"; exit 3; }
  measure "${clips[@]}"; touch $R/out/read-$L.done ;;
clips) measure "$@" ;;
final)
  rows=("Turbo, served (relayer, served API, another box)=$E/turbo8-ex4-i2v-10s_42.jpg")
  for a in "s000-f8-d=strength 0: Turbo file" "s005-f8-d=Mystic LoRA at 0.05" "s010-f8-d=Mystic LoRA at 0.10" "s015-f8-d=Mystic LoRA at 0.15" \
      "s025-f8-d=Mystic 0.25 file as served"; do
    [ ! -e $OUT/strips/${a%%=*}-s42.jpg ] || rows+=("${a#*=}, 8 forwards all dense: ${a%%=*}-s42 (this box)=$OUT/strips/${a%%=*}-s42.jpg")
  done
  rows+=("Mystic 0.25, served (relayer, served API, another box)=$E/mystic8d-ex4-i2v-10s_42.jpg")
  for c in $OUT/strips/hf-*-s42.jpg; do [ ! -e "$c" ] || rows+=("HyperFlow adapter: $(basename "$c" .jpg) (this box)=$c"); done
  for c in $OUT/strips/lx-*-s42.jpg; do [ ! -e "$c" ] || rows+=("LightX2V adapter: $(basename "$c" .jpg) (this box)=$c"); done
  for a in "s000-f4-d=strength 0: Turbo file" "s005-f4-d=Mystic LoRA at 0.05" "s015-f4-d=Mystic LoRA at 0.15" "s025-f4-d=Mystic 0.25 file as served"; do
    [ ! -e $OUT/strips/${a%%=*}-s42.jpg ] || rows+=("${a#*=}, 4 forwards all dense: ${a%%=*}-s42 (this box)=$OUT/strips/${a%%=*}-s42.jpg")
  done
  (cd $R/tmp && $P/harness/bin/fasth3-cpu $PY -I $D/strip1109.py --sheet $OUT/sheet-s42.jpg "${rows[@]}")
  (cd $R/tmp && $PY -I $D/table1109.py $OUT/TABLE.txt $D/table-head.txt) ;;
*) echo "usage: read1109.sh sheets|bgkept <label> | clips <clip.mp4>... | final"; exit 2 ;;
esac
