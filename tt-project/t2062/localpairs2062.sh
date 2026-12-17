#!/bin/bash
# Task 2062: the playable pairs made on the project host (the route to yyz2-c31u02 is down): 8 + 3 left, recipe right,
# labelled, 1280 px wide (pic2062.py's sheet without the difference panes), the stills beside them, and the sha256 of
# the raw clips. The pair carries the left clip's sound; each raw clip keeps its own.
#   bash localpairs2062.sh <job> <arm> [<arm> ...]
# One encode at a time through harness/bin/fasth3-cpu (4 threads, nice 19). A pair that exists is kept.
# T2062_OUT=<job out dir> and T2062_SHEETS=<dest> point it at other clips (the check on task 2055's clips).
set -uo pipefail
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t2062; D=/home/smarton/fasth3/data/t2062
PY=$ROOT/python_env/bin/python; CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
PIC=/home/smarton/fasth3/data/t1912/in/home.png
JOB=$1; shift
O=${T2062_OUT:-$D/out/$JOB}; SHEETS=${T2062_SHEETS:-/home/smarton/fasth3/private/t2062/pairs}
STAMP=${T2062_STAMP:-"blx04 12-17 0f426385c2fe"}
label() { case $1 in fast31a) echo "fast 3 + 1 (Fast checkbox)";; e41) echo "4 + 1 + colour step + refine sound";;
  e51) echo "5 + 1 + colour step + refine sound";; e31cs) echo "3 + 1 + colour step + refine sound (by key)";; *) echo "$1";; esac; }
[ -s $O/clips.jsonl ] || { echo "localpairs2062: no $O/clips.jsonl"; exit 1; }
rc=0
for ARM in "$@"; do
  S=$SHEETS/t2062-$ARM; W=$S/.work; mkdir -p $W
  # /usr/bin/ffmpeg (4.4) with -shortest and a copied sound track drops the encoder's last 48 frames: the wrapper
  # leaves -shortest out (hstack=shortest=1 in the filter already ends the picture with the shorter clip)
  printf '%s\n' '#!/bin/bash' 'a=(); for x in "$@"; do [ "$x" = -shortest ] || a+=("$x"); done' 'exec /usr/bin/ffmpeg "${a[@]}"' > $W/ffmpeg; chmod +x $W/ffmpeg
  P=$($PY $T/pairs2062.py $O srv $ARM $W --picture $PIC --name $ARM 2> $W/pairs.err | tail -n 1 | cut -d' ' -f1)
  [ -s "$P" ] || { echo "localpairs2062: no pairs file for $ARM ($(tail -n 1 $W/pairs.err | cut -c1-160))"; rc=2; continue; }
  while IFS=$'\t' read -r left right tag rest; do
    [ -n "$tag" ] || continue
    if [ ! -s $S/$tag.mp4 ]; then
      printf '%s\t%s\t%s\n' "$left" "$right" "$tag" > $W/one.tsv
      $CPU $PY $T/pic2062.py sheet --names srv $ARM --labels "8 + 3 as served  $STAMP" "$(label $ARM)  $STAMP" \
        --out $W/out --ffmpeg $W/ffmpeg --pairs-file $W/one.tsv > $W/sheet-$tag.log 2>&1 \
        || { echo "localpairs2062: sheet failed for $tag: $(tail -n 1 $W/sheet-$tag.log | cut -c1-200)"; rc=2; continue; }
      mv $W/out/$tag-f*.png $S/ 2> /dev/null; mv $W/out/$tag.mp4 $S/$tag.mp4
    fi
    for f in "$left" "$right"; do
      n=$(basename "$f"); grep -q "  $n\$" $SHEETS/SHA256-raw-clips.txt 2> /dev/null || (cd "$(dirname "$f")" && sha256sum "$n") >> $SHEETS/SHA256-raw-clips.txt
    done
    echo "pair $S/$tag.mp4 $(grep -m1 '^check' $W/sheet-$tag.log 2> /dev/null | cut -d' ' -f3- | cut -c1-80)"
  done < <(head -n ${T2062_PAIRS_MAX:-99} "$P")
done
chmod -R a+rX $SHEETS 2> /dev/null
exit $rc
