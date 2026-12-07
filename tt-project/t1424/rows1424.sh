#!/bin/bash
# task 1424: every CPU-only step from a label's kept frames to its rows (no device, no model). What exists is kept.
# usage: tt-project/harness/bin/fasth3-cpu bash tt-project/t1424/rows1424.sh [wait:<rc file>] <label>... [encode:<label>]
#   wait:<rc file>   first wait for a detached chain's rc file (a detached run of this script, started ahead of the job)
#   <label>          export its clips with their frame-difference videos, the pairs against S, the rows of
#                    measure1424.py (also the three TT Console clips), chat-run's five measures, the 2x crops sheets
#   encode:<label>   the encode row from that label's 10 s clip of seed 44 (post1424.sh encode)
# Prints the table ($OUTD/table.txt). Clips: $OUTD/clips, pairs: $OUTD/pairs, sheets: $OUTD/sheets, tools: $OUTD/tools.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1424; R=/home/smarton/fasth3/data/t1424
OUTD=/home/smarton/fasth3/private/blur-olderos/regress; CL=$OUTD/clips; EN=$OUTD/encode; T=$OUTD/tools
PY="/home/smarton/fasth3/tt-metal/python_env/bin/python -I"; CR=/home/smarton/chat-run; PIC=$CR/chili/ex4-first.jpg
ROWS=$OUTD/rows.jsonl
mkdir -p $OUTD/sheets $T; cd $T || exit 3
labels=() encodes=()
for a in "$@"; do
  case $a in
    wait:*) while [ ! -e "${a#wait:}" ]; do sleep 30; done ;;
    encode:*) encodes+=("${a#encode:}") ;;
    *) labels+=("$a") ;;
  esac
done
items=()
for s in 44 42 43; do items+=("ttc-s$s=$CR/cb/b1/ttc-s$s.mp4"); done
own() { ls $CL/$1-ex4-*.mp4 2>/dev/null | grep -v -e '-diff\.mp4$'; }
for l in ${labels[@]+"${labels[@]}"}; do
  [ -s $R/out/$l/renders.jsonl ] || { echo "ROWS1424 no renders for $l"; continue; }
  bash $D/post1424.sh export $l | grep -v '^have ' | cut -c1-160
  for c in $(own $l); do items+=("$(basename $c .mp4)=$c"); done
done
for l in ${labels[@]+"${labels[@]}"}; do  # same token, same noise: PSNR and PCC against S, and the pair video
  [ $l != S ] || continue
  for c in $(own $l); do
    n=$(basename $c .mp4); t=${n#$l-}
    [ -s $CL/S-$t.mp4 ] || continue
    case " ${items[*]} " in *" S-$t="*) ;; *) items+=("S-$t=$CL/S-$t.mp4") ;; esac
    items+=("$n~S=$c@S-$t")
    bash $D/post1424.sh pair S $l $t | grep -v '^have ' | cut -c1-160
  done
done
for l in ${encodes[@]+"${encodes[@]}"}; do
  t=ex4-10-srv-s44
  [ -s $CL/$l-$t.mp4 ] || { echo "ROWS1424 no 10 s clip of $l for the encode row"; continue; }
  bash $D/post1424.sh encode $l $t | grep -v '^have ' | cut -c1-160
  items+=("enc-raw-$l=$CL/$l-$t.mp4" "enc-nov-$l=$EN/$l-$t-nov.mp4@enc-raw-$l" "enc-now-$l=$EN/$l-$t-now.mp4@enc-raw-$l")
  [ -s $OUTD/sheets/encode-$l.png ] || $PY $D/sheets1424.py $OUTD/sheets/encode-$l.png 8,24,96,120 \
    "raw export=$CL/$l-$t.mp4" "ultrafast crf 20=$EN/$l-$t-nov.mp4" "served today=$EN/$l-$t-now.mp4" | cut -c1-160
done
$PY $D/measure1424.py $ROWS "${items[@]}" > /dev/null || echo "ROWS1424 measure failed"
for l in ${labels[@]+"${labels[@]}"}; do
  clips=$(own $l); n=$(echo $clips | wc -w); [ "$n" -gt 0 ] || continue
  [ -s $T/first-$l-$n.txt ] || $PY $CR/first.py $clips > $T/first-$l-$n.txt 2>&1
  [ -s $T/perframe-$l-$n.txt ] || BOX=100,330,320,240 MARGIN=16 $PY $CR/perframe.py $PIC $clips > $T/perframe-$l-$n.txt 2>&1
  [ -s $T/dark-$l-$n.txt ] || $PY $CR/dark.py $PIC $clips > $T/dark-$l-$n.txt 2>&1
  [ -s $T/bgkept-$l-$n.txt ] || $PY $CR/bgkept.py $clips > $T/bgkept-$l-$n.txt 2>&1
  [ -s $T/cadence-$l-$n.txt ] || $PY $CR/cadence.py $clips > $T/cadence-$l-$n.txt 2>&1
done
for s in 44 42 43; do
  args=() tag=
  for l in S O R T1115 sdpa qkv ffup agmm vaed; do
    for c in $CL/$l-ex4-4-*-s$s.mp4; do
      case $c in *-diff.mp4) continue ;; esac
      [ -s "$c" ] && { args+=("$l=$c"); tag=$tag$l; }
    done
  done
  [ -n "$tag" ] || continue
  [ -s $OUTD/sheets/fur-s$s-$tag.png ] || $PY $D/sheets1424.py $OUTD/sheets/fur-s$s-$tag.png 8,24,96 "${args[@]}" "TT Console=$CR/cb/b1/ttc-s$s.mp4" | cut -c1-160
done
$PY $D/table1424.py $ROWS $(ls $R/out/*/renders.jsonl 2>/dev/null) | tee $OUTD/table.txt
ttp progress report result --key "rows-$(IFS=-; echo "${labels[*]-none}")" "table $OUTD/table.txt" 2>&1 | tail -1 | cut -c1-160
