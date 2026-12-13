#!/bin/bash
# eqlane1745.sh: runs ON yyz2-d35u02 (message id 5201). The equal encodes of the Console columns for all 60 clips (the
# 14 as-served rows of task 1712 and the Flash arms of task 1736 with their stock twins), each to the video bit rate of
# TT Console's clip of the same job kind and seed, with the identical two-pass command of eqenc1745.sh (x264 veryfast,
# average bit rate, yuv420p, 4 threads), then the flicker and pulse figures of eqmeas1745.sh with the same scripts,
# unchanged, on the equal-encode clip (eq) and on the clip as delivered (dl). Folder: $L only (src/ sources, out/
# encodes, m/ figures, tools/ scripts, tmp/). ffmpeg: the one task 1736 has on this box ($RD/ffmpeg, nothing new brought).
# Up to $EQLANE_JOBS clips at once (8), each at nice 19 and idle io class on cores $EQLANE_CORES (16-47: 0-15 stay free
# for a device job, 48-63 for task 1736's encodes). While $L/PAUSE exists no new clip starts (a timed device job).
# CPU only, no device. Usage: eqlane1745.sh        (reads $L/jobs.tsv: name, source file in src/, kind, seed, bit/s)
set -u
export L=/mnt/raid/smarton/fasth3-d35u02/t1745eq RD=/mnt/raid/smarton/fasth3-d35u02/t1736
export PY=/mnt/raid/smarton/fasth3-d35u02/venv/bin/python PATH=$RD/ffmpeg/bin:$PATH
export CORES=${EQLANE_CORES:-16-47} T=$L/tools PIC=$L/tools/ex4-first.png OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p $L/out $L/m $L/tmp
one() {
  local name=$1 srcf=$2 kind=$3 seed=$4 br=$5 src=$L/src/$2 O=$L/m pl=$L/tmp/$1 run="nice -n 19 ionice -c 3 taskset -c $CORES" v c got
  while [ -e $L/PAUSE ]; do sleep 5; done
  [ -s $src ] || { echo "eqlane1745: NO SOURCE $name"; return 0; }
  if [ ! -s $L/out/$name.mp4 ]; then
    $run ffmpeg -nostdin -loglevel error -y -i $src -an -c:v libx264 -preset veryfast -b:v $br -pix_fmt yuv420p -threads 4 -pass 1 -passlogfile $pl -f null /dev/null &&
    $run ffmpeg -nostdin -loglevel error -y -i $src -an -c:v libx264 -preset veryfast -b:v $br -pix_fmt yuv420p -threads 4 -pass 2 -passlogfile $pl $L/tmp/$name.tmp.mp4 &&
    mv $L/tmp/$name.tmp.mp4 $L/out/$name.mp4 || { echo "eqlane1745: FAILED encode $name"; return 0; }
    rm -f $pl*.log $pl*.mbtree
    got=$(ffprobe -v error -select_streams v:0 -show_entries stream=bit_rate -of csv=p=0 $L/out/$name.mp4)
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' $name $srcf $kind $seed $br $got >> $L/LIST.tsv
    echo "eqlane1745: enc $name target $br got $got $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
  fi
  m() { local out=$1; shift; [ -s "$out" ] && return 0
    if $run "$@"; then mv "$out.tmp" "$out"; else echo "eqlane1745: FAILED $out"; rm -f "$out.tmp"; fi; }
  for v in eq dl; do
    c=$L/out/$name.mp4; [ $v = dl ] && c=$src
    case $kind in
      a|e) [ $v = eq ] && { [ -s $O/$name-eq-first.txt ] || { $run $PY -I $T/first.py $PIC $c > $O/$name-eq-first.txt.tmp 2>/dev/null && mv $O/$name-eq-first.txt.tmp $O/$name-eq-first.txt; }; } ;;&
      e) m $O/$name-$v-method.json $PY -I $T/method.py $PIC $O/$name-$v-method.json.tmp $c
         echo "$name|x|4|$c" > $O/$name-$v.list
         m $O/$name-$v-pulse.jsonl $PY -I $T/t1438/pulse1432.py read $O/$name-$v-pulse.jsonl.tmp $O/$name-$v.list ;;
      t|emt) m $O/$name-$v-pulsew.json $PY -I $T/pulse1634c.py $T/t1438 $O/$name-$v-pulsew.json.tmp $c
         m $O/$name-$v-flicker.json $PY -I $T/flicker1634c.py $T/t1538 $O/$name-$v-flicker.json.tmp $c $c ;;
    esac
  done
  echo "eqlane1745: done $name $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
}
export -f one
echo "EQLANE-START $(TZ=America/Los_Angeles date '+%H:%M:%S PST') load $(cut -d' ' -f1 /proc/loadavg) cores $CORES"
xargs -a $L/jobs.tsv -d '\n' -P ${EQLANE_JOBS:-8} -I{} bash -c 'IFS=$'"'"'\t'"'"' read -r a b c d e <<< "$1"; one "$a" "$b" "$c" "$d" "$e"' _ {}
echo "EQLANE-END $(TZ=America/Los_Angeles date '+%H:%M:%S PST') encodes $(ls $L/out/*.mp4 2>/dev/null | wc -l) load $(cut -d' ' -f1 /proc/loadavg)"
