#!/bin/bash
# job1603.sh <ON label> <OFF label> <tok>...   on the CPU host, in the folder cpu1603.sh staged (RD)
# Task 1603's CPU work off blx04: look1603.sh's rows, pair1603.sh's pair clip with its first-pass numbers, the stills and
# the by-eye sheets (eye1603.py) of one ON/OFF label pair. Every process through cpu19 (nice 19, 8 CPUs).
# Reads $RD/$OUTD/<label>/, writes only $RD/$RES/. A rerun skips what is there. Last line: JOB1603 DONE rc=<n>.
set -u
RD=${RD:-/mnt/raid/smarton/fasth3-t1603}; RES=${RES:-res}; OUTD=${OUTD:-out}
[ $# -ge 3 ] || { echo "usage: job1603.sh <ON label> <OFF label> <tok>..."; exit 2; }
ON=$1; OFF=$2; shift 2
export PATH=/mnt/raid/smarton/ttproject-cache/ffmpeg/bin:$PATH
PY=/mnt/raid/smarton/fasth3-checks/venv/bin/python
T=$RD/tt-project; CPU=$T/t1603/cpu/cpu19; O=$RD/$RES
export LOOK_T=$T LOOK_PY=$PY LOOK_CPU=$CPU LOOK_CHAT=$RD/chat-run LOOK_FR=$RD/frames LOOK_OUT=$RD/$OUTD LOOK_DST=$O
export T1603_T=$T T1603_PY=$PY T1603_CPU=$CPU T1603_ROOT=$RD/$OUTD
mkdir -p $O/stills $O/look/eye-1603 || exit 3
cd $T/t1603 || exit 2
rc=0
echo "job start $(date -u '+%F %T') UTC on $(hostname), load $(cut -d' ' -f1-3 /proc/loadavg): $ON $OFF $*"
dec() {  # dec <label> <tok>: the frames of a clip from its own mp4, when the frames before the encode were not staged
  local f=$RD/$OUTD/$1/frames/$1-$2.yuv m=$RD/$OUTD/$1/$1-$2.mp4 w=1344 h=768 n z
  [ -s $f ] && return 0
  case $2 in *-z*x*-*) z=${2#*-z}; z=${z%%-*}; w=${z%x*}; h=${z#*x} ;; esac
  n=${2#*-n}; n=${n%%-*}
  $CPU ffmpeg -v error -y -i $m -map 0:v:0 -pix_fmt yuv420p -f rawvideo $f.tmp </dev/null || { echo "decode FAILED $1 $2"; return 1; }
  [ "$(stat -c %s $f.tmp)" = $((w * h * 3 / 2 * n)) ] || { echo "decode $1 $2: $(stat -c %s $f.tmp) bytes, not $w x $h x 1.5 x $n"; return 1; }
  mv $f.tmp $f; echo "decoded $1 $2 from its mp4: $w x $h, $n frames ($(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,pix_fmt,color_range,r_frame_rate -of csv=p=0 $m))"
}
for L in $ON $OFF; do for tok in "$@"; do dec $L $tok || rc=1; done; done
# The clips here are whole (staged before this job starts, each decode size-checked). look1603.sh skips a label with a
# file under 60 s old (its guard against a render job that still writes), so the fresh copies get an older time.
for L in $ON $OFF; do find $RD/$OUTD/$L $RD/$OUTD/$L/frames -maxdepth 1 -type f -mmin -3 -exec touch -d '10 minutes ago' {} +; done
bash look1603.sh $ON $OFF "$@"; r=$?; echo "look rc $r"; [ $r = 0 ] || rc=1
for tok in "$@"; do
  bash pair1603.sh $ON $OFF $tok $O; r=$?; echo "pair $tok rc $r"; [ $r = 0 ] || rc=1
  P=$O/pair-$tok.mp4
  if [ -s $P ] && [ ! -s $O/stills/crop-$tok-f120.jpg ]; then
    n=$(ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 $P); last=$((n-1))
    $CPU ffmpeg -v error -y -i $P -vf "select='eq(n,0)+eq(n,8)+eq(n,24)+eq(n,120)+eq(n,$last)',scale=1600:-2" -vsync 0 -q:v 3 $O/stills/still-$tok-%d.jpg </dev/null
    $CPU ffmpeg -v error -y -i $P -filter_complex "[0:v]select='eq(n,120)',split[a][b];[a]crop=640:360:(iw/2-640)/2:(ih/2-360)/2[c1];[b]crop=640:360:iw/2+(iw/2-640)/2:(ih/2-360)/2[c2];[c1][c2]hstack" -vsync 0 -frames:v 1 -q:v 2 $O/stills/crop-$tok-f120.jpg </dev/null
    echo "stills $tok rc $?"
  fi
  # CROP2X=1 (the Update's 10 s pair): 2x crops of the colour row, OFF left | ON right, at frames 8, 24 and 120: a
  # 384x384 window at the centre of each clip and one a third of the way down, pixels doubled (no filtering).
  if [ "${CROP2X:-0}" = 1 ] && [ -s $P ] && [ ! -s $O/stills/crop2x-$tok-f120.png ]; then
    for fr in 8 24 120; do
      $CPU ffmpeg -v error -y -i $P -filter_complex "[0:v]select='eq(n,$fr)',split=4[a][b][c][d];[a]crop=384:384:(iw/2-384)/2:(ih/2-384)/2[c1];[b]crop=384:384:iw/2+(iw/2-384)/2:(ih/2-384)/2[c2];[c]crop=384:384:(iw/2-384)/2:ih/6-192[c3];[d]crop=384:384:iw/2+(iw/2-384)/2:ih/6-192[c4];[c3][c4]hstack[t];[c1][c2]hstack[m];[t][m]vstack,scale=iw*2:ih*2:flags=neighbor" -vsync 0 -frames:v 1 $O/stills/crop2x-$tok-f$fr.png </dev/null
      echo "crop2x $tok f$fr rc $?"
    done
  fi
  $CPU $PY -I eye1603.py $RD/$OUTD $ON $OFF $tok $O/look/eye-1603; r=$?; echo "eye $tok rc $r"; [ $r = 0 ] || rc=1
done
echo "JOB1603 DONE rc=$rc $(date -u '+%F %T') UTC, load $(cut -d' ' -f1-3 /proc/loadavg)"
