#!/bin/bash
# eqenc1745.sh: the equal-encode step of the Console columns (message id 5185). Each of our clips that has a row (the 14
# as-served rows of task 1712 and the Flash arms of task 1736 with their stock twins) is re-encoded video only to the video
# bit rate ffprobe reads on TT Console's clip of the same job kind and seed: x264 veryfast, two-pass average bit rate,
# yuv420p, 4 threads. One process at a time through fasth3-cpu; writes /home/smarton/fasth3/data/console-lines/eq/<name>.mp4
# and the list eq/LIST.tsv (name, source, kind, seed, target bit/s, got bit/s).
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/console-lines; CPU=$P/harness/bin/fasth3-cpu
EQ=$D/eq; mkdir -p $EQ/tmp; cd $P/t1745
T1712=/home/smarton/fasth3/data/t1712/enc; FS=/home/smarton/fasth3/data/flash-sol/post
kindof() { case $1 in
  *em-ex4t*) echo emt;; *-mos-*|*hmos*|*lmos*) echo t;; *-e-s*|*em-ex4fl*) echo e;; *) echo a;; esac; }
cbr() { # kind seed -> Console video bit rate
  local tok; case $1 in e) tok=ttc-lx-ex4s-e;; a) tok=ttc-lx-ex4s-a;; t) tok=ttc-lx-mos-t;; emt) tok=ttc-lx-ex4s-t;; esac
  ffprobe -v error -select_streams v:0 -show_entries stream=bit_rate -of csv=p=0 $D/clips/$tok-s$2/$tok-s$2.mp4 2>/dev/null; }
LIST=$EQ/jobs.tsv; : > $LIST
for f in $T1712/*-s4[234].mp4; do b=$(basename $f .mp4); case $b in pair-*|*-p7[0-9]*) continue;; esac
  echo -e "$b\t$f\t$(kindof $b)\t${b##*-s}" >> $LIST; done
for arm in fl1736-sol6 fl1736-sol5d1; do for f in $FS/$arm-vs-fl1736-stock/clips/*-s4[234]-raw.mp4; do b=$(basename $f -raw.mp4)
  echo -e "$b\t$f\t$(kindof $b)\t${b##*-s}" >> $LIST
  s=${b/$arm/fl1736-stock}; [ -s $EQ/../eq/$s.mp4 ] || grep -q "^$s	" $LIST || echo -e "$s\t$FS/$arm-vs-fl1736-stock/clips/$s-raw.mp4\t$(kindof $s)\t${s##*-s}" >> $LIST; done; done
while IFS=$'\t' read -r name src kind seed; do
  case $name in fl1736-*) [ "${SET:-all}" = rest ] && continue;; *) [ "${SET:-all}" = flash ] && continue;; esac
  [ -n "${NAME:-}" ] && [ "$name" != "$NAME" ] && continue
  [ -s $EQ/$name.mp4 ] && continue
  mkdir $EQ/tmp/lock-$name 2>/dev/null || continue   # one stream per clip (two encode streams, 01:48 PST update)
  br=$(cbr $kind $seed); [ -n "$br" ] || { echo "eqenc1745: no Console rate for $kind s$seed"; continue; }
  pl=$EQ/tmp/$name
  $CPU ffmpeg -nostdin -loglevel error -y -i $src -an -c:v libx264 -preset veryfast -b:v $br -pix_fmt yuv420p -threads 4 -pass 1 -passlogfile $pl -f null /dev/null &&
  $CPU ffmpeg -nostdin -loglevel error -y -i $src -an -c:v libx264 -preset veryfast -b:v $br -pix_fmt yuv420p -threads 4 -pass 2 -passlogfile $pl $EQ/$name.tmp.mp4 &&
  mv $EQ/$name.tmp.mp4 $EQ/$name.mp4 || { echo "eqenc1745: FAILED $name"; continue; }
  rm -f $pl*.log $pl*.mbtree
  got=$(ffprobe -v error -select_streams v:0 -show_entries stream=bit_rate -of csv=p=0 $EQ/$name.mp4)
  echo -e "$name\t$src\t$kind\t$seed\t$br\t$got" >> $EQ/LIST.tsv
  echo "eqenc1745: $name target $br got $got $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
  tt-project/harness/bin/ttp progress report result --key "eq-$name" "equal encode of $name" >/dev/null 2>&1
done < $LIST
echo "EQENC-END $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
