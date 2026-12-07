#!/bin/bash
# Task 1417 (blx04, detached): when a Beanfield box reports a clip of bf-post.txt DONE, encode it there (bfenc1417.sh), copy
# the clip and its small records back to /home/smarton/fasth3/data/t1417/bf/<KEY>/ and make the rows' inputs with post1417.sh in
# /home/smarton/fasth3/data/t1417/post/<NAME>/ (DONE there wakes the task's probe; GIVEUP after 5 failed tries does too).
# bf-post.txt: BOX KEY SEED NAME TWIN.mp4 (- for none); it is read again on every pass, so lines may be added.
# One pass every 3 minutes over ssh, read-only on the box but for the encode. Ends when every line has its DONE or GIVEUP.
set -u
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t1417; D=/home/smarton/fasth3/data/t1417; RB=/home/smarton/fasth3-ref1417
S="ssh -o BatchMode=yes -o ConnectTimeout=10"
say() { echo "[$(TZ=America/Los_Angeles date +'%m-%d %H:%M:%S PST')] $*"; }
miss() { n=$(( $(cat "$1/tries" 2> /dev/null || echo 0) + 1 )); echo $n > "$1/tries"; say "$2 (try $n)"; [ $n -ge 5 ] && echo "$2" > "$1/GIVEUP"; }
while :; do
  left=0
  while read -r box key seed name twin <&3; do
    [ -n "${box:-}" ] || continue
    O=$D/post/$name; C=$D/bf/$key
    { [ -e "$O/DONE" ] || [ -e "$O/GIVEUP" ]; } && continue
    left=$((left + 1))
    timeout 20 $S "$box" "grep -q ' DONE $key in ' $RB/results.txt" < /dev/null 2> /dev/null || continue
    say "$name: $key is DONE on $box"
    mkdir -p "$O" "$C"
    timeout 900 $S "$box" "bash $RB/code/bfenc1417.sh $key" < /dev/null >> "$O/enc.log" 2>&1 || { miss "$O" "$name: the encode on $box failed"; continue; }
    timeout 1700 rsync -az --partial -e "$S" --include='*.mp4' --include='*.json' --include='audio.wav' --include='run.log' \
      --include='start-picture.png' --exclude='*' "$box:$RB/ref/$key/" "$C/" < /dev/null >> "$O/copy.log" 2>&1 || { miss "$O" "$name: the copy from $box failed"; continue; }
    [ -s "$C/$key.mp4" ] || { miss "$O" "$name: no $key.mp4 after the copy"; continue; }
    tw=(); [ "$twin" != "-" ] && tw=("twin-s$seed=$twin")
    REFNAME=$name REFCLIP=$C/$key.mp4 OUT=$O bash "$T/post1417.sh" "$seed" "${tw[@]}" < /dev/null >> "$O/post.log" 2>&1 \
      && say "$name: rows' inputs are in $O" || miss "$O" "$name: post1417.sh failed (see $O/post.log)"
  done 3< "$T/bf-post.txt"
  [ $left = 0 ] && { say "every clip of bf-post.txt is done"; break; }
  sleep 180
done
