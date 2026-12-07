#!/bin/bash
# Task 1436 (blx04, detached, model-free): watch the Beanfield renders of bf-post.txt and do the mechanical steps.
# - one read-only look a pass at each box's results.txt and rows.txt, kept in /home/smarton/fasth3/data/t1436/watch/<BOX>.txt
# - at a clip's RATE row: the `RATE:` note with the measured seconds of the first full-size forward and the finish time, marked
#   as an estimate (watch/<NAME>.rate holds the text, watch/<NAME>.eta the estimated end; watch/<NAME>.rate.fail if the note failed)
# - obligation o569: a progress record at every new piece row or clip, a state line when 100 minutes pass with none
#   (watch/progress.last holds the time of the last record that was taken)
# - when a box reports a clip DONE: encode it there (bfenc1436.sh), copy the clip and its small records back to
#   /home/smarton/fasth3/data/t1436/bf/<KEY>/ and make the rows' inputs with post1436.sh in /home/smarton/fasth3/data/t1436/post/<NAME>/
#   (DONE there wakes the task's probe; GIVEUP after 5 failed tries does too).
# bf-post.txt: BOX KEY SEED NAME TWIN.mp4 (- for none); it is read again on every pass, so lines may be added.
# One pass every 3 minutes. Ends when every line has its DONE or GIVEUP. BFPOST_TEST=<dir> runs one pass on the files of <dir>
# (no ssh, notes printed instead of sent).
set -u
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t1436; D=${BFPOST_TEST:-/home/smarton/fasth3/data/t1436}; RB=/home/smarton/fasth3-ref1436
W=$D/watch; mkdir -p "$W"
S="ssh -o BatchMode=yes -o ConnectTimeout=10"
ttp() { if [ -n "${BFPOST_TEST:-}" ]; then echo "ttp $*"; else "$ROOT/tt-project/harness/bin/ttp" "$@" > /dev/null 2>&1; fi; }
say() { echo "[$(TZ=America/Los_Angeles date +'%m-%d %H:%M:%S PST')] $*"; }
pst() { TZ=America/Los_Angeles date -d "@$1" +'%H:%M PST'; }
miss() { n=$(( $(cat "$1/tries" 2> /dev/null || echo 0) + 1 )); echo $n > "$1/tries"; say "$2 (try $n)"; [ $n -ge 5 ] && echo "$2" > "$1/GIVEUP"; }
cell() {
  case $1 in
    cpu-served4-s43) echo "A-s43 (old Eros, served recipe: one pass of 4 full-size forwards, Euler, seed 43)" ;;
    cpu-q7r-s44) echo "B-q7r (old Eros reference-picture clip, published q7r weights, one pass of 4 forwards, Euler, seed 44)" ;;
    *) echo "$1" ;;
  esac
}
rate() {  # rate BOX KEY NAME: the RATE note, once, from the box's RATE row
  local box=$1 key=$2 name=$3 r t1 fs ps th f4 end txt
  [ -e "$W/$name.rate" ] && return 0
  r=$(sed '/^==ROWS/,$d' "$W/$box.txt" | grep " RATE $key: " | head -1)
  [ -n "$r" ] || return 0
  t1=$(date -u -d "${r%% *}" +%s 2> /dev/null)
  fs=$(echo "$r" | sed -n 's/.* took \([0-9][0-9.]*\) s (piece \([0-9][0-9]*\) s .*/\1/p')
  ps=$(echo "$r" | sed -n 's/.* took \([0-9][0-9.]*\) s (piece \([0-9][0-9]*\) s .*/\2/p')
  th=$(echo "$r" | sed -n 's/.*), \([0-9]* threads on cpus [0-9,-]*\), forwards kept.*/\1/p')
  if [ -z "$t1" ] || [ -z "$fs" ] || [ -z "$ps" ] || [ "$ps" -lt 600 ] || [ "$ps" -gt 40000 ]; then
    [ -e "$W/$name.rate.fail" ] || { echo "unreadable RATE row: $r" > "$W/$name.rate.fail"; say "$name: RATE row not readable: $r"; }
    return 0
  fi
  f4=$(( t1 + 3 * ps )); end=$(( f4 + 1200 ))
  txt="RATE: clip $(cell "$name"), 107 frames 1344x768, the authors' code on the host CPU of $box, float32, ${th:-26 threads}: the first full-size forward took $(printf '%.0f' "$fs") s ($ps s with the load and encode stages before it), kept at $(pst "$t1"). Estimate, not measured: forward 4 kept about $(pst "$f4") (3 more pieces of $ps s), the clip with decode and export about $(pst "$end"). Rows: $W/$box.txt"
  if ttp note "$txt"; then echo "$txt" > "$W/$name.rate"; echo "$end" > "$W/$name.eta"; rm -f "$W/$name.rate.fail"; date +%s > "$W/note.last"; say "$name: RATE note sent"
  else echo "ttp note failed at $(date -u +%FT%TZ): $txt" > "$W/$name.rate.fail"; say "$name: the RATE note failed"; fi
}
state() {  # one line: where each clip stands, from the kept looks
  local box key seed name twin out="" p k
  while read -r box key seed name twin <&4; do
    [ -n "${box:-}" ] || continue
    if [ -e "$D/post/$name/DONE" ]; then out="$out$name: clip whole, rows' inputs in $D/post/$name. "; continue; fi
    p=$(sed -n '/^==ROWS/,$p' "$W/$box.txt" 2> /dev/null | grep " $key piece " | tail -1)
    k=$(echo "$p" | sed -n 's/.*forwards kept \([0-9]*\);.*/\1/p')
    out="$out$name on $box: ${k:-0} of 4 forwards kept$( [ -s "$W/$name.eta" ] && echo ", clip about $(pst "$(cat "$W/$name.eta")") (estimate)"), last look $( [ -e "$W/$box.txt" ] && pst "$(stat -c %Y "$W/$box.txt")" || echo none). "
  done 4< "$T/bf-post.txt"
  echo "$out"
}
last=$(cat "$W/progress.last" 2> /dev/null || date +%s); seen=$(cat "$W/count" 2> /dev/null || echo -1)
while :; do
  left=0; count=0
  while read -r box key seed name twin <&3; do
    [ -n "${box:-}" ] || continue
    O=$D/post/$name; C=$D/bf/$key
    if [ -z "${BFPOST_TEST:-}" ]; then
      timeout 25 $S "$box" "cat $RB/results.txt; echo ==ROWS; cat $RB/rows.txt 2> /dev/null; echo ==END" < /dev/null > "$W/$box.tmp" 2> /dev/null \
        && grep -q '^==END' "$W/$box.tmp" && mv "$W/$box.tmp" "$W/$box.txt"
    fi
    [ -e "$W/$box.txt" ] && count=$(( count + $(sed -n '/^==ROWS/,$p' "$W/$box.txt" | grep -c " $key piece ") ))
    if [ -e "$O/DONE" ] || [ -e "$O/GIVEUP" ]; then count=$((count + 1)); continue; fi
    left=$((left + 1))
    [ -e "$W/$box.txt" ] || continue
    rate "$box" "$key" "$name"
    sed '/^==ROWS/,$d' "$W/$box.txt" | grep -q " DONE $key in " || continue
    [ -n "${BFPOST_TEST:-}" ] && { say "$name: DONE row seen (test: no encode)"; continue; }
    say "$name: $key is DONE on $box"
    mkdir -p "$O" "$C"
    timeout 900 $S "$box" "bash $RB/code/bfenc1436.sh $key" < /dev/null >> "$O/enc.log" 2>&1 || { miss "$O" "$name: the encode on $box failed"; continue; }
    timeout 1700 rsync -az --partial -e "$S" --include='*.mp4' --include='*.json' --include='audio.wav' --include='run.log' \
      --include='start-picture.png' --exclude='*' "$box:$RB/ref/$key/" "$C/" < /dev/null >> "$O/copy.log" 2>&1 || { miss "$O" "$name: the copy from $box failed"; continue; }
    [ -s "$C/$key.mp4" ] || { miss "$O" "$name: no $key.mp4 after the copy"; continue; }
    tw=(); [ "$twin" != "-" ] && tw=("twin-s$seed=$twin")
    REFNAME=$name REFCLIP=$C/$key.mp4 OUT=$O bash "$T/post1436.sh" "$seed" "${tw[@]}" < /dev/null >> "$O/post.log" 2>&1 \
      && say "$name: rows' inputs are in $O" || miss "$O" "$name: post1436.sh failed (see $O/post.log)"
  done 3< "$T/bf-post.txt"
  now=$(date +%s)
  if [ "$count" != "$seen" ] || [ $(( now - last )) -ge 6000 ]; then
    st=$(state)
    if [ "$seen" = -1 ]; then what="watcher started ($count piece rows so far)"; elif [ "$count" != "$seen" ]; then what="a new piece or clip ($count rows)"; else what="no new piece in 100 minutes ($count rows)"; fi
    if ttp obligation progress o569 "task 1436 CPU reference renders on Beanfield, $what: $st Looks: $W" --task 1436; then last=$now; echo "$now" > "$W/progress.last"; fi
    if [ $(( now - $(cat "$W/note.last" 2> /dev/null || echo 0) )) -ge 3600 ]; then
      ttp note "progress: task 1436 CPU reference renders, $what: $st Next look in 3 minutes by the watcher (tt-project/t1436/bfpost1436.sh); the task wakes at each clip's end." && echo "$now" > "$W/note.last"
    fi
    seen=$count; echo "$count" > "$W/count"; say "progress: $what: $st"
  fi
  [ $left = 0 ] && { say "every clip of bf-post.txt is done"; break; }
  [ -n "${BFPOST_TEST:-}" ] && break
  sleep 180
done
