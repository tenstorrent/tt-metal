#!/bin/bash
# task 1446: the model-free steps between the three HyperFlow Flash CPU reference renders and the read of their rows.
# For each seed, in a loop every 4 minutes:
#   - compares the start-noise record of task 1445's device twin with the noise the reference was rendered from
#     (task 1420's rows, sha256 of the float32 bytes): /home/smarton/fasth3/data/t1446/noise-s<S>.cmp;
#   - once the watcher's post step has ended (post-<box>-s<S>/DONE): the reference's VBench rows on the scoring list
#     and the reference's own read (read-s<S>-ref.txt);
#   - once the twin's export clip of task 1445 is there with 107 frames: a copy named for rows1420.py (arm A), the
#     post step again with the twin, the twin's VBench rows and the pair's read (read-s<S>.txt), then pairs-s<S>.done.
# It judges nothing and posts no rows: the waking worker reads the sheets first, then the numbers.
# Safe to rerun from the start: every step is skipped once its file exists.
#   ttp detach pairs1446 --resumable --idle-ok "waits on the Beanfield renders and task 1445's twins" -- bash pairs1446.sh
set -u
R=/home/smarton/fasth3/tt-metal; T=$R/tt-project; E=$T/t1446; TTP=$T/harness/bin/ttp
D=/home/smarton/fasth3/data/t1446; X=/home/smarton/fasth3/data/t1445; LOG=$D/pairs1446.log
declare -A BOX=([44]=yyz2-d30u08 [42]=yyz2-c28u02 [43]=yyz2-b20u20)
declare -A WV=([42]=983304346682b242d05f32eb45aea64fd0d0208f5c305ac8470df7d7cad0ffe3 [43]=8507da4331f361f4ddb2b9cc127340d3e4dc4e949970d62f7d6b8d87e1acb3d0 [44]=291b63a011ae4d3c7d0a0f122c24e72858d8d79d8947bea5e06ff7e419123f49)
declare -A WA=([42]=bb0049736757635b6fd6f67f958c2cceda992f136480159570327cddb92784c0 [43]=95aa470226dcbd33a9db3ad1a841c1dadddd2b6ef62aa5ccf6ef4126dc9f4e4e [44]=52374fc7a3026b0ccdf24dca1e5064cdeaf40316ad010baef510e1a0d472b49f)
END=$(( $(date +%s) + ${HOURS:-9} * 3600 )); vbpid=0; vbstarts=0
cd "$R" || exit 1
mkdir -p "$D/vb" "$D/twins"
say() { echo "[$(date -u +%FT%TZ)] $*" >> "$LOG"; }
pst() { TZ=America/Los_Angeles date +"%H:%M PST %m-%d"; }
age() { echo $(( $(date +%s) - $(stat -c %Y "$1") )); }

noise_check() {  # the twin's own record of its start noise against the reference's
  local S=$1 j r v a
  [ -e "$D/noise-s$S.cmp" ] && return 0
  for j in "$X"/out/*/noise/flashA-*-n107-s"$S".json; do
    [ -f "$j" ] || continue
    r=$(python3 -I -c 'import json, sys
m = json.load(open(sys.argv[1])); v = m.get("video", {}); a = m.get("audio", {})
print("x".join(str(i) for i in v.get("shape", [])), v.get("sha256_of_bytes"), a.get("sha256_of_bytes"), v.get("dtype"), m.get("tree"))' "$j" 2> /dev/null)
    set -- $r
    if [ "${1:-}" != 32256x96 ]; then
      [ -n "${1:-}" ] && continue  # a record of another shape
      [ "$(age "$j")" -ge 180 ] && { echo "UNREADABLE: $j could not be parsed" > "$D/noise-s$S.cmp.tmp"; mv "$D/noise-s$S.cmp.tmp" "$D/noise-s$S.cmp"; say "seed $S noise: unreadable $j"; }
      continue
    fi
    v=$2; a=$3
    if [ "$v" = "${WV[$S]}" ] && [ "$a" = "${WA[$S]}" ]; then
      echo "equal: the twin's record $j (rows $1 $4, tree $5) has video sha256 ${v:0:16} and audio ${a:0:16}, the reference's noise" > "$D/noise-s$S.cmp.tmp"
    else
      echo "DIFFERS: the twin's record $j (rows $1 $4, tree $5) has video $v audio $a; the reference was rendered from video ${WV[$S]} audio ${WA[$S]}" > "$D/noise-s$S.cmp.tmp"
    fi
    mv "$D/noise-s$S.cmp.tmp" "$D/noise-s$S.cmp"; say "seed $S noise: $(head -c 300 "$D/noise-s$S.cmp")"
    return 0
  done
}

addvb() {  # addvb CLIP ARM SEED: two rows on the scoring list, the quick dimensions apart from motion_smoothness
  grep -q " t1446-$2-s$3 " "$D/vb/list.txt" 2> /dev/null && return 0
  echo "$1 t1446-$2-s$3 subject_consistency,background_consistency,imaging_quality $D/vb/$2-s$3-fast.log" >> "$D/vb/list.txt"
  echo "$1 t1446-$2-s$3-ms motion_smoothness $D/vb/$2-s$3-ms.log" >> "$D/vb/list.txt"
}

vbleft() { local n=0 f tag dims log; [ -s "$D/vb/list.txt" ] || { echo 0; return; }
  while read -r f tag dims log; do grep -q '^VB ' "$log" 2> /dev/null || n=$((n + 1)); done < "$D/vb/list.txt"; echo $n; }

vb() {  # one scoring list at a time (fasth3-score takes its places and sends a long list to exabox by itself)
  [ "$vbpid" != 0 ] && kill -0 "$vbpid" 2> /dev/null && return 0
  [ "$(vbleft)" = 0 ] && return 0
  [ $vbstarts -ge 8 ] && return 0
  vbstarts=$((vbstarts + 1)); cp "$D/vb/list.txt" "$D/vb/list.run$vbstarts.txt"
  "$T/harness/bin/fasth3-score" --list "$D/vb/list.run$vbstarts.txt" >> "$D/vb/score.log" 2>&1 < /dev/null &
  vbpid=$!; say "scoring list started (start $vbstarts, pid $vbpid, $(vbleft) rows left)"
}

step() {
  local S=$1 b=${BOX[$1]} P REF tc copy nf prc rrc
  P=$D/post-$b-s$S; REF=$D/ref-$b-s$S
  noise_check "$S"
  [ -f "$P/DONE" ] || return 0
  if [ ! -e "$D/read-s$S-ref.txt" ] && [ ! -e "$D/pairs-s$S.done" ]; then
    addvb "$P/ref-s$S.mp4" ref "$S"; vb
    bash "$E/read1446.sh" "$S" "$b" > "$D/read-s$S-ref.txt.tmp" 2>&1; mv "$D/read-s$S-ref.txt.tmp" "$D/read-s$S-ref.txt"
    say "seed $S: the reference's own read is in $D/read-s$S-ref.txt"
  fi
  { [ -e "$D/pairs-s$S.done" ] || [ -e "$D/pairs-s$S.failed" ]; } && return 0
  tc=$X/post/clips/flashA-ex4s-n107-f6-a-s$S-raw.mp4
  [ -f "$tc" ] || return 0
  [ "$(age "$tc")" -ge 60 ] || return 0
  nf=$(/usr/bin/ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 "$tc" 2> /dev/null | head -n 1)
  if [ "$nf" != 107 ]; then
    [ "$(age "$tc")" -ge 900 ] && { echo "the twin clip $tc has '$nf' frames, not 107" > "$D/pairs-s$S.failed"; say "seed $S: twin clip with $nf frames"; }
    return 0
  fi
  copy=$D/twins/hfa-ex4s-n107-f6-a-s$S-raw.mp4
  cp "$tc" "$copy.tmp" && mv "$copy.tmp" "$copy" || { say "seed $S: the twin clip was not copied"; return 0; }
  echo "hfa-s$S=$copy" > "$D/twins-s$S.list"
  REFDIR=$REF REFCLIP=$P/ref-s$S.mp4 OUT=$P "$E/post1446.sh" "$S" "hfa-s$S=$copy" >> "$LOG" 2>&1; prc=$?
  if [ $prc != 0 ]; then echo "post1446.sh rc $prc with the twin (log $LOG)" > "$D/pairs-s$S.failed"; say "seed $S: post rc $prc"; return 0; fi
  addvb "$copy" hfa "$S"; vb
  bash "$E/read1446.sh" "$S" "$b" > "$D/read-s$S.txt.tmp" 2>&1; rrc=$?; mv "$D/read-s$S.txt.tmp" "$D/read-s$S.txt"
  if [ $rrc = 0 ]; then date -u +%FT%TZ > "$D/pairs-s$S.done"; else echo "read1446.sh rc $rrc ($D/read-s$S.txt)" > "$D/pairs-s$S.failed"; fi
  say "seed $S: pair read rc $rrc in $D/read-s$S.txt"
  "$TTP" note "t1446: the pair inputs of seed $S (Flash CPU reference beside the device twin of arm A, $tc) are on blx04 at $(pst): $D/read-s$S.txt (read rc $rrc), sheets in $D/look-s$S; start-noise check: $(head -c 200 "$D/noise-s$S.cmp" 2> /dev/null || echo 'no twin record found'). The look and the rows follow from the task's next run." > /dev/null 2>&1
  "$TTP" obligation progress o569 "Flash CPU reference seed $S: pair inputs beside the device twin on blx04 at $(pst), $D/read-s$S.txt" --task 1446 > /dev/null 2>&1
}

say "start (pid $$), until $(TZ=America/Los_Angeles date -d "@$END" +"%H:%M PST %m-%d")"
while :; do
  open=0
  for S in 44 42 43; do
    step "$S"
    { [ -e "$D/pairs-s$S.done" ] || [ -e "$D/pairs-s$S.failed" ]; } || open=$((open + 1))
  done
  vb
  if [ $open = 0 ] && { [ "$(vbleft)" = 0 ] || [ $vbstarts -ge 8 ]; } && ! { [ "$vbpid" != 0 ] && kill -0 "$vbpid" 2> /dev/null; }; then
    say "all three seeds settled, scoring rows left $(vbleft)"; exit 0
  fi
  if [ "$(date +%s)" -ge "$END" ]; then
    say "time is up with $open seed(s) without a pair and $(vbleft) scoring rows left"
    [ "$vbpid" != 0 ] && kill -0 "$vbpid" 2> /dev/null && wait "$vbpid"
    exit 0
  fi
  sleep 240
done
