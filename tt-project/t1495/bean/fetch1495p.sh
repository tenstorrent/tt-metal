#!/bin/bash
# Task 1495: the fetch of fetch1495.sh as several rsync streams at once. One stream gets about 23 KB/s over the
# route, two got 43 KB/s (run 6642, 15:50 EST 12-11), so the 290 MB of frames go as 6 streams of about 40 frames.
# Same markers and sha256 checks, read-only on the box; it never writes <ARM>/CLIP (arm N's chain starts on W/CLIP).
#   part 1  frames 0000-0024 and 0120          -> <ARM>/FRAMES-FIRST   (2 streams)
#   part 2  all frames, json, logs             -> <ARM>/FRAMES         (6 streams)
#   part 3  the rest (latents, saved forwards) -> <ARM>/FETCHED        (4 streams)
# usage: fetch1495p.sh ARM BOX REMOTE_OUT [TRIES a stream]; exit 0 all parts here | 1 tries used up (a rerun resumes)
set -u
ARM=$1; b=$2; O=$3; N=${4:-150}
D=${T1495_DATA:-/home/smarton/fasth3/data/t1495}/$ARM
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
say() { echo "[fetch1495p $ARM $(TZ=America/Toronto date +'%m-%d %H:%M:%S EST')] $*" | tee -a "$D/fetch.log"; }
mkdir -p "$D/out/frames" "$D/fetch"
[ -s "$D/out/out.sha256" ] || { say "no out.sha256 in $D/out: relaunch go1495.sh $ARM once to make it"; exit 1; }
PIDS=()
stream() {  # id, rsync arguments: tries until rsync ends with rc 0, in the background
  local id=$1; shift
  ( for i in $(seq 1 "$N"); do
      timeout 600 rsync -a --partial --timeout=60 -e "$SSH" "$@" < /dev/null > "$D/fetch/$id.txt" 2>&1 && exit 0
      sleep 15
    done; exit 1 ) &
  PIDS+=($!)
}
finish() {  # name, marker, grep -E pattern on the sha256 list's paths: waits for the streams, then checks
  local name=$1 mark=$2 pat=$3 p bad=0 n
  while :; do
    local live=0
    for p in "${PIDS[@]}"; do kill -0 "$p" 2> /dev/null && live=$((live + 1)); done
    echo "$(date +%s) $name: $live streams run, $(ls "$D/out/frames" | wc -l) frames, $(du -sm "$D/out" | cut -f1) MB here" > "$D/fetch.progress"
    [ "$live" = 0 ] && break
    sleep 30
  done
  for p in "${PIDS[@]}"; do wait "$p" || bad=$((bad + 1)); done
  PIDS=()
  [ "$bad" = 0 ] || { say "$name: $bad streams used up their $N tries; a rerun resumes"; return 1; }
  if (cd "$D/out" && grep -E "$pat" out.sha256 | sha256sum -c --quiet) > "$D/fetch-check-$name.txt" 2>&1; then
    n=$(grep -cE "$pat" "$D/out/out.sha256")
    echo "$(TZ=America/Toronto date +'%m-%d %H:%M EST'): $n files of $name from $b:$O are in $D/out, equal to the box's sha256 list" > "$D/$mark"
    say "$name: $n files here and equal by sha256"
    "$TTP" progress report result --key "$ARM-$name" "arm $ARM: $n files of $name fetched and equal by sha256" > /dev/null 2>&1 || true
    return 0
  fi
  say "$name: every stream ended with rc 0 but the check fails: $(head -n 1 "$D/fetch-check-$name.txt" | cut -c1-200)"; return 1
}
fr() {  # id, frame patterns...: one stream of frames
  local id=$1 a=() g; shift
  for g in "$@"; do a+=(--include "$g.png"); done
  stream "$id" "${a[@]}" --exclude '*' "$b:$O/frames/" "$D/out/frames/"
}
if [ ! -e "$D/FRAMES-FIRST" ]; then
  fr first-a '00[01][0-9]'; fr first-b '002[0-4]' '0120'
  finish first FRAMES-FIRST ' \./frames/(00[01][0-9]|002[0-4]|0120)\.png$' || exit 1
fi
if [ ! -e "$D/FRAMES" ]; then
  fr f1 '00[0-3][0-9]'; fr f2 '00[4-7][0-9]'; fr f3 '00[89][0-9]' '01[01][0-9]'
  fr f4 '01[2-5][0-9]'; fr f5 '01[6-9][0-9]'; fr f6 '02[0-9][0-9]'
  stream meta --include '*.json' --include '*.log' --exclude '*' "$b:$O/" "$D/out/"
  finish frames FRAMES ' \./(frames/[0-9]+\.png|[^/]*\.json|[^/]*\.log)$' || exit 1
fi
if [ ! -e "$D/FETCHED" ]; then
  X=(--exclude '*-blk.*' --exclude pid --exclude py.pid --exclude watchdog.log --exclude 'out.sha256*')
  stream r1 "${X[@]}" --include 'frames-p1/' --include 'frames-p1/*' --exclude '*' "$b:$O/" "$D/out/"
  stream r2 "${X[@]}" --include 'p1-*' --exclude '*' "$b:$O/" "$D/out/"
  stream r3 "${X[@]}" --include 'p2-*' --exclude '*' "$b:$O/" "$D/out/"
  stream r4 "${X[@]}" --exclude 'frames/' --exclude 'frames-p1/' --exclude 'p1-*' --exclude 'p2-*' "$b:$O/" "$D/out/"
  finish rest FETCHED ' \./' || exit 1
fi
exit 0
