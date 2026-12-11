#!/bin/bash
# Task 1495: fetch a finished arm's clip from its box while the route is cut every few minutes (relayer note of
# 10:40 PST 12-10): many short tries, rsync --partial, what the read needs first. Read-only on the box.
#   part 1  frames 0000-0024 and 0120          -> <ARM>/FRAMES-FIRST
#   part 2  all frames, json, logs             -> <ARM>/FRAMES
#   part 3  the rest (latents, saved forwards) -> <ARM>/FETCHED
# Each marker is written only when the files equal the box's sha256 list (out.sha256, made by watch1495.sh).
# It never writes <ARM>/CLIP: the run that has read the frames does (arm N's chain starts on W/CLIP).
# usage: fetch1495.sh ARM BOX REMOTE_OUT [TRIES]; exit 0 all three parts here | 1 tries used up (a rerun resumes)
set -u
ARM=$1; b=$2; O=$3; N=${4:-150}
D=${T1495_DATA:-/home/smarton/fasth3/data/t1495}/$ARM
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
say() { echo "[fetch1495 $ARM $(TZ=America/Toronto date +'%m-%d %H:%M:%S EST')] $*" | tee -a "$D/fetch.log"; }
get() { timeout 600 rsync -a --partial --timeout=60 -e "$SSH" "$@" < /dev/null > "$D/fetch-rsync.txt" 2>&1; }
mkdir -p "$D/out/frames"
[ -s "$D/out/out.sha256" ] || { say "no out.sha256 in $D/out: relaunch go1495.sh $ARM once to make it"; exit 1; }
part() {  # name, marker, grep -E pattern on the sha256 list's paths, rsync arguments
  local name=$1 mark=$2 pat=$3 i; shift 3
  [ -e "$D/$mark" ] && return 0
  for i in $(seq 1 "$N"); do
    if get "$@"; then
      if (cd "$D/out" && grep -E "$pat" out.sha256 | sha256sum -c --quiet) > "$D/fetch-check-$name.txt" 2>&1; then
        n=$(grep -cE "$pat" "$D/out/out.sha256")
        echo "$(TZ=America/Toronto date +'%m-%d %H:%M EST'): $n files of $name from $b:$O are in $D/out, equal to the box's sha256 list" > "$D/$mark"
        say "$name: $n files here and equal by sha256 (try $i)"; return 0
      fi
      say "$name: rsync ended with rc 0 but the check fails: $(head -n 1 "$D/fetch-check-$name.txt" | cut -c1-200)"
    fi
    echo "$(date +%s) $name try $i of $N: $(ls "$D/out/frames" | wc -l) frames, $(du -sm "$D/out" | cut -f1) MB here" > "$D/fetch.progress"
    sleep 20
  done
  say "$name: not complete after $N tries; a rerun resumes"; return 1
}
part first FRAMES-FIRST ' \./frames/(00[01][0-9]|002[0-4]|0120)\.png$' \
  --include '00[01][0-9].png' --include '002[0-4].png' --include '0120.png' --exclude '*' "$b:$O/frames/" "$D/out/frames/" || exit 1
part frames FRAMES ' \./(frames/[0-9]+\.png|[^/]*\.json|[^/]*\.log)$' \
  --include 'frames/' --include 'frames/*.png' --include '*.json' --include '*.log' --exclude '*' "$b:$O/" "$D/out/" || exit 1
part rest FETCHED ' \./' \
  --exclude '*-blk.*' --exclude pid --exclude py.pid --exclude watchdog.log --exclude 'out.sha256*' "$b:$O/" "$D/out/" || exit 1
exit 0
