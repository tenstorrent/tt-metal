#!/bin/bash
# t1891 land driver (run 7542). Sends no device job and resets nothing.
# 1. waits for the detached chain t1891-post2 of run 7523 (p1: the 18-clip sequence with the split on by its key,
#    on the exact land head 95f258fedcf1, serving's line fabric set);
# 2. checks the gate the tell-first note 9e5e23035498215c names: p1 (or its resend p1r2/p1r3) ended rc 0 with
#    18 of 18 clips, sum1891.py on the box says every clip is equal by place with nothing unequal, origin/ltx-rt
#    is still the head's parent 866e64f2e43c, tmp/land is clean at that head and adds at most 400 lines;
# 3. only then lands tmp/land with `ttp push --detach`, waits for that push and sends the `landed:` note.
# Safe to run twice: a push already started (tmp/land1891/marker) is only waited for; the note goes once.
# Lines start with LAND1891. Exit 0: landed. 3: a gate did not hold, nothing was pushed. 5: the push did not
# start or ended without landing. 6: a wait ran out.
set -uo pipefail
ROOT=/home/smarton/fasth3/tt-metal
TTP=$ROOT/tt-project/harness/bin/ttp
W=$ROOT/tt-project/worktrees/t1891
L=$W/tmp/land
CH=${T1891_LAND_CH:-$ROOT/tt-project/state/runs/7523/t1891-post2}
BOX=yyz2-d30u08
KIT=/mnt/raid/smarton/fasth3-d30u08/t1891
HEAD_WANT=95f258fedcf18542fb8cc8d0e1759deefda25963
TIP_WANT=866e64f2e43c
SUBJECT='tt_dit audio: send a halo row wider than a fabric packet in pieces'
WAIT_S=${T1891_LAND_WAIT_S:-4200}
PUSH_S=${T1891_LAND_PUSH_S:-5400}
OUT=${T1891_LAND_OUT:-$W/tmp/land1891}
NEED=${T1891_LAND_NEED:-95}   # clips sum1891.py must count: 77 before p1 and its 18
mkdir -p "$OUT"
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "LAND1891 $* (at $(now))"; }
stop() { # <exit code> <why>
  say "stop: $2"
  "$TTP" progress report failure --key t1891-land "$2" >/dev/null 2>&1
  exit "$1"
}
box() { timeout 90 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX "$1" 2>&1; }

if [ ! -s "$OUT/marker" ]; then
  # 1. the chain's end
  t0=$(date +%s)
  while :; do
    "$TTP" detach --check "$CH.rc" >/dev/null 2>&1; c=$?
    [ $c = 1 ] || break
    [ $(( $(date +%s) - t0 )) -lt "$WAIT_S" ] || stop 6 "the post2 chain did not end in $WAIT_S s"
    sleep 20
  done
  say "the post2 chain ended (check rc $c)"

  # 2a. p1 clean: rc 0 and 18 of 18 clips
  line=$(grep -E '^CHAINPOST p1(r2|r3)? rc: ' "$CH.log" | tail -n 1)
  case "$line" in
    "CHAINPOST p1"*" rc: 0 "*", least clips 18 of 18, at"*) ;;
    *) stop 3 "p1 is not clean, nothing is pushed: ${line:-no p1 line in the log of the chain}; $(grep '^CHAINPOST stop' "$CH.log" | tail -n 1 | cut -c1-200)" ;;
  esac
  tag=$(echo "$line" | awk '{print $2}')
  say "gate p1: $line"

  # 2b. every clip equal by place, nothing unequal, p1's 18 clips counted
  same=""
  for i in 1 2 3; do
    sum=$(box "cd $KIT && python3 bin/sum1891.py f3c f2 f2c f2b f4 f5 w1b p0r2 p0b $tag")
    echo "$sum" > "$OUT/sum.txt"
    same=$(echo "$sum" | grep '^SAME ' | tail -n 1)
    [ -n "$same" ] && break
    sleep 20
  done
  n=$(echo "$same" | grep -o '"clips": [0-9]*' | grep -o '[0-9]*$')
  case "$same" in
    *'"places": 18,'*'"frames_unequal": {}, "sound_unequal": {}'*) ;;
    *) stop 3 "the clips are not all equal by place, nothing is pushed: $(echo "${same:-no SAME line: $sum}" | cut -c1-400)" ;;
  esac
  [ "${n:-0}" -ge "$NEED" ] || stop 3 "sum1891.py counts ${n:-0} clips, under the $NEED that the 18 of p1 make: nothing is pushed"
  say "gate equal: $(echo "$same" | cut -c1-200)"

  # 2c. the tip, the head, the size
  ok=1
  for i in 1 2 3; do timeout 120 git -C "$L" fetch -q origin ltx-rt && { ok=0; break; }; sleep 20; done
  [ $ok = 0 ] || stop 3 "git fetch origin ltx-rt failed 3 times, nothing is pushed"
  tip=$(git -C "$L" rev-parse FETCH_HEAD); head=$(git -C "$L" rev-parse HEAD)
  [ "$head" = "$HEAD_WANT" ] || stop 3 "tmp/land is at ${head:0:12}, not ${HEAD_WANT:0:12}: nothing is pushed"
  case "$tip" in
    "$TIP_WANT"*) ;;
    *) stop 3 "origin/ltx-rt moved to ${tip:0:12} (the parent of the head is $TIP_WANT): rebase, CPU test, review lane and the device job on the new head come first; nothing is pushed" ;;
  esac
  [ -z "$(git -C "$L" status --porcelain)" ] || stop 3 "tmp/land is not clean, nothing is pushed"
  added=$(git -C "$L" diff --numstat "$tip...$head" | awk '{s+=$1} END {print s+0}')
  [ "$added" -le 400 ] || stop 3 "the head adds $added lines, over 400: nothing is pushed"
  say "gate head: ${head:0:12} on tip ${tip:0:12}, $added added lines"

  [ -z "${T1891_LAND_DRY:-}" ] || { say "dry: the gates hold, nothing is pushed"; exit 0; }

  # 3. the push
  out=$(cd "$L" && "$TTP" push --detach 2>&1); prc=$?
  echo "$out" > "$OUT/push-start.txt"
  marker=$(echo "$out" | sed -n 's/^marker: //p' | tail -n 1)
  [ $prc = 0 ] && [ -n "$marker" ] \
    || stop 5 "ttp push --detach did not start (rc $prc): $(echo "$out" | tail -n 4 | tr '\n' ' ' | cut -c1-600)"
  echo "$marker" > "$OUT/marker.new" && mv "$OUT/marker.new" "$OUT/marker"
  say "push started: $marker"
fi
marker=$(cat "$OUT/marker")

t1=$(date +%s)
while :; do
  "$TTP" push --result "$marker" >/dev/null 2>&1; c=$?
  [ $c = 1 ] || break
  [ $(( $(date +%s) - t1 )) -lt "$PUSH_S" ] || stop 6 "the push still runs after $PUSH_S s (marker $marker)"
  sleep 30
done
"$TTP" push --result "$marker" --pushed > "$OUT/push-result.txt" 2>&1; c=$?
[ $c = 0 ] || stop 5 "the push ended without landing (rc $c): $(tail -n 4 "$OUT/push-result.txt" | tr '\n' ' ' | cut -c1-600)"

timeout 120 git -C "$L" fetch -q origin ltx-rt
new=$(git -C "$L" rev-parse FETCH_HEAD)
landed=$(git -C "$L" log -1 --format=%H --fixed-strings --grep="$SUBJECT" FETCH_HEAD)
[ -n "$landed" ] || stop 5 "the push says it landed, but no commit '$SUBJECT' is on origin/ltx-rt ${new:0:12}"
echo "$landed $new $(now)" > "$OUT/landed"
say "landed: $landed, origin/ltx-rt ${new:0:12}"
if [ ! -e "$OUT/sent.landed" ]; then
  s=${landed:0:12}
  if [ "$landed" = "$HEAD_WANT" ]; then
    rows="Device job p1 on yyz2-d30u08 ran this exact head's Python on a build of tip 91b739f8f40b: 18 of 18 clips of the hanging sequence with the split on by its key, on serving's line fabric at 4352 B, each equal to its split-off twin by place"
  else
    rows="The push rebased it from ${HEAD_WANT:0:12}, the head device job p1 on yyz2-d30u08 ran (18 of 18 clips with the split on by its key, each equal to its split-off twin by place)"
  fi
  "$TTP" note "landed: $s tt_dit audio: a halo row wider than a fabric packet is sent in pieces, the fix for the hang of the reference voice encoder's time split (https://github.com/tenstorrent/tt-metal/commit/$s, on ltx-rt at $(now)). It switches nothing on: the 4x8 preset keeps the split off, MINIMAX_H3_AUDIO_T_SHARD=1 turns it on. $rows." \
    > "$OUT/note-landed.txt" 2>&1 && touch "$OUT/sent.landed" || say "the landed: note was not sent: $(tail -n 2 "$OUT/note-landed.txt" | tr '\n' ' ' | cut -c1-300)"
fi
"$TTP" progress report result --key t1891-land "landed $landed" >/dev/null 2>&1
exit 0
