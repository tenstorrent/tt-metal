#!/bin/bash
# Task 1451: the fetched exabox smoke clips against their blx04 twins. CPU only (fasth3-cpu), no device, no ssh.
#   match1451.sh [--self] [--deadline EPOCH]
# Reads  /home/smarton/fasth3/data/exabox/<stage run>/{parts,srv}   (fetched by onpass1451.sh)
#        the twins /home/smarton/fasth3/data/t1422/out/srv/<clip>.{yuv,json} and their rows in private/fast-vs-full
# Writes only /home/smarton/fasth3/data/t1451/match/: yuv/ (the joined clips), clips/ (raw mp4), pf-fur/, first/,
#        crop-*.jpg, match.md (what the notes quote) and match.log.
# A step whose output exists is skipped, so a second call goes on where the first stopped. With --deadline it starts
# no step it cannot finish before that time and says which steps are left.
# --self: the blx04 twins stand in for the exabox clips (a test of this script; output under match-self/).
# Exit 0: all steps done. 75: out of time, steps left. 3: an input is missing. 4: a sum does not match.
export TZ=America/Los_Angeles
R=/home/smarton/fasth3/tt-metal; T=$R/tt-project/t1451
PY=$R/python_env/bin/python; CPU=$R/tt-project/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run; PIC=$CHAT/chili/ex4-first.jpg; FIRST=/home/smarton/fasth3/data/t1422/frames/ex4-first.png
TW=/home/smarton/fasth3/data/t1422/out/srv; TWR=/home/smarton/fasth3/private/fast-vs-full
CLIPS="srv-ex4fl-10-f4-eu-s44 srv-ex4fl-10-f3r1-2e-s44"
SELF=; DEADLINE=0
while [ $# -gt 0 ]; do
  case $1 in --self) SELF=1;; --deadline) DEADLINE=$2; shift;; *) echo "match1451: unknown option $1" >&2; exit 3;; esac
  shift
done
RUN=${MATCH_RUN:-/home/smarton/fasth3/data/exabox/$(cat $T/tmp/stage.run 2>/dev/null)}  # MATCH_RUN, MATCH_OUT: only for a test of this script
O=${MATCH_OUT:-/home/smarton/fasth3/data/t1451/match${SELF:+-self}}
mkdir -p $O/yuv $O/clips $O/pf-fur $O/first || exit 3
exec >> $O/match.log 2>&1
echo "== match1451 $(date '+%F %T %Z') run $RUN self=${SELF:-0}"
LEFT=
room() {  # room <seconds a step needs> <step name>: 1 when the deadline is too near
  [ "$DEADLINE" = 0 ] || [ $(( DEADLINE - $(date +%s) )) -ge "$1" ] || { LEFT="$LEFT $2"; return 1; }
}
have() { [ -s "$1" ]; }

# 1. the clips: the pieces checked against their sums, joined, the whole clips checked against theirs
if [ -n "$SELF" ]; then
  for n in $CLIPS; do ln -sfn $TW/$n.yuv $O/yuv/$n.yuv; cp $TW/$n.json $O/yuv/$n.json; done
else
  [ -s $RUN/parts/parts.sha256 ] && [ -s $RUN/parts/clips.sha256 ] || { echo "MATCH no parts in $RUN (not fetched, or the job kept no clip)"; exit 3; }
  if ! have $O/yuv/joined.ok; then
    room 120 join || { echo "MATCH out of time before:$LEFT"; exit 75; }
    ( cd $RUN/parts && "$CPU" sha256sum -c --quiet parts.sha256 ) || { echo "MATCH a fetched piece does not match its sum"; exit 4; }
    for n in $CLIPS; do
      ls $RUN/parts/$n.yuv.part* > /dev/null 2>&1 || { echo "MATCH no pieces of $n"; exit 3; }
      cat $RUN/parts/$n.yuv.part* > $O/yuv/$n.yuv.tmp && mv $O/yuv/$n.yuv.tmp $O/yuv/$n.yuv || exit 3
      cp $RUN/srv/$n.json $O/yuv/$n.json || { echo "MATCH no record of $n"; exit 3; }
    done
    ( cd $O/yuv && "$CPU" sha256sum -c --quiet $RUN/parts/clips.sha256 ) || { echo "MATCH a joined clip does not match its sum"; exit 4; }
    date > $O/yuv/joined.ok
  fi
fi

# 2. records and frames
for n in $CLIPS; do
  if ! have $O/$n.records.txt; then
    "$PY" -I $T/match1451.py records $O/yuv/$n.json $TW/$n.json > $O/$n.records.txt.tmp \
      && mv $O/$n.records.txt.tmp $O/$n.records.txt
  fi
  if ! have $O/$n.diff.txt; then
    room 90 "diff:$n" || continue
    "$CPU" "$PY" -I $T/match1451.py diff $O/yuv/$n.yuv $TW/$n.yuv $O/$n.diff.json > $O/$n.diff.txt.tmp \
      && mv $O/$n.diff.txt.tmp $O/$n.diff.txt
  fi
done

# 3. the rows the twins have: raw mp4 with serving's encoder, the fur window, the sign text
for n in $CLIPS; do
  c=$O/clips/$n-raw.mp4
  if ! have $c; then
    room 150 "export:$n" || continue
    "$CPU" "$PY" -I $R/tt-project/t1345/measure1345.py export $O/yuv/$n.yuv $FIRST $O/clips --arms raw > /dev/null || continue
  fi
  if ! have $O/pf-fur/$n-raw.txt; then
    room 120 "fur:$n" || continue
    env BOX=100,330,320,240 MARGIN=16 "$CPU" "$PY" -I $CHAT/perframe.py $PIC $c > $O/pf-fur/$n-raw.txt.tmp \
      && mv $O/pf-fur/$n-raw.txt.tmp $O/pf-fur/$n-raw.txt
  fi
  if ! have $O/first/$n-raw.txt; then
    room 120 "sign:$n" || continue
    env T1422=1 "$CPU" "$PY" -I $CHAT/first.py $c > $O/first/$n-raw.txt.tmp && mv $O/first/$n-raw.txt.tmp $O/first/$n-raw.txt
  fi
  # 4. one 3x crop pair per clip: the fur window and the sign text at frames 8, 24 and 120, exabox above blx04
  if ! have $O/crop-fur-$n.jpg && room 60 "crop:$n"; then
    "$CPU" "$PY" -I $R/tt-project/t1422/look1422.py frames $O/crop-fur-$n.jpg 8,24,120 100,330,320,240 3 $c $TWR/clips/$n-raw.mp4 > $O/crop-fur-$n.txt
    "$CPU" "$PY" -I $R/tt-project/t1422/look1422.py frames $O/crop-sign-$n.jpg 8,24,120 1150,300,192,192 3 $c $TWR/clips/$n-raw.mp4 > $O/crop-sign-$n.txt
  fi
done

# 5. what the notes quote
{
  echo "# Task 1451: exabox against blx04, $(date '+%F %H:%M %Z')"
  echo "run $(basename $RUN)${SELF:+ (SELF TEST: the blx04 twins stand in for the exabox clips)}"
  for n in $CLIPS; do
    echo; echo "## $n"
    cat $O/$n.records.txt 2> /dev/null || echo "records: not read"
    cat $O/$n.diff.txt 2> /dev/null || echo "frames: not compared yet"
    if have $O/pf-fur/$n-raw.txt && have $O/first/$n-raw.txt; then
      "$PY" -I $T/match1451.py rows $n $O/pf-fur/$n-raw.txt $O/first/$n-raw.txt $TWR/pf-fur/$n-raw.txt $TWR/first/$n-raw.txt
    else
      echo "rows: not made yet"
    fi
    ls $O/crop-fur-$n.jpg $O/crop-sign-$n.jpg 2> /dev/null
  done
  [ -z "$LEFT" ] || { echo; echo "left for the next call:$LEFT"; }
} > $O/match.md.tmp 2>&1 && mv $O/match.md.tmp $O/match.md
echo "MATCH end $(date '+%T') left:${LEFT:- none}"
[ -z "$LEFT" ] || exit 75
exit 0
