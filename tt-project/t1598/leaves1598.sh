#!/bin/bash
# t1598, blx04 side: FastH3's own converted weight leaves go from the yyz2-c21u08 lane's cache to the f202 lane's cache,
# so that no job converts weights on f202 (a serving box of sulphur's; job 526 was stopped inside a conversion).
# Disk and network only, relayed through blx04 (the two boxes have no route to each other): no device, nothing of
# sulphur's read or written, on f202 only $T/tmp/leaves, $T/cache/dit/minimax-h3 and $T/LEAVES. Both ends run at
# nice 19 with idle io. A leaf is copied into $T/tmp/leaves/<leaf>; files already there with the right size are kept
# (a rerun goes on), and it is renamed into the cache only when the sha256 list of all its files equals the source's.
# Never from blx04's own cache: several of its leaves are links into sulphur's cache.
# Usage: leaves1598.sh all            every leaf of LEAVES in turn, each under `ttp lock --shared f202`
#        leaves1598.sh leaf <leaf>    one leaf (called by `all`)
#        leaves1598.sh list           read only: the leaves the f202 lane has, and its LEAVES record
# Run: ttp detach leaves1598 --idle-ok "a network copy between two boxes" -- tt-project/t1598/leaves1598.sh all
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; TTP=$P/harness/bin/ttp
. $P/t1598/lane1598.env
SRCBOX=yyz2-c21u08; SRC=/mnt/raid/smarton/fasth3-c21u08/cache/dit/minimax-h3
DST=$T/cache/dit/minimax-h3; IN=$T/tmp/leaves; WD=/home/smarton/fasth3/data/t1598/tmp
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
LEAVES="vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 vision_tower vae_decoder_t7_h16_w16_pxdenorm text_encoder"
[ -n "$T" ] || { echo "leaves1598: no lane folder (T= in lane1598.env)"; exit 75; }
say() { echo "leaves1598 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
LIST='find . -type f -printf "%s %P\n" | LC_ALL=C sort'
# at most 100 MB a second into f202, whatever the link gives: its disk also feeds the serving worker's loads
CAP='import sys, time
r, w, cap, t0, n = sys.stdin.buffer, sys.stdout.buffer, 100 << 20, time.time(), 0
while True:
    b = r.read1(1 << 20)
    if not b:
        break
    w.write(b); n += len(b)
    d = n / cap - (time.time() - t0)
    if d > 0:
        time.sleep(d)
w.flush()'
SUM='find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r nice -n 19 ionice -c3 sha256sum | sha256sum | cut -c1-16'

leaf() {
  local L=$1 W=$WD/leaves-$1 a b n r
  case $L in ''|*[!A-Za-z0-9_.-]*) echo "leaf: a name of the cache"; exit 2 ;; esac
  mkdir -p $W
  a=$($SSH $BOX "test -d $DST/$L && echo HAVE || echo NONE" 2> /dev/null | tail -n 1)
  case $a in HAVE) say "$L: already in the f202 lane's cache"; return 0 ;; NONE) ;; *) say "$L: f202 does not answer"; return 1 ;; esac
  $SSH $SRCBOX "cd $SRC/$L && test -z \"\$(find . ! -type f ! -type d | head -n 1)\" && $LIST" > $W/src.list \
    || { say "$L: the source list failed (or the leaf holds something that is no plain file)"; return 1; }
  [ -s $W/src.list ] || { say "$L: the source is empty"; return 1; }
  $SSH $BOX "mkdir -p $IN/$L && cd $IN/$L && $LIST" > $W/dst.list || { say "$L: the f202 list failed"; return 1; }
  LC_ALL=C comm -23 $W/src.list $W/dst.list | cut -d' ' -f2- > $W/todo
  n=$(wc -l < $W/todo)
  say "$L: $(wc -l < $W/src.list) files, $(awk '{s += $1} END {printf "%.1f G", s / 2^30}' $W/src.list); $n to copy"
  if [ "$n" -gt 0 ]; then
    $SSH $SRCBOX "cd $SRC/$L && nice -n 19 ionice -c3 tar cf - --verbatim-files-from -T -" < $W/todo \
      | python3 -I -c "$CAP" | $SSH $BOX "cd $IN/$L && nice -n 19 ionice -c3 tar xf -"
    r=("${PIPESTATUS[@]}")
    [ "${r[0]}" = 0 ] && [ "${r[1]}" = 0 ] && [ "${r[2]}" = 0 ] || { say "$L: the copy stopped (rc ${r[*]}): a rerun goes on from the files that are whole"; return 1; }
  fi
  a=$($SSH $SRCBOX "cd $SRC/$L && $SUM" 2> /dev/null); b=$($SSH $BOX "cd $IN/$L && $SUM" 2> /dev/null)
  [ ${#a} = 16 ] && [ "$a" = "$b" ] || { say "$L: the sha256 lists differ (source ${a:-unread}, f202 ${b:-unread}): not placed"; return 1; }
  $SSH $BOX "mkdir -p $DST && [ ! -e $DST/$L ] && mv $IN/$L $DST/$L && echo \"$L $a \$(date +%s)\" >> $T/LEAVES" \
    || { say "$L: the rename into the cache failed"; return 1; }
  say "$L: placed, sha256 list $a"
}

case ${1:?all, leaf <leaf> or list} in
leaf) leaf "${2:?leaf}" ;;
list) $TTP lock --shared $BOX -- $SSH $BOX "ls $DST | tr '\n' ' '; echo; cat $T/LEAVES 2> /dev/null" ;;
all)
  rc=0
  for L in $LEAVES; do $TTP lock --shared $BOX -- bash "$0" leaf $L || { rc=1; say "$L: not placed"; }; done
  say "LEAVES_END rc $rc: f202 has $($SSH $BOX "ls $DST | tr '\n' ' '" 2> /dev/null)"
  exit $rc ;;
*) echo "all, leaf <leaf> or list"; exit 2 ;;
esac
