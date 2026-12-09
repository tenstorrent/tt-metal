#!/bin/bash
# t1598, blx04 side: FastH3's own converted weight leaves go from the f201 lane's cache to the f202 lane's cache, so
# that no job converts weights on f202 (a serving box of sulphur's; job 526 was stopped inside a conversion).
# The two TYO2 boxes share a 100 Gbit site network (f201 172.16.104.122, f202 172.16.104.123); every ssh route from
# blx04 is a tunnel that gives about 1 MB a second (leaves1598.sh, the relay, took 3.5 min for 237 M). So the bytes go
# box to box: f201 serves one tar stream on one connection, taken only from f202's address, and f202 connects out,
# at most CAPMB MB a second. blx04 only steers over ssh; no ssh trust between the boxes is made.
# Disk and network only: no device, nothing of sulphur's read or written; on f202 only $T/tmp/leaves,
# $T/cache/dit/minimax-h3, $T/LEAVES and $T/bin/lanpull1598.py, on f201 only reads of the lane's cache and
# $SW (two small files). Both ends run at nice 19 with idle io. A leaf is copied into $T/tmp/leaves/<leaf> in batches
# of about 6 G (files already there with the right size are kept, so a rerun goes on) and is renamed into the cache
# only when it holds plain files alone and the sha256 list of all its files equals the source's.
# Usage: leaves1598lan.sh all            every leaf of LEAVES in turn, each batch under `ttp lock --shared f202`
#        leaves1598lan.sh leaf <leaf>    one batch of one leaf (called by `all`; exit 10: more batches left)
#        leaves1598lan.sh prep           the two helpers onto the boxes (called by `all`)
#        leaves1598lan.sh list           read only: the leaves the f202 lane has, and its LEAVES record
# Run: ttp detach --idle-ok "a network copy between two boxes" --step none leaves1598lan -- tt-project/t1598/leaves1598lan.sh all
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; TTP=$P/harness/bin/ttp
. $P/t1598/lane1598.env
SRCBOX=f201; SRC=/home/smarton/fasth3-f201/cache/dit/minimax-h3; SW=/home/smarton/fasth3-f201/tmp/t1598
SRCIP=172.16.104.122; DSTIP=172.16.104.123; PORT=47598; CAPMB=100; CHUNK=$((6 << 30))
DST=$T/cache/dit/minimax-h3; IN=$T/tmp/leaves; WD=/home/smarton/fasth3/data/t1598/tmp
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"
LEAVES="audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3 vision_tower vae_decoder_t7_h16_w16_pxdenorm text_encoder"
[ -n "$T" ] || { echo "leaves1598lan: no lane folder (T= in lane1598.env)"; exit 75; }
say() { echo "leaves1598lan $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
LIST='find . -type f -printf "%s %P\n" | LC_ALL=C sort'
PLAIN='test -z "$(find . ! -type f ! -type d | head -n 1)"'
SUM='find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r nice -n 19 ionice -c3 sha256sum | sha256sum | cut -c1-16'
# f201: one listener on the site address, 60 s to be reached, one connection from f202's address, one tar stream
SERVE='import socket, subprocess, sys
ip, port, peer, todo = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind((ip, port)); s.listen(1); s.settimeout(60)
while True:
    c, a = s.accept()
    if a[0] == peer:
        break
    c.close()
s.close()
c.settimeout(None)
rc = subprocess.call(["tar", "cf", "-", "--verbatim-files-from", "-T", todo], stdout=c.fileno())
c.close()
sys.exit(rc)'
# f202: connect out (30 s of tries), pass the stream on at no more than <cap> MB a second: its disk also feeds the
# serving worker's loads
PULL='import os, socket, sys, time
ip, port, cap = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) << 20
stop = sys.argv[4] if len(sys.argv) > 4 else None
end = time.time() + 30
while True:
    try:
        c = socket.create_connection((ip, port), timeout=5)
        break
    except OSError:
        if time.time() > end:
            sys.exit(3)
        time.sleep(1)
c.settimeout(120)
w, t0, n, k = sys.stdout.buffer, time.time(), 0, 0
while True:
    b = c.recv(1 << 20)
    if not b:
        break
    w.write(b); n += len(b); k += 1
    if stop and k % 50 == 0 and os.path.exists(stop):
        sys.exit(4)
    d = n / cap - (time.time() - t0)
    if d > 0:
        time.sleep(d)
w.flush()'

# Users first (coordinator, 08:02 EST 12-09): the copy never keeps another holder waiting for f202's lock. The lock is
# shared and held per batch (about a minute); it is read before each batch, every 15 s inside one and before and
# during the sha256 lists. Somebody waits: the batch stops by its stop file ($IN/STOP, read by the pull helper), the
# lock is released, exit 75; a rerun goes on from the files that are whole.
# others: how many wait for f202's lock now (0 when the probe cannot be read)
# (the probe exits 75 while the lock is held, ours included: its exit code must not reach the `||`, or a second
# line is printed and every read inside our own hold looks like a waiter; that happened 08:06-08:10 EST 12-09)
others() {
  local j; j=$(timeout 20 $TTP lock --probe --json $BOX 2> /dev/null) || true
  printf '%s' "$j" | python3 -I -c 'import json, re, sys
try:
    d = json.load(sys.stdin)
    m = re.search(r"(\d+) waiting", d.get("line", ""))
    w = d.get("waiting")
    print(w if isinstance(w, int) else int(m.group(1)) if m else 0)
except Exception:
    print(0)' 2> /dev/null || echo 0
}
# quiet: yes when nobody holds f202's lock, nobody waits for it and it is not paused
quiet() {
  local j; j=$(timeout 20 $TTP lock --probe --json $BOX 2> /dev/null) || true
  printf '%s' "$j" | python3 -I -c 'import json, sys
try:
    d = json.load(sys.stdin)
    print("yes" if d.get("free") and not d.get("waiting") and not d.get("paused") else "no")
except Exception:
    print("no")' 2> /dev/null || echo no
}
# watch <pid>...: 0 once all of them have ended, 1 as soon as somebody waits for the lock
watch() {
  local i=0 p live
  while :; do
    live=0; for p in "$@"; do kill -0 $p 2> /dev/null && live=1; done
    [ $live = 1 ] || return 0
    sleep 1; i=$((i + 1))
    if [ $((i % 15)) = 0 ] && [ "$(others)" != 0 ]; then return 1; fi
  done
}

leaf() {
  local L=$1 W=$WD/lan-$1 a b n m r s sp pp pa pb more=0
  case $L in ''|*[!A-Za-z0-9_.-]*) echo "leaf: a name of the cache"; exit 2 ;; esac
  mkdir -p $W
  [ "$(others)" = 0 ] || { say "$L: somebody waits for f202's lock: stopping here, a rerun goes on"; return 75; }
  a=$($SSH $BOX "test -d $DST/$L && echo HAVE || echo NONE" 2> /dev/null | tail -n 1)
  case $a in HAVE) say "$L: already in the f202 lane's cache"; return 0 ;; NONE) ;; *) say "$L: f202 does not answer"; return 1 ;; esac
  $SSH $SRCBOX "cd $SRC/$L && $PLAIN && $LIST" > $W/src.list \
    || { say "$L: the source list failed (or the leaf holds something that is no plain file)"; return 1; }
  [ -s $W/src.list ] || { say "$L: the source is empty"; return 1; }
  $SSH $BOX "mkdir -p $IN/$L && cd $IN/$L && $LIST" > $W/dst.list || { say "$L: the f202 list failed"; return 1; }
  LC_ALL=C comm -23 $W/src.list $W/dst.list > $W/todo.all
  awk -v lim=$CHUNK '{ if (NR > 1 && s + $1 > lim) exit; s += $1; print substr($0, index($0, " ") + 1) }' $W/todo.all > $W/todo
  n=$(wc -l < $W/todo.all); m=$(wc -l < $W/todo); [ "$m" -lt "$n" ] && more=1
  say "$L: $(wc -l < $W/src.list) files, $(awk '{s += $1} END {printf "%.1f G", s / 2^30}' $W/src.list); $n to copy, $m in this batch"
  if [ "$n" -gt 0 ]; then
    $SSH $SRCBOX "cat > $SW/todo" < $W/todo || { say "$L: the batch list did not reach f201"; return 1; }
    $SSH $SRCBOX "cd $SRC/$L && nice -n 19 ionice -c3 python3 -I $SW/lanserve1598.py $SRCIP $PORT $DSTIP $SW/todo" > $W/serve.out 2>&1 &
    sp=$!
    $SSH $BOX "bash -c 'set -o pipefail; rm -f $IN/STOP; cd $IN/$L && python3 -I $T/bin/lanpull1598.py $SRCIP $PORT $CAPMB $IN/STOP | nice -n 19 ionice -c3 tar xf -'" &
    pp=$!
    if ! watch $pp; then
      say "$L: somebody waits for f202's lock: stopping this batch, a rerun goes on from the files that are whole"
      $SSH $BOX "touch $IN/STOP"; wait $pp; wait $sp; return 75
    fi
    wait $pp; r=$?
    wait $sp; s=$?
    [ $r = 0 ] && [ $s = 0 ] || { say "$L: the copy stopped (pull rc $r, serve rc $s: $(tail -n 1 $W/serve.out | cut -c1-120)): a rerun goes on from the files that are whole"; return 1; }
  fi
  [ $more = 1 ] && return 10
  [ "$(others)" = 0 ] || { say "$L: somebody waits for f202's lock: stopping before the sha256 lists, a rerun goes on"; return 75; }
  $SSH $SRCBOX "cd $SRC/$L && $SUM" > $W/a.sum 2> /dev/null &
  pa=$!
  $SSH $BOX "cd $IN/$L && $PLAIN && $SUM" > $W/b.sum 2> /dev/null &
  pb=$!
  if ! watch $pa $pb; then  # our two ssh clients go; the read on the box ends by itself, at nice 19, in our folder
    say "$L: somebody waits for f202's lock: leaving the sha256 lists, a rerun reads them again"
    kill $pa $pb 2> /dev/null; wait $pa $pb 2> /dev/null; return 75
  fi
  wait $pa; wait $pb; a=$(cat $W/a.sum); b=$(cat $W/b.sum)
  [ ${#a} = 16 ] && [ "$a" = "$b" ] || { say "$L: the sha256 lists differ (source ${a:-unread}, f202 ${b:-unread}): not placed"; return 1; }
  $SSH $BOX "mkdir -p $DST && [ ! -e $DST/$L ] && mv $IN/$L $DST/$L && echo \"$L $a \$(date +%s) from-f201\" >> $T/LEAVES" \
    || { say "$L: the rename into the cache failed"; return 1; }
  say "$L: placed, sha256 list $a"
}

case ${1:?all, leaf <leaf>, prep or list} in
leaf) leaf "${2:?leaf}" ;;
prep) $SSH $SRCBOX "mkdir -p $SW && cat > $SW/lanserve1598.py.new && mv $SW/lanserve1598.py.new $SW/lanserve1598.py" <<< "$SERVE" \
  && $SSH $BOX "cat > $T/bin/lanpull1598.py.new && mv $T/bin/lanpull1598.py.new $T/bin/lanpull1598.py" <<< "$PULL" ;;
list) $TTP lock --shared $BOX -- $SSH $BOX "ls $DST | tr '\n' ' '; echo; cat $T/LEAVES 2> /dev/null" ;;
all)
  $TTP lock --shared $BOX -- bash "$0" prep || { say "the helpers did not reach the boxes"; exit 1; }
  rc=0; WAITED=0
  for L in $LEAVES; do
    while :; do
      # users first: between batches, leave when a live stream holds either box (a rerun goes on)
      for b in $BOX $SRCBOX; do
        if timeout 60 $TTP occupancy $b --should-stop leaves1598lan > /dev/null 2>&1; then
          say "a live stream holds $b: stopping here, a rerun goes on"; exit 75
        fi
      done
      $TTP lock --shared $BOX -- bash "$0" leaf $L; r=$?
      if [ $r = 75 ]; then
        # somebody waits for f202's lock (or it is busy or paused): the lock is released; stay off until two reads a
        # minute apart show it free with nobody waiting, then go on. 90 min of such waiting in total: give up.
        say "stopped for others at f202's lock; reading it once a minute"
        q=0
        while [ $q -lt 2 ]; do
          [ $WAITED -lt 5400 ] || { say "stopped: others kept f202's lock wanted for 90 min; a rerun goes on"; exit 75; }
          sleep 60; WAITED=$((WAITED + 60))
          if [ "$(quiet)" = yes ]; then q=$((q + 1)); else q=0; fi
        done
        say "f202's lock is free and nobody waits ($WAITED s of waiting so far): going on"
        continue
      fi
      [ $r = 10 ] || break
    done
    [ $r = 0 ] || { rc=1; say "$L: not placed (rc $r)"; }
  done
  say "LEAVES_END rc $rc: f202 has $($SSH $BOX "ls $DST | tr '\n' ' '" 2> /dev/null)"
  exit $rc ;;
*) echo "all, leaf <leaf>, prep or list"; exit 2 ;;
esac
