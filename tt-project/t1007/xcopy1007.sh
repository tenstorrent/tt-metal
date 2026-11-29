#!/bin/bash
# t1007: sulphur's 0.75-fused Mystic file (read only here) to exabox's shared folder
# /data/smarton/fasth3/models/10eros-max-mystic/, in 32 MiB pieces over FastH3's one shared connection.
# The link gives about 1.6 MB/s (measured 20:30 PST 11-28), so the 40.2 G take about 7 h. A piece holds the project's
# exabox lock for about 20 s, so other tasks' exabox calls get in between pieces. Nothing on exabox is a basis for a
# delta: the beta7 Turbo file there shares 0.2 M of tensor data with it, the v1 Turbo file 1.7 G of 40.2 G.
# Resumable: a relaunch lists the pieces on exabox and sends only the missing ones. The end: the pieces are joined on
# the login node at nice 19 (xasm.sh), size and sha256 are compared with blx04's, then v1tm.safetensors.sha256ok is
# written. Exit 0: staged and checked; 1: failed (see the log); 75: the shared connection stayed down.
set -o pipefail
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t1007; TTP=$ROOT/tt-project/harness/bin/ttp
CONN=$ROOT/tt-project/harness/bin/fasth3-exabox-conn
SRC=/home/sulphur/models/v1/v1tm.safetensors; SIZE=40222982784; PB=$((32 * 1024 * 1024))
SHAF=/home/smarton/fasth3/data/t1007/v1tm.sha256
F=/data/smarton/fasth3; DST=$F/models/10eros-max-mystic; P=$DST/.parts
N=$(( (SIZE + PB - 1) / PB )); LASTB=$(( SIZE - (N - 1) * PB ))
say() { echo "[xcopy $(TZ=America/Los_Angeles date '+%H:%M:%S PST')] $*"; }
x() { timeout 100 $TTP lock exabox -- $CONN ssh "$1"; }  # one remote call under the project's exabox lock
wait_up() { local n=0; until $CONN up > /dev/null 2>&1; do n=$((n + 1)); [ $n -le 600 ] || return 75; sleep 60; done; }
again() {  # <what> <command...>: a busy lock or a dropped call is tried again, once a minute at most while the link is down
  local what=$1 n=0; shift
  until "$@"; do n=$((n + 1)); [ $n -le 60 ] || { say "$what: 60 failed tries"; return 1; }; wait_up || return 75; sleep 30; done
}
[ "$(stat -c %s $SRC)" = $SIZE ] || { say "the source is not $SIZE bytes"; exit 1; }
SHA=$(cut -d' ' -f1 $SHAF 2>/dev/null); [ ${#SHA} = 64 ] || { say "no sha256 of the source in $SHAF"; exit 1; }
have=$T/xcopy.have
list() { x "if [ -e $DST/v1tm.safetensors.sha256ok ]; then echo STAGED; else mkdir -p $P && cd $P && { stat -c '%n %s' p.* 2>/dev/null | grep -v tmp; rm -f $F/t1007/speed32m.bin; rmdir $F/t1007 2>/dev/null; true; }; fi" > $have.new && mv $have.new $have; }
again "list the pieces" list || exit $?
if grep -qx STAGED $have; then say "already staged and checked"; exit 0; fi
say "$(grep -c '^p\.' $have) of $N pieces are there; sending the rest"
send() {  # <piece>: its bytes go to a temp name of this try, and get the piece's name only when all arrived
  local i=$1 exp=$PB tmp; [ $i -lt $((N - 1)) ] || exp=$LASTB; tmp=$P/p.$i.tmp.$$.$RANDOM
  timeout 600 $TTP lock exabox -- bash -c "dd if=$SRC bs=$PB skip=$i count=1 iflag=fullblock status=none | $CONN ssh 'cat > $tmp && [ \$(stat -c %s $tmp) = $exp ] && mv $tmp $P/p.$i'"
}
sent=0
for i in $(seq 0 $((N - 1))); do
  exp=$PB; [ $i -lt $((N - 1)) ] || exp=$LASTB
  ! grep -qx "p.$i $exp" $have || continue
  again "piece $i" send $i || exit $?
  sent=$((sent + 1))
  if [ $((sent % 100)) = 0 ]; then
    say "piece $i of $N sent ($sent in this launch)"
    $TTP progress report result --key t1007-copy-$i "Mystic file to exabox: piece $((i + 1)) of $N sent" > /dev/null 2>&1 || true
  fi
done
say "all pieces sent; joining and checking on exabox"
putasm() { timeout 100 $TTP lock exabox -- bash -c "$CONN ssh 'cat > $DST/asm.sh' < $T/xasm.sh"; }
again "send xasm.sh" putasm || exit $?
again "start the join" x "cd $DST && rm -f asm.rc && (nohup nice -n 19 bash asm.sh $N $SIZE $SHA > /dev/null 2>&1 < /dev/null &); echo started" || exit $?
rc=; for n in $(seq 120); do sleep 60; rc=$(x "cat $DST/asm.rc 2>/dev/null"); [ -z "$rc" ] || break; done
log=$(x "cat $DST/asm.log 2>/dev/null; ls -l $DST" 2>&1 | tail -6)
say "join rc=${rc:-none}: $log"
[ "$rc" = 0 ] || exit 1
x "rm -f $DST/asm.sh $DST/asm.rc $DST/asm.log" > /dev/null 2>&1
say "staged: $DST/v1tm.safetensors, $SIZE bytes, sha256 $SHA as on blx04"
