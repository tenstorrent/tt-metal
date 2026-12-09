#!/bin/bash
# t1609: copy what the CPU replay needs from blx04 to FastH3's folder on f201 (copy only; nice 19).
# usage: copy1609.sh env|small|dev
# The link gives about 1 MB/s a stream and streams add up, so files go as parallel streams.
# The float32 CPU dump is not copied (35 GB): replay1609.py runs the float32 forward again on f201.
set -u
H=${T1609_HOST:-f201}
R=/home/smarton/fasth3-f201/t1609
D=/home/smarton/fasth3/data
P=/home/smarton/fasth3/tt-metal/tt-project
RS="nice -n 19 ionice -c3 rsync -a --partial --inplace --info=stats1 -e 'ssh -o BatchMode=yes -o ConnectTimeout=20'"
run() { echo "== $(date +%H:%M:%S) $*"; eval "$RS $*" | grep -E 'sent ' ; return ${PIPESTATUS[0]}; }
case "${1:-}" in
env)
  run "$D/t1124/venv-ref/lib/python3.10/site-packages/ $H:$R/site-ref/" || exit 1
  run "$D/t1446/src-gh-flash/repo/src/ $H:$R/src/" || exit 1
  ;;
small)
  pids=""
  run "$P/t1577/cmp1577.py $P/t1609/replay1609.py $P/t1609/run1609.sh $H:$R/" & pids="$pids $!"
  run "$D/t1577/f32-f0/blocks/layout.pt $D/t1577/f32-f0/blocks/blocks.json $H:$R/cpu/" & pids="$pids $!"
  run "$D/t1577/f32-f0/forward00.pt $H:$R/cpu/forward00-f32.pt" & pids="$pids $!"
  run "$D/t1517/bf16-f0/forward00.pt $H:$R/cpu/forward00-bf16-t1517.pt" & pids="$pids $!"
  run "$D/t1577/dev/flashorefp/blocks/entry.pt $D/t1577/dev/flashorefp/blocks/meta.json $H:$R/dev/" & pids="$pids $!"
  bad=0; for p in $pids; do wait $p || bad=1; done
  [ $bad -eq 0 ] || exit 1
  ;;
dev)
  # device tensors of blocks 0, 24, 30, 38: block input, attention half output, block output (388 MB each).
  # A block's marker dev/bNN.done is written only after its three files are whole (--inplace leaves partial files
  # under their final names, so the replay trusts the markers only).
  cd $D/t1577/dev/flashorefp/blocks || exit 1
  block() {  # block <NN> <input file>
    local b=$1 in=$2 pids="" bad=0 f p
    ssh -o BatchMode=yes -o ConnectTimeout=20 $H "test -e $R/dev/b$b.done" && { echo "== block $b: there"; return 0; }
    for f in $in block$b-ares.pt block$b.pt; do run "$f $H:$R/dev/" & pids="$pids $!"; done
    for p in $pids; do wait $p || bad=1; done
    [ $bad -eq 0 ] || { echo "== block $b: copy failed"; return 1; }
    ssh -o BatchMode=yes -o ConnectTimeout=20 $H "touch $R/dev/b$b.done" && echo "== $(date +%H:%M:%S) block $b: done"
  }
  rc=0
  block 00 hidden-in.pt & p1=$!
  block 24 block23.pt & p2=$!
  wait $p1 || rc=1; wait $p2 || rc=1
  block 30 block29.pt & p1=$!
  block 38 block37.pt & p2=$!
  wait $p1 || rc=1; wait $p2 || rc=1
  echo "== $(date +%H:%M:%S) dev rc $rc"
  exit $rc
  ;;
*) echo "usage: $0 env|small|dev"; exit 2 ;;
esac
echo "== $(date +%H:%M:%S) ${1} done"
