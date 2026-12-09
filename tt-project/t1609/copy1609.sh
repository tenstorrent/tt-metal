#!/bin/bash
# t1609: copy what the CPU replay needs from blx04 to FastH3's folder on f201 (copy only; nice 19).
# usage: copy1609.sh env|phase1|phase2
set -u
H=${T1609_HOST:-f201}
R=/home/smarton/fasth3-f201/t1609
D=/home/smarton/fasth3/data
P=/home/smarton/fasth3/tt-metal/tt-project
RS="nice -n 19 ionice -c3 rsync -a --partial --inplace --info=stats1 -e 'ssh -o BatchMode=yes -o ConnectTimeout=20'"
run() { echo "== $(date -u +%H:%M:%S) $*"; eval "$RS $*" | grep -E 'Total transferred|sent ' ; return ${PIPESTATUS[0]}; }
case "${1:-}" in
env)
  run "$D/t1124/venv-ref/lib/python3.10/site-packages/ $H:$R/site-ref/" || exit 1
  run "$D/t1446/src-gh-flash/repo/src/ $H:$R/src/" || exit 1
  ;;
phase1)
  cd $D/t1577/dev/flashorefp/blocks || exit 1
  f="hidden-in.pt entry.pt meta.json block23.pt block29.pt block37.pt"
  for b in 00 24 30 38; do f="$f block$b.pt block$b-n1.pt block$b-ares.pt block$b-n2.pt"; done
  run "$f $H:$R/dev/" || exit 1
  cd $D/t1577/f32-f0/blocks || exit 1
  f="block-in.pt layout.pt blocks.json block26.pt block32.pt block40.pt"
  for b in 00 27 33 41; do f="$f block$b.pt block$b-n1.pt block$b-attn.pt block$b-ares.pt block$b-n2.pt block$b-mod.pt"; done
  run "$f $H:$R/cpu/" || exit 1
  run "$D/t1577/f32-f0/forward00.pt $H:$R/cpu/forward00-f32.pt" || exit 1
  run "$D/t1517/bf16-f0/forward00.pt $H:$R/cpu/forward00-bf16-t1517.pt" || exit 1
  ssh -o BatchMode=yes $H "touch $R/COPY1.done"
  ;;
phase2)
  cd $D/t1577/f32-f0/blocks || exit 1
  f=$(ls block??.pt | tr '\n' ' ')
  run "$f $H:$R/cpu/" || exit 1
  ssh -o BatchMode=yes $H "touch $R/COPY2.done"
  ;;
*) echo "usage: $0 env|phase1|phase2"; exit 2;;
esac
echo "== $(date -u +%H:%M:%S) $1 done"
