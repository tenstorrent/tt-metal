#!/bin/bash
# chains1422.sh: task #1422's chains one after the other (one device job at a time on blx04's broker):
#   srv  v1t as served: one pass 4 (S), the fast recipe 3+1 (F) and 5 full-size steps (5) on seeds 44, 42, 43,
#        then the three 4 s start-picture clips of msg 3556; optional tail: the face scene ex6 on seed 44
#   v1n  the full-steps file at 49 forwards (arm 50) on the same seeds; optional tail: ex6 on seed 44
#   off  S with our speed defaults off, same seeds
# v1n and off start only when the srv chain kept a clip (the driver is then proven). all.done is written last.
D=$(cd "$(dirname "$0")" && pwd); O=/home/smarton/fasth3/data/t1422/out
rm -f $D/all.done
S=
for s in 44 42 43; do S="$S,ex4fl-10-f4-eu-s$s,ex4fl-10-f3r1-2e-s$s,ex4fl-10-f5-eu-s$s"; done
S="${S#,},ex4s-4-f8r3-2p-s44,ex4s-4-f8r3-2p-s42,ex4s-4-f8r3-2p-s43"
bash $D/chain1422.sh srv srv "$S" ex6fl-10-f4-eu-s44,ex6fl-10-f3r1-2e-s44,ex6fl-10-f5-eu-s44 4 || true
if ls $O/srv/srv-ex4fl-10-*.json > /dev/null 2>&1; then
  bash $D/chain1422.sh v1n v1n ex4fl-10-f49-eu-s44,ex4fl-10-f49-eu-s42,ex4fl-10-f49-eu-s43 ex6fl-10-f49-eu-s44 3 || true
  bash $D/chain1422.sh off off ex4fl-10-f4-eu-s44,ex4fl-10-f4-eu-s42,ex4fl-10-f4-eu-s43 - 2 || true
else
  echo "srv kept no clip: the v1n and off chains are not started" >> $D/srv.log
fi
echo "srv=$(cat $D/srv.done 2>/dev/null) v1n=$(cat $D/v1n.done 2>/dev/null) off=$(cat $D/off.done 2>/dev/null)" > $D/all.done
