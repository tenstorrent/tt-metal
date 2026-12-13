#!/bin/bash
# launch1739.sh <rows>: starts chain1739.sh detached for the rows still to render (hf fl lxt lxe), after a read-only
# check that the lane host answers, and with the ledger entry for what the chain writes in FastH3's lane folder.
# Run it from a worker run (it uses that run's ttp detach). Exit 75: the lane host does not answer now.
set -u
R=/home/smarton/fasth3/tt-metal; BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; C=/home/smarton/fasth3/data/t1739/chain
[ $# -ge 1 ] || { echo "usage: launch1739.sh <rows: hf fl lxt lxe>"; exit 2; }
for r in "$@"; do case $r in hf|fl|lxt|lxe) ;; *) echo "unknown row $r"; exit 2 ;; esac; done
cd $R || exit 2; mkdir -p $C
timeout 30 ssh -n -o BatchMode=yes -o ConnectTimeout=12 $BOX true || { echo "launch1739: $BOX does not answer over ssh now"; exit 75; }
if [ ! -e $C/LEDGER ]; then
  ttp machines change add --test --undo "ssh $BOX 'rm -rf $T/t1712/out/t1739* $T/t1712/pack/t1739*'" --expires 2026-12-15T23:59 \
    $BOX "task 1739: clips, frames and frame packs in FastH3's lane folder ($T/t1712/out/t1739*, $T/t1712/pack/t1739*), beside task 1712's staged tree" > $C/LEDGER.tmp 2>&1 \
    && mv $C/LEDGER.tmp $C/LEDGER || { echo "launch1739: no ledger entry:"; cat $C/LEDGER.tmp; exit 3; }
fi
echo "$*" > $C/ROWS
ttp detach chain1739 --idle-ok "waits on the yyz2-c21u08 lock" -- bash $R/tt-project/t1739/chain1739.sh "$@"
