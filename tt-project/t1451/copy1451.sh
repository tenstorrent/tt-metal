#!/bin/bash
# copy1451.sh <src file on blx04> <dest path on exabox> [rounds]: one file from blx04 to exabox over FastH3's shared
# connection, in rounds of at most 100 s, each under its own `ttp lock exabox` (a long copy never holds the lock);
# a round resumes where the last one ended (--append-verify). Ends 0 when the file is whole there.
cd /home/smarton/fasth3/tt-metal || exit 2
SRC=${1:?src}; DST=${2:?dest}; N=${3:-40}
C=tt-project/harness/bin/fasth3-exabox-conn
for i in $(seq 1 "$N"); do
  t0=$(date +%s)
  tt-project/harness/bin/ttp lock exabox -- timeout 100 rsync -a --inplace --append-verify -e "ssh $($C opts)" "$SRC" "exabox-login:$DST"
  rc=$?
  echo "round $i rc=$rc $(( $(date +%s) - t0 )) s $(date -u +%T)"
  [ $rc = 0 ] && { echo "COPIED $SRC"; exit 0; }
  [ $rc = 124 ] || [ $rc = 75 ] || [ $rc = 30 ] || [ $rc = 20 ] || { [ $rc = 255 ] && sleep 20; } || true
done
echo "NOT WHOLE after $N rounds"; exit 1
