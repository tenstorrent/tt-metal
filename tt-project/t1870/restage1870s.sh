#!/bin/bash
# tt-project/t1870/restage1870s.sh: the seeds job of 12-14 (arms <arm>s43, <arm>s44): copies the changed driver and arm
# script into the kit on yyz2-d30u08 with a new DEV.sha256, checks the sums there and imports the driver once
# (pytest --collect-only, devices hidden, nice 19). No device is opened, no box lock is taken. Ends with STAGED-OK.
set -eu
cd /home/smarton/fasth3/tt-metal
BOX=yyz2-d30u08
Q=/mnt/raid/smarton/fasth3-d30u08/t1870
K=/home/smarton/fasth3/data/flash-fl-voice-packet/stage/t1870
SSH="timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=15"
RS="ssh -o BatchMode=yes -o ConnectTimeout=20"
[ -s "$K/DEV.sha256" ] && [ -d "$K/bin" ] || { echo "restage1870s: no local kit $K"; exit 3; }
[ "$($SSH $BOX hostname -s)" = bh-glx-803-d30u08 ] || { echo "restage1870s: no route to $BOX"; exit 75; }
cp tt-project/t1870/drive1870.py tt-project/t1870/arm1870.sh "$K/bin/"
(cd "$K" && find bin in job.env -type f | sort | xargs sha256sum > DEV.sha256 && sha256sum DEV.sha256 | cut -c1-16)
timeout 200 ttp copy -- rsync -a --partial --timeout=120 -e "$RS" "$K/bin" "$K/DEV.sha256" "$BOX:$Q/"
$SSH $BOX "cd $Q && sha256sum -c --quiet DEV.sha256" || { echo "restage1870s: the kit on the box differs"; exit 4; }
echo "sums on the box: ok"
rc=0
timeout 200 ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX "bash $Q/bin/arm1870.sh v6s43 collect; bash $Q/bin/arm1870.sh nope collect; echo rc-of-a-wrong-arm \$?" || rc=$?
echo "collect v6s43 rc $rc"
[ $rc = 0 ] || exit 5
echo STAGED-OK
