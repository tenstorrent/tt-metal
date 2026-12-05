#!/bin/bash
# fin1372.sh <run folder> (task 1372): waits for the chains of all1372.sh to end (its .rc in the run folder), then runs
# the post step of both parts once more (what exists is kept), the sha256 of the weight file and the spend rows.
D=$(cd "$(dirname "$0")" && pwd); RUN=$1; R=/home/smarton/fasth3/data/t1372
T=/home/smarton/fasth3/tt-metal/tt-project
while [ ! -e "$RUN/all1372.rc" ]; do sleep 60; done
echo "FIN1372 chains ended rc $(cat "$RUN/all1372.rc") at $(TZ=America/Los_Angeles date '+%H:%M PST')"
bash "$D/post1372.sh" v1t; bash "$D/post1372.sh" v1nm025lx
[ -s $R/v1nm025.sha256 ] || { "$T/harness/bin/fasth3-cpu" sha256sum /home/sulphur/models/v1/v1nm025.safetensors > $R/v1nm025.sha256.tmp && mv $R/v1nm025.sha256.tmp $R/v1nm025.sha256; }
for i in 1109 1110 1111 1112 1361 1372; do echo "== $i"; "$T/harness/bin/ttp" task FastH3 show $i 2>&1 | grep -m4 -iE 'cost|spent|usd|\$[0-9]'; done > $R/spend.txt 2>&1
for f in b lx hf; do echo "== $f.results"; tail -n 8 "$D/$f.results" 2>/dev/null | cut -c1-300; done
cat $R/post-B.done $R/post-A.done 2>/dev/null
echo "FIN1372 done $(TZ=America/Los_Angeles date '+%H:%M PST')"
