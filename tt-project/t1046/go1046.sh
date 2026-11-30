#!/bin/bash
# t1046: the device chain of one plan (chain1046.sh), then its post-processing (after1046.sh). Safe to relaunch:
# the chain adopts its jobs and resumes its out folder, scored clips and built pairs are skipped.
#   ttp detach go1046 --idle-ok "waits on the blx04 broker, then on scoring" -- bash <this folder>/go1046.sh kf6
set -o pipefail
N=${1:?plan name}; D=$(cd "$(dirname "$0")" && pwd)
T1046_TRIES=${T1046_TRIES:-24} bash $D/chain1046.sh $D/$N.plan; echo "[go1046] chain rc=$? marker=$(cat $D/$N.done 2> /dev/null)"
[ "$(cat $D/$N.done 2> /dev/null)" = 0 ] || { echo "[go1046] the chain did not finish: no post-processing"; exit 1; }
bash $D/after1046.sh $N; rc=$?; echo "[go1046] post rc=$rc"; exit $rc
