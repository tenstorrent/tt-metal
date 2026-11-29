#!/bin/bash
# t983, the 20-seed extension (message id 1613: a miss or a between on 5 pairs is a first result, not a verdict).
# Waits for the first post step (after983.sh cam). A cell whose camera gate is not a clean pass (gate.txt
# `gate rc=3` fail or `4` between) renders seeds 5-19 into the same out folder: same tree, arms and prompts, `complete`
# removed so the jobs resume after the 5 pairs done. Then after983.sh runs again over those cells' 20 pairs
# (sheets, LPIPS, background rows, VBench, gate). No such cell: nothing runs. Safe to relaunch.
#   ttp detach ext983 --idle-ok "waits on the post step, then on the blx04 broker" -- bash ext983.sh <post983 rc file>
set -o pipefail
RC=${1:?rc file of the detached post step}
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t927
while [ ! -e "$RC" ]; do sleep 60; done
pairs=$(for s in $(seq 0 19); do printf 't2v:cam%d:%d,' $((s % 2 + 1)) $s; done); pairs=${pairs%,}
[ -e $D/camx.plan ] || {
  : > $D/camx.plan.tmp
  for spec in "cam10 243 73728" "cam6 158 48896"; do
    set -- $spec; O=$R/out_$1_f$2
    g=$(sed -n 's/^gate rc=//p' $O/gate.txt 2> /dev/null | tail -1)
    echo "[ext983] $1: gate rc=${g:-none} $(grep -m1 '^GATE' $O/gate.txt 2> /dev/null)"
    case "$g" in 3|4)
      rm -f $O/complete
      echo "$1 9d82648ceb4d $1 $2 $pairs off:default /home/smarton/fasth3/data/t932/cases-cam $3" >> $D/camx.plan.tmp;;
    esac
  done
  mv $D/camx.plan.tmp $D/camx.plan
}
[ -s $D/camx.plan ] || { echo "[ext983] no cell to extend"; exit 0; }
ttp progress report result --key t983-ext "20-seed extension starts for: $(cut -d' ' -f1 $D/camx.plan | tr '\n' ' ')" || true
T983_TRIES=24 bash $D/chain983.sh $D/camx.plan; echo "[ext983] chain rc=$? marker=$(cat $D/camx.done 2> /dev/null)"
T983_SKIP_STD=1 bash $D/after983.sh camx $D/camx.done; echo "[ext983] post rc=$?"
