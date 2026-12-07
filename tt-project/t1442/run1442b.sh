#!/bin/bash
# run1442b.sh <label+label[+...]> <budget s, at most 570>|check <plan> [<optional plan>|-]
# Coordinator's order of 12:52 PST 12-07 for task #1442: "L with each of the four speed defaults off one at a time
# (as many arms as fit one job, the rest in a second)". One blx04 broker job that runs run1442.sh once per label, one
# after the other (the switches are set at load: one process a label; the LightX2V weights leaf is shared, so no label
# converts). A label whose plan is all kept is skipped; each label gets what is left of the job's budget; a label
# with under 230 s left (load 97 s, warm clip 79 s, a clip, the 40 s end margin) is not started and the job ends
# resumable. exit: 0 every label's plan is kept, 7 resumable, else the first failing label's code.
LABELS=${1:?labels}; BUDGET=${2:-570}; PLAN=${3:?plan}; OPT=${4:--}
D=/home/smarton/fasth3/tt-metal/tt-project/t1442; RO=/home/smarton/fasth3/data/t1442
START=$(date +%s); worst=0
for L in ${LABELS//+/ }; do
  if [ "$BUDGET" = check ]; then bash $D/run1442.sh "$L" check "$PLAN" "$OPT" || exit $?; continue; fi
  miss=0; for t in ${PLAN//,/ }; do [ -e "$RO/out/$L/$L-$t.json" ] || miss=1; done
  [ $miss = 1 ] || { echo "T1442B $L: plan already kept, skipped"; continue; }
  left=$((START + BUDGET - $(date +%s)))
  [ $left -ge 230 ] || { echo "T1442B $L: $left s left of the job, not started: resumable"; worst=7; continue; }
  rc=0; bash $D/run1442.sh "$L" $left "$PLAN" "$OPT" || rc=$?
  echo "T1442B $L: rc $rc after $(($(date +%s) - START)) s of the job"
  case $rc in 0) ;; 7) worst=7 ;; *) worst=$rc; break ;; esac
done
exit $worst
