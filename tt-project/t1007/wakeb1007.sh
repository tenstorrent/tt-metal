#!/bin/bash
# wakeb1007.sh <run folder of land1007 and landsc1007> [epoch]: run 3635's wait. Read-only, seconds.
# Exit 0 once a model run has something to judge or repair: one of the two landing jobs ended other than 0; or both
# landed and the reference rows' verdict steps are done (wakeq1007.sh r: qr8l is the one left) or a row failed; or
# the epoch has passed (the 2-hour record of o93 and o225 is due). 1 while it waits.
G=/home/smarton/fasth3/tt-metal; T=$G/tt-project/harness/bin/ttp; D=$G/tt-project/t1007
RUN=${1:-$G/tt-project/state/runs/3635}; DUE=${2:-0}
st() { $T detach --check "$1" > /dev/null 2>&1; echo $?; }
a=$(st $RUN/land1007.rc); b=$(st $RUN/landsc1007.rc)
for x in "land1007 $a" "landsc1007 $b"; do
  set -- $x
  case $2 in 0 | 1) ;; *) echo "t1007: $1 ended badly (check $2): $(cat $D/$1.fail 2> /dev/null | cut -c1-200)"; exit 0 ;; esac
done
[ "$DUE" = 0 ] || [ "$(date +%s)" -lt "$DUE" ] || { echo "t1007: the 2-hour record is due (land1007 $a, landsc1007 $b; 1 = still running)"; exit 0; }
[ $a = 0 ] && [ $b = 0 ] || { echo "t1007: waiting on the landings (land1007 $a, landsc1007 $b; 1 = running); $(tail -1 $RUN/chain1007e.log 2> /dev/null | cut -c1-160)"; exit 1; }
bash $D/wakeq1007.sh r
