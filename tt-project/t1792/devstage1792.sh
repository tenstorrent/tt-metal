#!/bin/bash
# devstage1792.sh (task 1792): stage the device dump kit and bring it to yyz2-c21u08, detached.
# The copy waits for the bridge copy lane's bulk turn outside the box lock (a CPU hold shuts device jobs out);
# only the manifest check on the box takes the CPU hold.
# Launch: ttp detach --step none --idle-ok "waits on the copy lane" devstage1792 -- bash tt-project/t1792/devstage1792.sh
set -eo pipefail
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/t1792; M=/home/smarton/fasth3/data/flash-authors-ref/devstage1792.marker
rm -f $M; trap 'echo $? > $M' EXIT
cd $R
bash $X/devsend1792.sh stage
echo "[devstage1792 $(date '+%F %T %Z')] stage done"
bash $X/devsend1792.sh copy
echo "[devstage1792 $(date '+%F %T %Z')] copy done"
ttp lock --cpu yyz2-c21u08 -- bash $X/devsend1792.sh check
echo "[devstage1792 $(date '+%F %T %Z')] DEVSTAGE-DONE"
ttp progress report result --key devstage "the device dump kit of task 1792 is on yyz2-c21u08 and matches its manifest" || true
