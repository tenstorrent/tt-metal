#!/bin/bash
# FastH3 task 1452: start ONE device job on the Beanfield box yyz2-d35u08 from a worker run on blx04 (it needs the
# run's $TTP_RUN_DIR for `ttp detach`).   start1452.sh build|clip TAG [BUDGET_S, at most 570] [PLAN]
# PLAN: job1452e.sh's plan token (default ex4fl-10-f4-eu-s44). The job runs through run1452.sh, so a drop of the
# access bridge does not cut it.
# Order: both owners' files say yes (gate1452.sh), nobody holds a chip (read only, on the box), Quad and tt-buddy are
# told the start, then the job runs detached under the exclusive lock and ends by itself. It prints the job's
# retry_when. Nothing here resets or changes a setting of the box. Exit 1: gate says no; 4: chips held or no answer.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
MODE=${1:?build or clip}; TAG=${2:?job tag}; BUDGET=${3:-570}; PLAN=${4:-}
case $MODE in build|clip) ;; *) echo "build or clip"; exit 2 ;; esac
case $TAG in ''|*[!a-z0-9]*) echo "job tag: a-z and 0-9 only"; exit 2 ;; esac
case $PLAN in *[!a-z0-9,-]*) echo "plan: tokens of a-z, 0-9 and -, joined by commas"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
[ -n "${TTP_RUN_DIR:-}" ] || { echo "start1452: run it inside a worker run (TTP_RUN_DIR)"; exit 2; }
P=tt-project/harness/bin; E=tt-project/t1452; T=/mnt/raid/smarton/fasth3-dev1452
bash $E/gate1452.sh || exit 1
H=$(timeout 150 $P/ssh -o BatchMode=yes -o ConnectTimeout=45 yyz2-d35u08 "bash $T/bin/job1452e.sh holders h$TAG" 2>&1 | tail -n 9 | cut -c1-200)
echo "$H"
echo "$H" | grep -q '^holders: none' || { echo "start1452: not started (the chips are held, or the box gave no answer)"; exit 4; }
NOW=$(TZ=America/Los_Angeles date '+%H:%M PST'); DAY=$(TZ=America/Los_Angeles date '+%m-%d'); WHO=${TTP_TASK_ID:-1452}
TXT="FYI, no action needed: FastH3 starts a device job on yyz2-d35u08 now ($NOW $DAY), as your box-status file and tt-buddy's list both say yes for the box. One job ($MODE $TAG${PLAN:+ $PLAN}), at most $BUDGET s, it ends by itself; exclusive ttp lock on yyz2-d35u08; it opens the 32 chips and runs the ErosMax pipeline with our files under $T (cores 16-31 and 48-63). No reset, no power cycle, no setting changed. The end follows by note with the box's state. If you need the box, say so and we leave at once. FastH3 task #$WHO. [Authored by AI]"
for to in Quad tt-buddy; do $P/ttp note --to $to "$TXT" 2>&1 | head -c 200; echo; done
$P/ttp note "$NOW: device job $MODE $TAG ($BUDGET s) starts on yyz2-d35u08 under the exclusive lock; Quad and tt-buddy told; holders none." > /dev/null 2>&1
$P/ttp detach dev$TAG --idle-ok "waits on the box's device job" -- $P/ttp lock yyz2-d35u08 -- \
  timeout -k 10 $((BUDGET + 150)) bash $E/run1452.sh $MODE $TAG $BUDGET $PLAN
