#!/bin/bash
# FastH3 task 1704: the wait before task 1495's idle staged folder on yyz2-d30u08
# (/mnt/raid/smarton/fasth3-t1495, machine change 8178) is removed. The retry_when of the task.
# It changes nothing on the box (one `ssh ... true`) and takes under a minute.
# Exit 0: the end step (finish1704.sh) can run now: the folder is cleaned already, or Quad's row for
#         the box reads free, the shared lock yyz2-d30u08 is free (no device or timing job there) and
#         the ssh route answers. Also from 24 h before change 8178 ends (2026-12-17 13:42 EST): the
#         end step then says what still holds the removal, and that wakes a run.
# Exit 1: not yet. Always the same line; which part holds it goes to $LAST.
set -u
R=/home/smarton/fasth3/tt-metal
TTP=$R/tt-project/harness/bin/ttp
B=yyz2-d30u08
DONE=/home/smarton/fasth3/data/t1495/W/clean-$B.done
TSV=/home/smarton/quad/results/yyz2-803/box-status.tsv
LAST=/home/smarton/fasth3/data/t1704/probe.last
DEADLINE=1797446520 # 2026-12-16 13:42 EST, 24 h before change 8178 ends
WAIT="t1704: waiting for Quad's row for $B to read free, the shared lock $B to be free and the ssh route to answer"
mkdir -p "${LAST%/*}" 2> /dev/null
now=$(TZ=America/Toronto date '+%H:%M %Z %m-%d')
notyet() {
  echo "$now: $1" > "$LAST" 2> /dev/null
  echo "$WAIT"
  exit 1
}
if [ -e "$DONE" ]; then
  echo "t1704: the folder is removed already ($DONE)"
  exit 0
fi
if [ "$(date +%s)" -ge "$DEADLINE" ]; then
  echo "t1704: change 8178 ends within 24 h (2026-12-17 13:42 EST): the end step says what holds the removal"
  exit 0
fi
row=$(awk -F'\t' -v b="$B" '$1 == b || "yyz2-" $1 == b {print $2 " | " $3 " | " $6}' "$TSV" 2> /dev/null | head -n 1)
case "$row" in
  *"did not answer ssh"*) notyet "Quad's row says the box did not answer ssh" ;;
  free*) ;;
  *) notyet "Quad's row is not free: $(printf '%s' "$row" | cut -c1-200)" ;;
esac
"$TTP" lock --probe --cpu "$B" > /dev/null 2>&1 || notyet "Quad's row is free, the shared lock $B is held or queued for"
timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=10 "$B" true > /dev/null 2>&1 || notyet "Quad's row and the lock are free, the ssh route to $B did not answer"
echo "$now: all three pass" > "$LAST" 2> /dev/null
echo "t1704: Quad's row for $B reads free, the shared lock is free and the ssh route answers"
exit 0
