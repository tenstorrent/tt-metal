#!/bin/bash
# t767: on_pass_cmd of the last wait. Fetch the exabox batch named in the submit log, then write the final hand-off
# (done) to $TTP_RESULT when (a) the 6 s A/B and the three nightly units are all in and green, or (b) nothing failed,
# a nightly unit has not finished and the time bound has passed (the hand-off then says what did not run).
# A failed or resultless test, a fail marker, missing 6 s rows, or an unfinished run before the bound: exit 1 without a
# hand-off, so a model run judges it.
# Usage: final767.sh <submit log of the run> <time bound, epoch s>     CPU only; one ssh fetch (tt-project/exabox).
D=$(dirname "$(readlink -f "$0")"); O=/home/smarton/fasth3/data/t767; SUB=$1; BOUND=${2:-0}
RUN=$(sed -n 's/^run=//p' "$SUB" 2>/dev/null | tail -1)
[ -n "$RUN" ] || { echo "[t767] no run name in $SUB"; exit 1; }
# at the bound a run that has not ended is stopped first (its driver by pid, its jobs by id), so nothing of this task
# stays queued once the hand-off is written; what its jobs finished is kept
if [ "$(date +%s)" -ge "$BOUND" ]; then
  timeout 50 $D/../exabox/submit.sh status $RUN > /dev/null 2>&1; s=$?
  if [ $s = 1 ]; then echo "[t767] bound passed, run not ended: cancel $RUN"; timeout 120 $D/../exabox/submit.sh cancel $RUN 2>&1 | tail -n 3
    timeout 50 $D/../exabox/submit.sh status $RUN > /dev/null 2>&1; [ $? = 0 ] || { echo "[t767] the run did not end after the cancel"; exit 1; }
  elif [ $s != 0 ]; then echo "[t767] exabox not reachable (rc $s)"; exit 1; fi
fi
bash $D/wake767.sh "$SUB" || exit 1
python3 $D/final767.py /home/smarton/fasth3/data/exabox/$RUN $O/final > $O/final767.out 2>&1; rc=$?
case $rc in
  0) OK=nightly_ok;;
  2) OK=
     [ "$(date +%s)" -ge "$BOUND" ] || { echo "[t767] units not finished and the bound has not passed: read $O/final767.out"; tail -n 6 $O/final767.out; exit 1; };;
  *) echo "[t767] not green: read $O/final767.out and $O/report767.txt"; tail -n 8 $O/final767.out; exit 1;;
esac
[ -n "$TTP_RESULT" ] || { echo "[t767] TTP_RESULT is not set: hand-off not written"; exit 1; }
python3 $D/mkresult767.py final $O/final/six.txt $O/final/nightly.txt $OK > "$TTP_RESULT.tmp" || exit 1
mv "$TTP_RESULT.tmp" "$TTP_RESULT"
echo "[t767] final hand-off written to $TTP_RESULT (final767.py rc $rc)"
