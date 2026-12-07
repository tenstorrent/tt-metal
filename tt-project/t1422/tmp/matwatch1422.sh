#!/bin/bash
# t1422: runs mat_bis.sh for each pair of one-switch arms once its post step is done (log/post-bis1.done, then
# log/post-bis2.done). Detached with --idle-ok: it waits on chain1422's blx04 jobs and their CPU post step.
# Ends after bis2's material, or at the epoch in $1 (a stalled queue), whichever is first.
R=/home/smarton/fasth3/private/fast-vs-full; T=/home/smarton/fasth3/tt-metal/tt-project/t1422
END=${1:?end epoch}
for st in "bis1 bv bs" "bis2 ba bf"; do
  set -- $st; tag=$1; shift
  [ -e "$R/log/mat-$tag.done" ] && continue
  while [ ! -e "$R/log/post-$tag.done" ]; do
    [ "$(date +%s)" -ge "$END" ] && { echo "matwatch1422: end time reached before post-$tag.done"; exit 0; }
    sleep 20
  done
  echo "matwatch1422: $tag material starts $(TZ=America/Los_Angeles date '+%T PST')"
  bash "$T/tmp/mat_bis.sh" "$tag" "$@"
  echo "matwatch1422: $tag material done $(TZ=America/Los_Angeles date '+%T PST')"
done
