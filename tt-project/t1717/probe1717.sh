#!/bin/bash
# Task 1717's wait: exit 0 once a box can take its device job (a guest route is up or the blx04 hold is gone),
# or at 18:00 PST 12-12 (the three-model table of order o675 is due 18:15 PST); else 1. Read only.
for b in f201 om-f3-gbh02; do
  if timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=12 "$b" true >/dev/null 2>&1; then echo "t1717: route to $b is up"; exit 0; fi
done
if ! test -e /home/smarton/sulphur/ltx-server/tt-project/state/holds/blx04.test-hold; then echo "t1717: the blx04 hold is lifted"; exit 0; fi
if test "$(date +%s)" -ge "$(date -d '2026-12-13 02:00:00 UTC' +%s)"; then echo "t1717: 18:00 PST, the table note is due"; exit 0; fi
echo "t1717: waiting for a route to f201 or om-f3-gbh02, or for the blx04 hold to lift"
exit 1
