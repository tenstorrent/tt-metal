#!/bin/bash
# t997: unit mk10b of the Mystic Turbo 0.25 re-run again (cells t2va-mystic-last-10s-8 and t2va-mystic-firstlast-10s-8,
# dense beside the default). Its three submits in chain997m (blx04 jobs 385, 392, 397; 09:00-09:11 PST 11-29) were
# cancelled while queued by a blx04 window of sulphur's (its state/window6225/hold_window.sh), before they started.
#   rerunmk10b.sh <commit>
# Waits until no such window is open, no live stream holds the box and the disk check passes (60 s a turn, 4 h at
# most), then runs chain997.sh mb <commit> mk10b (600 s preemptable jobs, one at a time; blx04-submit.sh refuses
# while a window is open). At the end it writes the chain's exit to chain997m.done, the marker post025.sh waits for,
# so the scoring job started in run 3646 takes these clips too and ends after them.
# Launch: ttp detach rerunmk10b --idle-ok "waits on the blx04 broker" -- bash tt-project/t997/rerunmk10b.sh <commit>
# Exit: the chain's end marker (0: the job ended 0). 6: a window, a live stream or the disk check held blx04 for 4 h.
set -uo pipefail
SHA=${1:?commit}
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t997; H=$P/harness/bin
say() { echo "[$(TZ=America/Los_Angeles date '+%m-%d %H:%M %Z')] $*"; }
# A window of sulphur's is open while the shared check exits 75 (window6225, window6225b, any hold_window*.sh job, its
# hold file blx04.test-hold): wait on that, not on one job name (update 10:10 PST 11-29).
window() { $H/fasth3-blx04-users-first > /dev/null 2>&1; [ $? = 75 ]; }
exec 9> /home/smarton/fasth3/data/t979/rerun025m.lock; flock 9
n=0; while window || ! ttp occupancy blx04 --step test > /dev/null 2>&1 || ! $H/fasth3-blx04-disk > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "a window, a live stream or the disk check held blx04 for 4 h: nothing submitted"; exit 6; }
  sleep 60
done
say "no window open, box free: chain997mb starts"
T997_RESUME7=1 bash $D/chain997.sh mb $SHA mk10b 9>&-
rc=$(cat $D/chain997mb.done 2> /dev/null || echo 9)
echo $rc > $D/chain997m.done.tmp && mv $D/chain997m.done.tmp $D/chain997m.done
ttp progress report result --key t997-rerunmk10b-chain "unit mk10b of the v1tm025 re-run ended, rc $rc" || true
say "chain ended, rc $rc"; exit $rc
