#!/bin/bash
# t997: the 20-seed extension of three Mystic 0.25 cells at 8 steps whose 3-seed look found the default worse on 1 pair
# of 3: mystic-i2v-10s-8, mystic-i2v-6s-8 (a softer print) and mystic-t2v-10s-8 (a doubled object). The task's rule: a
# miss on a few pairs for a large speed gain is a first result, the cell goes to 20 seeds before a final verdict.
#   runx20.sh <commit>
# 17 more seeds a cell (prep20.sh's fixtures20/cases.json), dense beside the default, same file and tree as the
# re-run; clips to /home/smarton/fasth3/data/t979/x20/out-land-<sha12>/<cell>/. Five units, one 600 s preemptable
# blx04 job each, one at a time: x10ia, x10ib (image 10 s), x6i (image 6 s), x10ta, x10tb (text 10 s).
# Waits first for rerunmk10b.sh (the same lock: unit mk10b of the re-run goes first), then until no window of
# sulphur's is open, no live stream holds the box and the disk check passes (60 s a turn, 6 h at most).
# Launch: ttp detach runx20 --idle-ok "waits on the blx04 broker" -- bash tt-project/t997/runx20.sh <commit>
# Exit: the chain's end marker chain997x20.done (0: every unit ended 0). 6: blx04 was held for 6 h, nothing submitted.
set -uo pipefail
SHA=${1:?commit}
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t997; H=$P/harness/bin; X=/home/smarton/fasth3/data/t979/x20
say() { echo "[$(TZ=America/Los_Angeles date '+%m-%d %H:%M %Z')] $*"; }
# A window of sulphur's is open while the shared check exits 75 (window6225, window6225b, any hold_window*.sh job, its
# hold file blx04.test-hold): wait on that, not on one job name (update 10:10 PST 11-29).
window() { $H/fasth3-blx04-users-first > /dev/null 2>&1; [ $? = 75 ]; }
bash $D/prep20.sh || { say "prep20.sh failed"; exit 3; }
exec 9> /home/smarton/fasth3/data/t979/rerun025m.lock; flock 9
say "the re-run's lock is free (unit mk10b's watcher has ended)"
n=0; while window || ! ttp occupancy blx04 --step test > /dev/null 2>&1 || ! $H/fasth3-blx04-disk > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 360 ] || { say "a window, a live stream or the disk check held blx04 for 6 h: nothing submitted"; exit 6; }
  sleep 60
done
FILE=$(bash $D/where025.sh v1tm025) || { say "no whole v1tm025.safetensors on this box"; exit 3; }
say "no window open, box free: chain997x20 starts on $FILE"
T997_RESUME7=1 T997_FILE=$FILE T997_OUT=$X bash $D/chain997.sh x20 $SHA x10ia x10ib x6i x10ta x10tb 9>&-
rc=$(cat $D/chain997x20.done 2> /dev/null || echo 9)
ttp progress report result --key t997-runx20-chain "the 20-seed extension's renders ended, rc $rc" || true
say "chain ended, rc $rc"; exit $rc
