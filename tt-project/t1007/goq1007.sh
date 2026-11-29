#!/bin/bash
# t1007 starter for the 15 s rows on Mystic fused at 0.25 (user msg 1613): waits, model-free, until sulphur's file is
# whole on blx04 and its converted weights are in sulphur's cache (prepq1007.sh exit 4 and 5), then runs the chain
# (chain1007.sh q: one 600 s preemptable broker job a label, behind users' jobs and other FastH3 jobs).
#   goq1007.sh <label>...
# Launch: ttp detach goq1007 --idle-ok "waits on sulphur's 0.25 file and its converted weights, then on the blx04 broker" -- bash tt-project/t1007/goq1007.sh qr4p qr4l qr8p qr8l qt4p qt4l qi4p qi4l qt8p qt8l qi8p qi8l
# Order: the reference cells first (the main 15 s demand, and the pipeline jobs 275 and 279 proved), then the t2va
# pipeline's text and start-frame cells; portrait and landscape alternate.
# The code is origin/ltx-rt's tip when the wait ends (if #889's binaries equal it, else 4b3cd3a9569), kept in
# goq.commit so that a relaunch renders into the same out025-<sha12>/. goq1007.status: one line per change of state.
# Asks sulphur once (a reply to its note 77fab95792b0a9ad) if the file is not whole at 00:30 PST 11-29, and once if
# the file has been whole for 90 min with no converted weights. Gives up after 14 h (exit 5).
set -uo pipefail
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t1007; B=$G/tt-project/worktrees/t889
say() { echo "$(TZ=America/Los_Angeles date '+%F %H:%M %Z') $*" | tee -a $D/goq1007.status; }
[ $# -gt 0 ] || { echo "labels?"; exit 2; }
for l in "$@"; do [ -s $D/$l.plan ] || { echo "no $l.plan"; exit 2; }; done
END=$(($(date +%s) + 14 * 3600)); ASK1=$(date -d '2026-11-29 08:30 UTC' +%s); last=; whole=
while :; do
  if [ -s $D/goq.commit ]; then SHA=$(cat $D/goq.commit); else
    SHA=$(git -C $G rev-parse origin/ltx-rt)
    git -C $B diff --quiet $SHA -- ttnn tt_metal 2> /dev/null || SHA=4b3cd3a95695c720d947558fd8266ccdef14a37f
  fi
  out=$(bash $D/prepq1007.sh $SHA 2>&1); rc=$?
  [ $rc != 0 ] || { echo $SHA > $D/goq.commit; say "$(tail -1 <<<"$out")"; break; }
  case $rc in 4|5) ;; *) say "prep failed (exit $rc): $(tail -3 <<<"$out" | tr '\n' ' ')"; exit $rc ;; esac
  [ "$rc" = "$last" ] || say "waiting (prep exit $rc): $(tail -1 <<<"$out")"
  last=$rc; now=$(date +%s)
  if [ $rc = 4 ] && [ $now -ge $ASK1 ] && [ ! -e $D/goq.asked-file ]; then
    : > $D/goq.asked-file
    ttp note --reply 77fab95792b0a9ad "FastH3 task 1007: /home/sulphur/models/v1/v1tm025.safetensors is not whole on blx04 at $(TZ=America/Los_Angeles date '+%H:%M %Z') ($(tail -1 <<<"$out" | sed 's/.*(\(.*\))/\1/')). When will the copy be complete? Our 15 s Sol rows on the 0.25 file start the moment it is. [Authored by AI]" >> $D/goq1007.status 2>&1
  fi
  if [ $rc = 5 ]; then
    [ -n "$whole" ] || whole=$now
    if [ $((now - whole)) -ge 5400 ] && [ ! -e $D/goq.asked-leaf ]; then
      : > $D/goq.asked-leaf
      ttp note --reply 77fab95792b0a9ad "FastH3 task 1007: v1tm025.safetensors has been whole on blx04 for 90 min, and /home/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3/ has no converted weights of it yet. Our 15 s Sol rows on the 0.25 file read them from there (no room for a second 41 GB copy in our data folder), so they start once a worker of yours has loaded the file on blx04. When will that be? [Authored by AI]" >> $D/goq1007.status 2>&1
    fi
  fi
  [ $now -lt $END ] || { say "gave up after 14 h (prep exit $rc)"; exit 5; }
  sleep 60
done
say "chain starts at ${SHA:0:12}: $*"
T1007_OUT=out025 T1007_FAILS_STOP=2 exec bash $D/chain1007.sh q $SHA "$@"
