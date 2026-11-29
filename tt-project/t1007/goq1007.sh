#!/bin/bash
# t1007 starter for the 15 s rows on Mystic fused at 0.25 (user msg 1613): waits, model-free, until sulphur's file is
# whole on blx04 (prepq1007.sh exit 4), then runs the chain (chain1007.sh q: one preemptable broker job a label, behind
# users' jobs and other FastH3 jobs). Coordinator update 23:05 PST 11-28: it no longer waits for sulphur's converted
# weights, which reach blx04 last. If prepq1007.sh found none in sulphur's cache, the chain's first job is qconv: it
# converts the file once into /home/smarton/fasth3/data/shared/v1tm025 (run1007.sh; 900 s, the only job over 600 s),
# for task 997 too, and the labels follow by themselves. No conversion starts unless fasth3-blx04-disk passes and
# our data folder is under 720 G (a copy of up to 60 G must leave it under 780 G): else a note, exit 6.
#   goq1007.sh <label>...
# Launch: ttp detach goq1007 --idle-ok "waits on sulphur's 0.25 file, then on the blx04 broker" -- bash tt-project/t1007/goq1007.sh qr4p qr4l qr8p qr8l qt4p qt4l qi4p qi4l qt8p qt8l qi8p qi8l
# Order: the reference cells first (the main 15 s demand, and the pipeline jobs 275 and 279 proved), then the t2va
# pipeline's text and start-frame cells; portrait and landscape alternate.
# The code is origin/ltx-rt's tip when the wait ends (if #889's binaries equal it, else bc83f80b9d3: both have the
# v1tm025 preset of c70e2d5810b), kept in goq.commit so that a relaunch renders into the same out025-<sha12>/.
# goq1007.status: one line per change of state. Asks sulphur once (a reply to its note 77fab95792b0a9ad) if the file
# is not whole at 00:30 PST 11-29 (run 3612 asked by hand at 23:30 PST 11-28: the copy had stopped growing), and
# tells the coordinator once if it still is not an hour after the ask. Gives up after 14 h (exit 5).
set -uo pipefail
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t1007; B=$G/tt-project/worktrees/t889
say() { echo "$(TZ=America/Los_Angeles date '+%F %H:%M %Z') $*" | tee -a $D/goq1007.status; }
[ $# -gt 0 ] || { echo "labels?"; exit 2; }
for l in "$@"; do [ -s $D/$l.plan ] || { echo "no $l.plan"; exit 2; }; done
END=$(($(date +%s) + 14 * 3600)); ASK1=$(date -d '2026-11-29 08:30 UTC' +%s); last=; whole=
while :; do
  if [ -s $D/goq.commit ]; then SHA=$(cat $D/goq.commit); else
    SHA=$(git -C $G rev-parse origin/ltx-rt)
    git -C $B diff --quiet $SHA -- ttnn tt_metal 2> /dev/null || SHA=bc83f80b9d3c2f97e31d75ba6a8de2719c3df242
  fi
  out=$(bash $D/prepq1007.sh $SHA 2>&1); rc=$?
  [ $rc != 0 ] || { echo $SHA > $D/goq.commit; say "$(tail -1 <<<"$out")"; break; }
  case $rc in 4) ;; *) say "prep failed (exit $rc): $(tail -3 <<<"$out" | tr '\n' ' ')"; exit $rc ;; esac
  [ "$rc" = "$last" ] || say "waiting (prep exit $rc): $(tail -1 <<<"$out")"
  last=$rc; now=$(date +%s)
  if [ $rc = 4 ] && [ $now -ge $ASK1 ] && [ ! -e $D/goq.asked-file ]; then
    : > $D/goq.asked-file
    ttp note --reply 77fab95792b0a9ad "FastH3 task 1007: /home/sulphur/models/v1/v1tm025.safetensors is not whole on blx04 at $(TZ=America/Los_Angeles date '+%H:%M %Z') ($(tail -1 <<<"$out" | sed 's/.*(\(.*\))/\1/')). When will the copy be complete? Our 15 s Sol rows on the 0.25 file start the moment it is. [Authored by AI]" >> $D/goq1007.status 2>&1
  fi
  if [ -e $D/goq.asked-file ] && [ ! -e $D/goq.told ] && [ $((now - $(stat -c %Y $D/goq.asked-file))) -ge 3600 ]; then
    : > $D/goq.told
    ttp note "t1007: an hour after our ask to sulphur its 0.25 file is still not whole on blx04 ($(tail -1 <<<"$out" | sed 's/.*(\(.*\))/\1/')): the 15 s rows on the 0.25 fuse (user msg 1613) cannot start before it is. The starter keeps waiting." >> $D/goq1007.status 2>&1
  fi
  [ $now -lt $END ] || { say "gave up after 14 h (prep exit $rc)"; exit 5; }
  sleep 60
done
R=/home/smarton/fasth3/data/t1007; first=
if [ ! -e $R/dit_cache/minimax-h3/comfy_pruned_v1tm025_$(cat $R/fixtures/v1tm025.size)_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json ]; then
  disk=$($G/tt-project/harness/bin/fasth3-blx04-disk 2>&1); drc=$?
  gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data 2> /dev/null | cut -f1 | tr -dc 0-9)  # a scan that times out is unknown
  if [ $drc != 0 ] || [ "${gb:-0}" -gt 720 ]; then
    say "no room to convert: disk check exit $drc ${disk:+($disk) }data folder ${gb:-?} G (limit 720 before a copy of up to 60 G)"
    ttp note "t1007: the 0.25 file is whole on blx04, but its weights were not converted: no room (fasth3-blx04-disk exit $drc${disk:+: $disk}; /home/smarton/fasth3/data holds ${gb:-?} G, and a copy of up to 60 G must leave it under 780 G). The 15 s rows on the 0.25 file wait for room or for sulphur's converted folder." >> $D/goq1007.status 2>&1
    exit 6
  fi
  first=qconv; say "converting first (label qconv): data folder ${gb:-?} G"
fi
say "chain starts at ${SHA:0:12}: $first $*"
T1007_OUT=out025 T1007_FAILS_STOP=2 exec bash $D/chain1007.sh q $SHA $first "$@"
