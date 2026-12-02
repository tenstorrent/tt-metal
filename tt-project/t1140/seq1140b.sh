#!/bin/bash
# seq1140b.sh: continues seq1140.sh, which was stopped at 05:58 PST 12-02 for the cut check of the 05:50 PST update.
# Chains s3sw (seeds 42 and 43 of the hedgehog cell, one job), s3mw (main, job 163) and s3lx (LightX2V, job 167) run
# on their own (ttp detach, run 4168). This script starts the rest, submits nothing itself and reads no clip:
#   s3sr  at once: seeds 42, 43 and seed 44 with the prompt in base H3's own format (whatever s3sw's one job leaves)
#   s3me  after s3mw: main's hedgehog (seed 44), if s3mw did not keep it
#   s3hf  Sulphur 3 + HyperFlow, 8 forwards: only once both seed chains have a job in blx04's line or are over (the
#         update: the seed jobs go "ahead of any further adapter-leg submit")
# land1140.sh starts the landing-head chain s3ln once seq.log has a " s3me (started|skipped|not started)" line: that
# line is written only when s3hf's condition holds too, so s3ln does not submit ahead of the seed jobs either.
# A chain at the task's 3 jobs in line holds a ticket that stands in nobody's way (fasth3-blx04-locked-run).
# Launch: ttp detach seq1140b --idle-ok "waits on the blx04 broker" -- bash seq1140b.sh
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1140
MAIN=ef845e9eb28a370e7f7c19f3cba6dd46803dddc5
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
log() { echo "$(now) $*" >> $D/seq.log; }
inline() { grep -q "$(printf '\tjob\t')" $D/$1.state 2>/dev/null || [ -e $D/$1.done ]; }
log "seq1140b starts"
bash $D/chain1140.sh s3sr s3.d ex4s-10-f49-d-s42,ex4s-10-f49-d-s43,ex4so-10-f49-d-s44 - 3 > $D/s3sr.out 2>&1 &
log "s3sr started (pid $!): s3.d, plan seeds 42, 43 and seed 44 with the prompt in base H3's format, at most 3 jobs"
me=todo; hf=todo; told=0; tick=0
while :; do
  if ls $D/*.safety_stop > /dev/null 2>&1; then log "device fault recorded ($(ls $D/*.safety_stop | tr '\n' ' ')): nothing more starts"; break; fi
  if [ $me = todo ] && [ -e $D/s3mw.done ]; then
    if [ -e $R/out/s3h.e/s3h-ex4s-10-f49-e-s44.json ]; then me=skip; log "s3me is not needed: s3mw kept main's hedgehog"
    else
      T1140_RUN=run1140e.sh T1140_SHA=$MAIN T1140_TREE="tt-metal main" bash $D/chain1140.sh s3me s3h.e ex4s-10-f49-e-s44 - 2 > $D/s3me.out 2>&1 &
      me=run; log "s3me begins (pid $!): s3h.e, plan ex4s-10-f49-e-s44, at most 2 jobs"
    fi
  fi
  if inline s3sw && inline s3sr; then
    if [ $hf = todo ]; then
      if ls $R/out/s3hf.d/s3hf-ex4s-10-f8-d-s44.json $R/out/s3hf.d/s3hf-c4-10-f8-d-s42.json > /dev/null 2>&1; then hf=skip; log "s3hf skipped: its clips are kept"
      else
        bash $D/chain1140.sh s3hf s3hf.d ex4s-10-f8-d-s44,c4-10-f8-d-s42 - 3 > $D/s3hf.out 2>&1 &
        hf=run; log "s3hf started (pid $!): s3hf.d, plan ex4s-10-f8-d-s44,c4-10-f8-d-s42, at most 3 jobs; both seed chains have their job in line"
      fi
    fi
    if [ $told = 0 ] && [ $me = run ]; then told=1; log "s3me started: main's hedgehog (see its 'begins' line)"; fi
    if [ $told = 0 ] && [ $me = skip ]; then told=1; log "s3me skipped: s3mw kept main's hedgehog"; fi
  fi
  [ $told = 0 ] || [ $hf = todo ] || break
  tick=$((tick + 1)); [ $tick -le 900 ] || { log "15 h: seq1140b stops with rows not started (s3me $me, s3hf $hf)"; break; }
  sleep 60
done
wait
log "end: s3sr $(cat $D/s3sr.done 2>/dev/null), s3me $me $(cat $D/s3me.done 2>/dev/null), s3hf $hf $(cat $D/s3hf.done 2>/dev/null)"
log "seq done"
