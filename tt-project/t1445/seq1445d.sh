#!/bin/bash
# Task #1445: the port arms, after chain flashA4 (arm A) and this task's own build of the port head (buildp1445.sh).
# One job in line at a time: chain flashS2 (arm S, as it would be served: the stream request on seeds 44/42/43 and the
# tracking shot on seed 44; if room the tracking shot on seeds 42/43, the start-picture clip and the 4 s twin), then
# chain flashO2 (arm O, each speed default off, a comparison arm only: seed 44 first). The post step of each label
# runs on the CPU after the one before it (they write the same folder).
#   PORT_SHA=<head> seq1445d.sh   (launched once with ttp detach --idle-ok)
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1445
RUNC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5307
export PORT_SHA=${PORT_SHA:-8dd303a1d6d00ff8ee3591d00d04ca2434395196}
log() { echo "[seq-d] $(TZ=America/Los_Angeles date '+%H:%M PST') $*"; }
rcof() { cat $D/$1.done 2>/dev/null || echo none; }
stopped() { ls $D/*.safety_stop > /dev/null 2>&1; }
PS=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,ex4s-n243-f6-e-s42,ex4s-n243-f6-e-s43,wmos-n243-f6-t-s44,mos-n243-f6-t-s44
OS=mos-n243-f6-t-s42,mos-n243-f6-t-s43,wex4s-n243-f6-a-s44,ex4s-n243-f6-a-s44,wex4s-n107-f6-e-s44,ex4s-n107-f6-e-s44
PO=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44
OO=wmos-n243-f6-t-s44,mos-n243-f6-t-s44,wex4s-n107-f6-e-s44,ex4s-n107-f6-e-s44,ex4s-n243-f6-e-s42,ex4s-n243-f6-e-s43
log "waiting for chain flashA4 and the build"
until [ -s $D/flashA4.done ] && [ -s $R/port/build.done ]; do sleep 20; done
if stopped; then log "a chain stopped for safety: no port chain"; exit 1; fi
[ "$(cat $R/port/build.done)" = 0 ] || { log "the build failed (rc $(cat $R/port/build.done)): no port chain"; exit 5; }
log "chain flashA4 ended rc $(rcof flashA4), build of $(cut -c1-12 $R/port/COMMIT.build) ready: chain flashS2 goes in line"
bash $D/chain1445.sh flashS2 flashs2 "$PS" "$OS" 3
log "chain flashS2 ended rc $(rcof flashS2): $(tail -n 1 $D/flashS2.results 2>/dev/null | cut -c1-200)"
[ "$(rcof flashS2)" = 0 ] || { log "arm S did not end clean: arm O waits for a look"; exit 6; }
( until [ -e $RUNC/seq1445c.rc ]; do sleep 30; done
  bash $D/post1445.sh flashs2 > $R/post-s2.out 2>&1; echo $? > $R/post-s2.rc ) &
if stopped; then log "a chain stopped for safety: no arm O"; wait; exit 1; fi
bash $D/chain1445.sh flashO2 flasho2 "$PO" "$OO" 2
log "chain flashO2 ended rc $(rcof flashO2): $(tail -n 1 $D/flashO2.results 2>/dev/null | cut -c1-200)"
wait
log "post step of flashs2 ended rc $(cat $R/post-s2.rc 2>/dev/null)"
bash $D/post1445.sh flasho2 > $R/post-o2.out 2>&1; rc=$?
log "post step of flasho2 ended rc $rc"
[ "$(rcof flashO2)" = 0 ] && [ $rc = 0 ] && [ "$(cat $R/post-s2.rc 2>/dev/null)" = 0 ]
