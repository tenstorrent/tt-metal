#!/bin/bash
# Task #1445: the port arms on the head that is to land (task 1456's land head 10155687b2b4, coordinator update 14:25 PST
# 12-07), on this task's own build of 8dd303a1d6d0: the two heads differ in Python files only.
# Task 1456's one job renders arm S (the stream request on seed 44, the tracking shot on seeds 44/42/43) and arm O (the
# stream request on seed 44): those cells are read from its clips (adopt1445.sh), not rendered twice.
# One job of this task in line at a time:
#   chain flashS3 (arm S): the 4 s twins on seeds 44/42 (task 1446), the stream request on seeds 42/43; if room the
#     start-picture clip
#   chain flashS4 (arm S), only if task 1456's chain ended without a tracking-shot clip: the ones it left out
#   chain flashO3 (arm O, a comparison arm only): the 4 s twins on seeds 44/42, the tracking shot on seed 44, the stream
#     request on seed 44 if task 1456's chain ended without it; if room the stream request on seeds 42/43
# A watcher beside the chains copies task 1456's clips once its chain ended and runs their post step (file post-s56.rc).
# The post steps write one folder: one at a time, under a lock.
#   seq1445e.sh   (launched once with ttp detach --idle-ok)
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1445
C56=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5317/chain1456.rc     # task 1456's chain, read only
export PORT_SHA=${PORT_SHA:-10155687b2b4344e0a38b5d90be9de33b0a08162}
log() { echo "[seq-e] $(TZ=America/Los_Angeles date '+%H:%M PST') $*"; }
rcof() { cat $D/$1.done 2>/dev/null || echo none; }
stopped() { ls $D/*.safety_stop > /dev/null 2>&1; }
post() {  # post <rc file> <label>...: copy what task 1456 has, then the post step of the labels, one post step at a time
    local rcf=$1; shift
    ( flock 9; bash $D/adopt1445.sh >> $R/adopt.log 2>&1
      bash $D/post1445.sh "$@" > ${rcf%.rc}.out 2>&1; echo $? > $rcf.tmp; mv $rcf.tmp $rcf ) 9> $R/post.lock
}
has() { [ -s $R/out/$1.json ]; }   # has flashs56/flashS-<token>
[ "$(cat $R/port/build.done 2>/dev/null)" = 0 ] || { log "no clean build under $R/port: nothing goes in line"; exit 5; }
[ -s $R/port/tree-${PORT_SHA:0:12}/COMMIT ] || { log "no tree copy of ${PORT_SHA:0:12} (prepp1445.sh): nothing goes in line"; exit 5; }
if stopped; then log "a chain stopped for safety: no port chain"; exit 1; fi

( until [ -e $C56 ]; do sleep 30; done
  log "task 1456's chain ended rc $(head -c 20 $C56): its clips are copied and measured"
  post $R/post-s56.rc flashs56 flasho56
  log "post step of task 1456's clips ended rc $(cat $R/post-s56.rc 2>/dev/null): $(grep -c '^adopt: flash[SO]-' $R/adopt.log) clips copied so far" ) &

PS=wex4s-n107-f6-a-s44,ex4s-n107-f6-a-s44,ex4s-n107-f6-a-s42,wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s42,ex4s-n243-f6-e-s43
OS=wex4s-n243-f6-a-s44,ex4s-n243-f6-a-s44
log "chain flashS3 (arm S on ${PORT_SHA:0:12}, build $(cut -c1-12 $R/port/COMMIT.build)) goes in line"
bash $D/chain1445.sh flashS3 flashs3 "$PS" "$OS" 3
log "chain flashS3 ended rc $(rcof flashS3): $(tail -n 1 $D/flashS3.results 2>/dev/null | cut -c1-200)"
[ "$(rcof flashS3)" = 0 ] || { log "arm S did not end clean: the next chains wait for a look"; wait; exit 6; }
( post $R/post-s3.rc flashs3 flashs56 ) &
if stopped; then log "a chain stopped for safety: no further chain"; wait; exit 1; fi

if [ -e $C56 ]; then
    bash $D/adopt1445.sh >> $R/adopt.log 2>&1
    miss=
    for s in 44 42 43; do has flashs56/flashS-mos-n243-f6-t-s$s || miss=$miss,mos-n243-f6-t-s$s; done
    if [ -n "$miss" ]; then
        log "task 1456's chain left out of arm S: ${miss#,}: chain flashS4 renders them"
        bash $D/chain1445.sh flashS4 flashs4 "wmos-n243-f6-t-s44$miss" - 2
        log "chain flashS4 ended rc $(rcof flashS4): $(tail -n 1 $D/flashS4.results 2>/dev/null | cut -c1-200)"
        if stopped; then log "a chain stopped for safety: no arm O"; wait; exit 1; fi
    fi
else
    log "task 1456's chain has not ended: its arm S tracking shots are read later"
fi

PO=wex4s-n107-f6-a-s44,ex4s-n107-f6-a-s44,ex4s-n107-f6-a-s42,wmos-n243-f6-t-s44,mos-n243-f6-t-s44
OO=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s42,ex4s-n243-f6-e-s43
if [ -e $C56 ] && ! has flasho56/flashO-ex4s-n243-f6-e-s44; then
    log "task 1456's chain left out arm O's stream request on seed 44: chain flashO3 renders it"
    PO=$PO,wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44; OO=ex4s-n243-f6-e-s42,ex4s-n243-f6-e-s43
fi
bash $D/chain1445.sh flashO3 flasho3 "$PO" "$OO" 3
log "chain flashO3 ended rc $(rcof flashO3): $(tail -n 1 $D/flashO3.results 2>/dev/null | cut -c1-200)"
wait
log "post step of flashs3 ended rc $(cat $R/post-s3.rc 2>/dev/null)"
labels="flasho3 flasho56 flashs56"; [ -d $R/out/flashs4 ] && labels="flashs4 $labels"
post $R/post-o3.rc $labels
log "post step of $labels ended rc $(cat $R/post-o3.rc 2>/dev/null)"
[ "$(rcof flashO3)" = 0 ] && [ "$(cat $R/post-o3.rc 2>/dev/null)" = 0 ] && [ "$(cat $R/post-s3.rc 2>/dev/null)" = 0 ]
