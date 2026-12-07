#!/bin/bash
# Task #1445: the port arms on the land head 10155687b2b4 after blx04 job 681 (chain flashS3) failed at 15:21 PST 12-07:
# its 4 s twins of arm S on seeds 44/42 were kept, then its first 10 s clip raised "audio CCL is not prepared for this
# decoder/shape; warm before capture" (vocoder_ltx.py:497): a traced process that changes the clip length keeps the
# audio decoder's trace of the first length. So from here on: ONE CLIP LENGTH PER JOB (no driver change).
# One job of this task in line at a time, in the order of the 14:46 PST update:
#   post step of chain flashS3's clips (arm S 4 s twins), at once
#   chain flashO3 (arm O): the 4 s twins on seeds 44/42; if room seed 43
#   chain flashS5 (arm S): the stream request at 10 s on seeds 42/43 (seed 44 is task 1456's), the tracking shots task
#     1456's chain left out if it ended without them; if room the start-picture clip
#   chain flashO4 (arm O, a comparison arm only): the tracking shot on seed 44, the stream request on seed 44 if task
#     1456's chain ended without it; if room the stream request on seeds 42/43
# seq1445e.sh (run 5329) still waits for task 1456's chain and runs the post step of its clips (post-s56.rc).
# The post steps write one folder: one at a time, under a lock.
#   seq1445f.sh   (launched once with ttp detach --idle-ok)
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1445
C56=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5317/chain1456.rc     # task 1456's chain, read only
export PORT_SHA=${PORT_SHA:-10155687b2b4344e0a38b5d90be9de33b0a08162}
log() { echo "[seq-f] $(TZ=America/Los_Angeles date '+%H:%M PST') $*"; }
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

( post $R/post-s3.rc flashs3; log "post step of flashs3 (arm S 4 s twins) ended rc $(cat $R/post-s3.rc 2>/dev/null)" ) &

log "chain flashO3 (arm O 4 s twins on ${PORT_SHA:0:12}) goes in line"
bash $D/chain1445.sh flashO3 flasho3 "wex4s-n107-f6-a-s44,ex4s-n107-f6-a-s44,ex4s-n107-f6-a-s42" "ex4s-n107-f6-a-s43" 2
log "chain flashO3 ended rc $(rcof flashO3): $(tail -n 1 $D/flashO3.results 2>/dev/null | cut -c1-200)"
wait
( post $R/post-o3.rc flasho3; log "post step of flasho3 (arm O 4 s twins) ended rc $(cat $R/post-o3.rc 2>/dev/null)" ) &
[ "$(rcof flashO3)" = 0 ] || { log "arm O twins did not end clean: the next chains wait for a look"; wait; exit 6; }
if stopped; then log "a chain stopped for safety: no further chain"; wait; exit 1; fi

bash $D/adopt1445.sh >> $R/adopt.log 2>&1
PS=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s42,ex4s-n243-f6-e-s43
if [ -e $C56 ]; then
    miss=
    for s in 44 42 43; do has flashs56/flashS-mos-n243-f6-t-s$s || miss=$miss,mos-n243-f6-t-s$s; done
    [ -n "$miss" ] && { log "task 1456's chain left out of arm S: ${miss#,}: chain flashS5 renders them too"; PS=$PS,wmos-n243-f6-t-s44$miss; }
else
    log "task 1456's chain has not ended: its arm S tracking shots are read later"
fi
log "chain flashS5 (arm S at 10 s) goes in line"
bash $D/chain1445.sh flashS5 flashs5 "$PS" "wex4s-n243-f6-a-s44,ex4s-n243-f6-a-s44" 3
log "chain flashS5 ended rc $(rcof flashS5): $(tail -n 1 $D/flashS5.results 2>/dev/null | cut -c1-200)"
wait
( post $R/post-s5.rc flashs5 flashs56; log "post step of flashs5 (arm S at 10 s) ended rc $(cat $R/post-s5.rc 2>/dev/null)" ) &
[ "$(rcof flashS5)" = 0 ] || { log "arm S at 10 s did not end clean: arm O at 10 s waits for a look"; wait; exit 6; }
if stopped; then log "a chain stopped for safety: no arm O at 10 s"; wait; exit 1; fi

bash $D/adopt1445.sh >> $R/adopt.log 2>&1
PO=wmos-n243-f6-t-s44,mos-n243-f6-t-s44
OO=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s42,ex4s-n243-f6-e-s43
if [ -e $C56 ] && ! has flasho56/flashO-ex4s-n243-f6-e-s44; then
    log "task 1456's chain left out arm O's stream request on seed 44: chain flashO4 renders it"
    PO=$PO,wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44; OO=ex4s-n243-f6-e-s42,ex4s-n243-f6-e-s43
fi
log "chain flashO4 (arm O at 10 s) goes in line"
bash $D/chain1445.sh flashO4 flasho4 "$PO" "$OO" 3
log "chain flashO4 ended rc $(rcof flashO4): $(tail -n 1 $D/flashO4.results 2>/dev/null | cut -c1-200)"
wait
post $R/post-o4.rc flasho4 flasho56 flashs56
log "post step of flasho4 flasho56 flashs56 ended rc $(cat $R/post-o4.rc 2>/dev/null)"
[ "$(rcof flashO4)" = 0 ] && [ "$(cat $R/post-o4.rc 2>/dev/null)" = 0 ] && [ "$(cat $R/post-s5.rc 2>/dev/null)" = 0 ]
