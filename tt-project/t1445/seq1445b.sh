#!/bin/bash
# Task #1445: follow-on of seq1445.sh for the case that chain flashA1 ends short of its plan (its first job, 623,
# spent its time on converting the Flash transformer and wrote 174 of the leaf's 504 tensors): chain flashA1b renders
# the rest of the same plan under the same label (the driver skips clips that are there), with no model run in
# between, then the same steps as seq1445.sh. Ends at once when chain flashA1 ended clean (seq1445.sh goes on then).
# The second post step of flasha1 waits for the first one: both write the same folder.
#   seq1445b.sh   (launched once with ttp detach --idle-ok)
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1445
log() { echo "[seq-b] $(TZ=America/Los_Angeles date '+%H:%M PST') $*"; }
rcof() { cat $D/$1.done 2>/dev/null || echo none; }
P1=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,ex4s-n243-f6-e-s42,ex4s-n243-f6-e-s43,wmos-n243-f6-t-s44,mos-n243-f6-t-s44
P2=wex4s-n107-f6-a-s44,ex4s-n107-f6-a-s44,ex4s-n107-f6-a-s42,ex4s-n107-f6-a-s43,wmos-n243-f6-t-s42,mos-n243-f6-t-s42,mos-n243-f6-t-s43,wex4s-n243-f6-a-s44,ex4s-n243-f6-a-s44
P3=wex4s-n243-f4-e-s44,ex4s-n243-f4-e-s44,wex4s-n243-f8-e-s44,ex4s-n243-f8-e-s44,wmos-n243-f4-t-s44,mos-n243-f4-t-s44,wmos-n243-f8-t-s44,mos-n243-f8-t-s44
log "waiting for chain flashA1"
until [ -s $D/flashA1.done ]; do sleep 30; done
if [ "$(rcof flashA1)" = 0 ]; then log "chain flashA1 ended clean: seq1445.sh goes on, nothing to do here"; exit 0; fi
if [ -e $D/flashA1.safety_stop ]; then log "chain flashA1 stopped for safety: no follow-on chain"; exit 1; fi
log "chain flashA1 ended rc $(rcof flashA1), short of its plan: chain flashA1b renders the rest"
bash $D/chain1445.sh flashA1b flasha1 "$P1" - 3
log "chain flashA1b ended rc $(rcof flashA1b): $(tail -n 1 $D/flashA1b.results | cut -c1-200)"
until [ -s $D/seq-post-a1.rc ]; do sleep 30; done
( bash $D/post1445.sh flasha1 > $R/post-a1b.out 2>&1; echo $? > $D/seq-post-a1b.rc; log "second post step of flasha1 ended rc $(cat $D/seq-post-a1b.rc)" ) &
PP=$!
if [ "$(rcof flashA1b)" != 0 ]; then wait $PP; log "chain flashA1b did not end clean: no further chain"; exit 1; fi
bash $D/chain1445.sh flashA2 flasha2 "$P2" - 3
log "chain flashA2 ended rc $(rcof flashA2): $(tail -n 1 $D/flashA2.results | cut -c1-200)"
O=$R/out/flasha2; tw=1
for s in 44 42 43; do [ -s $O/flashA-ex4s-n107-f6-a-s$s.json ] && [ -s $O/flashA-ex4s-n107-f6-a-s$s.mp4 ] || tw=0; done
if [ $tw = 1 ]; then
  ttp note "flash twins: $O/flashA-ex4s-n107-f6-a-s{44,42,43}.mp4 (HyperFlow Flash as its author's branch runs it, pshah/hyperflow-flash 4bf18ea1f153, 6 forwards, hedgehog ex4 start picture, 107 frames 1344x768; the record of each clip, with its request, grid and noise hashes, is the .json beside it; lossless frames in $O/frames/<name>.yuv). Start-noise records: $O/noise/flashA-*-n107-s<seed>.json, with the rows in the -video.npy and -audio.npy beside it (float32, sha256 in the .json). For task #1446. [Authored by AI]" && log "twins note posted" || log "twins note FAILED: post it by hand"
  date +%s > $D/seq-twins.noted
else log "twins not complete: no note"; fi
wait $PP
if [ "$(rcof flashA2)" != 0 ]; then bash $D/post1445.sh flasha2 > $R/post-a2.out 2>&1; log "chain flashA2 did not end clean: no grids chain"; exit 1; fi
bash $D/chain1445.sh flashA3 flasha3 "$P3" - 3
log "chain flashA3 ended rc $(rcof flashA3): $(tail -n 1 $D/flashA3.results | cut -c1-200)"
bash $D/post1445.sh flasha2 flasha3 > $R/post-a23.out 2>&1; rc=$?
log "post step of flasha2 and flasha3 ended rc $rc"
[ "$(rcof flashA3)" = 0 ] && [ $rc = 0 ]
