#!/bin/bash
# Task #1445: what follows chain flashA1 for arm A (HyperFlow Flash as its author's branch runs it), with no model
# run in between: the post step of job 1's clips, chain flashA2 (the 4 s start-picture twins for task #1446 first,
# then the tracking shot on seeds 42 and 43 and the 10 s start-picture clip), the note that names the twins, chain
# flashA3 (the 4- and 8-forward grids on seed 44, both scenes) and the post step of both. One FastH3 job is in
# blx04's line at a time (blx04-submit.sh), so the chains run one after another. A post step never runs beside
# chain flashA3, whose seconds a clip are reported.   seq1445.sh   (launched once with ttp detach --idle-ok)
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1445
log() { echo "[seq] $(TZ=America/Los_Angeles date '+%H:%M PST') $*"; }
rcof() { cat $D/$1.done 2>/dev/null || echo none; }
P2=wex4s-n107-f6-a-s44,ex4s-n107-f6-a-s44,ex4s-n107-f6-a-s42,ex4s-n107-f6-a-s43,wmos-n243-f6-t-s42,mos-n243-f6-t-s42,mos-n243-f6-t-s43,wex4s-n243-f6-a-s44,ex4s-n243-f6-a-s44
P3=wex4s-n243-f4-e-s44,ex4s-n243-f4-e-s44,wex4s-n243-f8-e-s44,ex4s-n243-f8-e-s44,wmos-n243-f4-t-s44,mos-n243-f4-t-s44,wmos-n243-f8-t-s44,mos-n243-f8-t-s44
log "waiting for chain flashA1"
until [ -s $D/flashA1.done ]; do sleep 30; done
log "chain flashA1 ended rc $(rcof flashA1): $(tail -n 1 $D/flashA1.results | cut -c1-200)"
( bash $D/post1445.sh flasha1 > $R/post-a1.out 2>&1; echo $? > $D/seq-post-a1.rc; log "post step of flasha1 ended rc $(cat $D/seq-post-a1.rc)" ) &
PP=$!
if [ "$(rcof flashA1)" != 0 ]; then wait $PP; log "chain flashA1 did not end clean: no further chain"; exit 1; fi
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
