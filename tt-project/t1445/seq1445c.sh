#!/bin/bash
# Task #1445: follow-on of seq1445.sh after the coordinator's update of 13:19 PST 12-07. Once chain flashA3 (the 4- and
# 8-forward grids on seed 44) has ended, chain flashA4 renders, in one job of about 420 s of device work:
#   the 124-frame twin (the authors' floor): the tracking shot from text, seed 44, 6 forwards, with its lossless frames
#   and start-noise record for the CPU reference of task #1446;
#   the 4-forward grid on the stream request for seeds 42 and 43 (seed 44 is in chain flashA3);
#   if room: the hedgehog 124-frame twin, then the 4-forward tracking shot on seeds 42 and 43.
# Then a note with the twin's paths (no number: the rows follow after the looks) and the post step of flasha4, which
# waits for seq1445.sh's post step: both write the same folder.
#   seq1445c.sh   (launched once with ttp detach --idle-ok)
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1445
OLD=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5265/seq1445.rc
log() { echo "[seq-c] $(TZ=America/Los_Angeles date '+%H:%M PST') $*"; }
rcof() { cat $D/$1.done 2>/dev/null || echo none; }
P4=wmos-n124-f6-t-s44,mos-n124-f6-t-s44,wex4s-n243-f4-e-s42,ex4s-n243-f4-e-s42,ex4s-n243-f4-e-s43
O4=wex4s-n124-f6-e-s44,ex4s-n124-f6-e-s44,wmos-n243-f4-t-s42,mos-n243-f4-t-s42,mos-n243-f4-t-s43
log "waiting for chain flashA3"
until [ -s $D/flashA3.done ]; do sleep 30; done
if ls $D/*.safety_stop > /dev/null 2>&1; then log "a chain stopped for safety: no follow-on chain"; exit 1; fi
log "chain flashA3 ended rc $(rcof flashA3): chain flashA4 goes in line"
bash $D/chain1445.sh flashA4 flasha4 "$P4" "$O4" 3
log "chain flashA4 ended rc $(rcof flashA4): $(tail -n 1 $D/flashA4.results | cut -c1-200)"
O=$R/out/flasha4; n=flashA-mos-n124-f6-t-s44
if [ -s $O/$n.json ] && [ -s $O/$n.mp4 ] && [ -s $O/noise/flashA-mot-n124-s44.json ]; then
  ttp note "flash twin 124f, the clip for the CPU reference of task #1446: $O/$n.mp4 (HyperFlow Flash as its author's branch runs it, pshah/hyperflow-flash 4bf18ea1f153, 6 forwards, the tracking shot from text, seed 44, 124 frames 1344x768; its record, with the request, the grid and the noise hashes, is $O/$n.json; lossless frames $O/frames/$n.yuv). Start-noise record: $O/noise/flashA-mot-n124-s44.json with -video.npy and -audio.npy beside it. No row yet: ROWS flash twin 124f follows after the crops and the difference video. [Authored by AI]"
  date +%s > $D/seq-twin124.noted
else log "the 124-frame twin is not complete: no note"; fi
until [ -e $OLD ]; do sleep 30; done
bash $D/post1445.sh flasha4 > $R/post-a4.out 2>&1; rc=$?
log "post step of flasha4 ended rc $rc"
[ "$(rcof flashA4)" = 0 ] && [ $rc = 0 ]
