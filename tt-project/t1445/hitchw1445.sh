#!/bin/bash
# Task #1445: the hitch read of arm S's tracking shots as soon as their clips are there, before task 1456's chain ends
# (seq1445e.sh's watcher only acts once that chain ended). Every 60 s: copy what task 1456 has (adopt1445.sh, under the
# post steps' lock); once the tracking shot of arm S on seeds 44/42/43 is there (task 1456's copies in out/flashs56, or
# this task's own in out/flashs4), run hitch1445.sh on the three and write hitch-s56.rc. After 3 h it reads what is
# there (rc 3 when none). Reads only; writes this task's data folder. No device, no model.
#   hitchw1445.sh    (launched once with ttp detach --idle-ok)
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1445
end=$(( $(date +%s) + 10800 ))
log() { echo "[hitchw] $(TZ=America/Los_Angeles date '+%H:%M PST') $*"; }
clip() {  # clip <seed>: the frames file of arm S's tracking shot on that seed, if its record is there
    local l
    for l in flashs56 flashs4; do
        [ -s $R/out/$l/flashS-mos-n243-f6-t-s$1.json ] && [ -s $R/out/$l/frames/flashS-mos-n243-f6-t-s$1.yuv ] \
            && { echo $R/out/$l/frames/flashS-mos-n243-f6-t-s$1.yuv; return 0; }
    done
    return 1
}
while :; do
    ( flock 9; bash $D/adopt1445.sh >> $R/adopt.log 2>&1 ) 9> $R/post.lock
    ys=; n=0
    for s in 44 42 43; do y=$(clip $s) && { ys="$ys $y"; n=$((n + 1)); }; done
    [ $n = 3 ] && break
    [ "$(date +%s)" -ge $end ] && { log "3 h without the three tracking shots: $n there"; break; }
    sleep 60
done
[ $n -gt 0 ] || { echo 3 > $R/hitch-s56.rc.tmp; mv $R/hitch-s56.rc.tmp $R/hitch-s56.rc; exit 3; }
log "$n tracking shots of arm S are there: hitch read"
bash $D/hitch1445.sh $R/post/HITCH-s56.txt $R/post/hitch $ys
rc=$?; [ $n = 3 ] || rc=3
log "hitch read ended rc $rc: $R/post/HITCH-s56.txt"
echo $rc > $R/hitch-s56.rc.tmp; mv $R/hitch-s56.rc.tmp $R/hitch-s56.rc
exit $rc
