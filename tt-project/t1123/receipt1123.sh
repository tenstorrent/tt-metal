#!/usr/bin/env bash
# receipt1123.sh RUN_DIR: once the daemon took run RUN_DIR's `ttp notify` lines for posting (it renames
# notify.jsonl to notify.jsonl.sent when the posts commit), record the milestone receipts of o425 and o426 whose
# paths those alerts carry. Model-free. A worker cannot post inside the chat itself and a waiting hand-off's
# message is not posted there, so the alert is this task's only way to the user. Gives up after 40 minutes.
set -u
RUN=$1
F=/home/smarton/fasth3/private
A=/home/smarton/chat-run/hf/alley
MF=$F/full-steps/clips/v1nm025-alley-10-f49-d-s6.mp4
S3A=$F/sulphur3/clips/s3-alley-10-f49-d-s6.mp4
S3H=$F/sulphur3/clips/s3-ex4s-10-f49-d-s44.mp4
BESIDE=$F/lightx2v-10eros/BESIDE-ARMS.txt
cd /home/smarton/fasth3/tt-metal || exit 2
for p in "$MF" "$S3A" "$S3H" "$BESIDE" "$A/mysticfull-alley-s6.mp4" "$A/h3full-alley-s6.mp4"; do
    [ -s "$p" ] || { echo "missing: $p"; exit 3; }
done
[ -s "$RUN/notify.jsonl" ] || [ -e "$RUN/notify.jsonl.sent" ] || { echo "no notify file in $RUN"; exit 3; }
n=0
until [ -e "$RUN/notify.jsonl.sent" ]; do
    n=$((n + 1))
    if [ "$n" -gt 120 ]; then
        echo "the daemon did not take the notifies within 40 minutes: no receipt"
        for o in o425 o426; do
            ttp obligation progress "$o" "task #1123: the alerts with the milestone paths (run $(basename "$RUN") notify.jsonl) were not taken for posting within 40 minutes of the hand-off: no milestone receipt recorded"
        done
        exit 1
    fi
    sleep 20
done
T=$(TZ=America/Los_Angeles date '+%H:%M %Z %m-%d')
HOW="Checked on disk; sent to the user as an alert by ttp notify of run $(basename "$RUN"), which the daemon took for posting by $T (notify.jsonl.sent). Not posted inside chat c3897f6 by the worker: it cannot, and a waiting hand-off's message is not posted there."
rc=0
ttp obligation receipt o426 "Mystic full (ErosMax + Mystic 0.25, file v1nm025) alley seed 6, task #1143's job 152 on blx04: $MF. Its job record's switches: Sol attention off, low-res steps 0, step cache off, AdaLN precompute off, dynamic length off, AGMM mode accurate, QKV, feed-forward and SDPA matmuls at HiFi2 (not HiFi4), traced on. $HOW" --milestone mystic-full-pair || rc=1
ttp obligation receipt o426 "First Mystic full (v1nm025) pair on the alley, seed 6: our driver's $MF beside the front-door $A/mysticfull-alley-s6.mp4 and base H3 full $A/h3full-alley-s6.mp4. $HOW" --milestone mystic-full-pair-0600 || rc=1
ttp obligation receipt o425 "First Sulphur 3 50-step clips (task #1140's jobs 140 and 142 on blx04): $S3A and $S3H. $HOW" --milestone s3-first-clips || rc=1
ttp obligation receipt o425 "The 19 front-door clips of ErosMax, ErosMax + Mystic and base H3 with LightX2V and HyperFlow, alley seed 6 and hedgehog seed 44 (the start noise is drawn from the seed the same way): listed in $BESIDE and path by path in the alert. $HOW" --milestone beside-arms || rc=1
echo "receipts recorded at $T, rc $rc"
exit "$rc"
