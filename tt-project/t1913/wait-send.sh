#!/usr/bin/env bash
# t1913: sends the one device job of the landing head once no job of task 1908 runs or waits on yyz2-d30u08's
# broker (the spec: task 1908's jobs go first) and the broker holds no reset or hold of its own. One read of the
# broker a minute. $1: the wait limit in seconds (default 2 h); $2: the tag (default land1; the same tag goes on).
# Exit: send.sh's own code once sent; 75 when the box did not come free within the wait.
set -u
BOX=yyz2-d30u08
ROOT=/home/smarton/fasth3/tt-metal
TAG=${2:-land1}
WHAT="landing head 866e64f2e43c: voice encoder proj, 5 saved cases at F=1, then one LightX2V voice + first + last clip"
cd "$ROOT" || exit 2
end=$(( $(date +%s) + ${1:-7200} ))
while :; do
    st=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=15 "$BOX" 'tt-device-mcp status 2>&1 | sed -n "1,/^RECENT/p"')
    rc=$?
    if [ "$rc" = 0 ] && grep -q '^RUNNING' <<<"$st" && ! grep -qE '/t1908/|🔧|HELD' <<<"$st"; then
        echo "FREE $(date +%H:%M:%S): sending"
        break
    fi
    echo "WAIT $(date +%H:%M:%S) rc=$rc $(grep -cE '/t1908/' <<<"$st") job(s) of 1908, $(grep -cE '🔧|HELD' <<<"$st") broker line(s)"
    [ "$(date +%s)" -ge "$end" ] && { echo "WAIT-TIMEOUT: the box did not come free"; exit 75; }
    sleep 60
done
exec tt-project/harness/templates/broker-box/send.sh run "$BOX" 1913 "$TAG" 570 "$WHAT" -- \
    bash /mnt/raid/smarton/fasth3-d30u08/t1913/bin/flash1913.sh "$TAG"
