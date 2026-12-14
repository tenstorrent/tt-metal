#!/usr/bin/env bash
# t1909: sends the one device job once no job of tasks 1908, 1891 or 1895 runs or waits on yyz2-d30u08's broker
# and the broker holds no reset or hold of its own (orders 6005 and 6015). One read of the broker a minute.
# Exit: send.sh's own code once sent; 75 when the box did not come free within the wait ($1 seconds, default 3 h).
set -u
BOX=yyz2-d30u08
ROOT=/home/smarton/fasth3/tt-metal
WHAT="encoder-only proj candidate bd1364aa100a: fixed vs own length before/after, 5 saved cases"
cd "$ROOT" || exit 2
end=$(( $(date +%s) + ${1:-10800} ))
while :; do
    st=$(timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=15 "$BOX" 'tt-device-mcp status 2>&1 | sed -n "1,/^RECENT/p"')
    rc=$?
    if [ "$rc" = 0 ] && grep -q '^RUNNING' <<<"$st" && ! grep -qE '/t(1908|1891|1895)/|🔧|HELD' <<<"$st"; then
        echo "FREE $(date +%H:%M:%S): sending"
        break
    fi
    echo "WAIT $(date +%H:%M:%S) rc=$rc $(grep -cE '/t(1908|1891|1895)/' <<<"$st") job(s) of 1908/1891/1895, $(grep -cE '🔧|HELD' <<<"$st") broker line(s)"
    [ "$(date +%s)" -ge "$end" ] && { echo "WAIT-TIMEOUT: the box did not come free"; exit 75; }
    sleep 60
done
exec tt-project/harness/templates/broker-box/send.sh run "$BOX" 1909 proj1 570 "$WHAT" -- \
    bash /mnt/raid/smarton/fasth3-d30u08/t1909/bin/flash1909.sh proj1
