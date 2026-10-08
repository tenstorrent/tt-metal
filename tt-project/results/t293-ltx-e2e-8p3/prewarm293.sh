#!/bin/bash
# t293: wait for setup293.sh to finish (setup.rc), then queue ONE main-arm prewarm job (fills main's cold JIT cache)
# on this box's broker and exit. Writes prewarm.jobid (broker job id) or prewarm.err. Timed runs are submitted later.
D=/var/tmp/fasth3/t293
for i in $(seq 1 180); do [ -e $D/setup.rc ] && break; sleep 60; done
rc=$(cat $D/setup.rc 2>/dev/null || echo missing)
[ "$rc" = 0 ] || { echo "setup rc=$rc $(date -u '+%F %T')" > $D/prewarm.err; exit 1; }
[ -e $D/main/ttnn/ttnn/_ttnn.so ] || { echo "no _ttnn.so" > $D/prewarm.err; exit 1; }
tt-device-mcp run-bg -w $D -t 600 "bash $D/run293.sh main" 2>&1 | tee $D/prewarm.submit
grep -oE '[0-9]+' $D/prewarm.submit | head -1 > $D/prewarm.jobid
