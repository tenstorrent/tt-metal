#!/bin/bash
# t999 on_pass_cmd: hand in the hand-off land999.sh wrote once it landed; else print its log tail (a run then judges).
#   done999.sh <task run dir>
D=/home/smarton/fasth3/tt-metal/tt-project/t999; RUN=${1:?run dir}
if [ "$(cat "$RUN/land999.rc" 2>/dev/null)" = 0 ] && [ -s $D/final.json ]; then
  cp $D/final.json "${TTP_RESULT:?}.tmp" && mv "$TTP_RESULT.tmp" "$TTP_RESULT" && echo "t999: landed, hand-off written" && exit 0
fi
echo "t999: land999.sh ended with $(cat "$RUN/land999.rc" 2>/dev/null || echo 'no exit code') and no landing; its log tail:"
tail -25 "$RUN/land999.log" 2>/dev/null
exit 1
