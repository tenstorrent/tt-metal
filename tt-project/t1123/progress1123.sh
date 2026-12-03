#!/bin/bash
# progress1123.sh <epoch>   (model-free; run detached by run 4340)
# At <epoch>, if the look of row v1nhf is not made yet, record progress on the task's obligations with the
# sequence's own state lines as evidence (the task then still waits on blx04's line; the 2 h progress rule).
# With the look made it does nothing: the wake that reads the look records the progress.
D=$(cd "$(dirname "$0")" && pwd); C=$D/chains
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
at=${1:?epoch}
now=$(date +%s); [ "$now" -ge "$at" ] || sleep $((at - now))
[ ! -e $C/look-v1nhf.rc ] || { echo "the look of row v1nhf is there: the wake records the progress"; exit 0; }
ev="$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d'): task 1123 waits on blx04's line for row v1nhf (ErosMax full file + HyperFlow, 8 forwards); row state: $(tr '\n\t' '; ' < $C/v1nhf.state | tail -c 200) the sequence's last log line: $(tail -n 1 $C/seq.log | head -c 300)"
for o in o408 o379 o426 o425 o423; do $TTP obligation --project FastH3 --task 1123 progress $o "$ev"; done
