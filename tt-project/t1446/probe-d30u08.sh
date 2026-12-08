#!/bin/bash
# task 1446: wait probe for the clean-up of our idle home folder on yyz2-d30u08 (change entry 7905). Read-only.
# Exit 0 once Quad's row for d30u08 in its box-status file starts with "free" (its soak, due to end about
# 04:00 PST 12-08, is over), once the clean-up's own marker exists, or once LATE has passed (a run then decides).
# Exit 1 with one constant line while Quad's row is not free.
TSV=/home/smarton/quad/results/yyz2-803/box-status.tsv
D=/home/smarton/fasth3/data/t1446
LATE=${LATE:-1796745600}  # 08:00 PST 12-08
[ -e "$D/clean-d30u08.done" ] && { echo "t1446: the d30u08 clean-up is done ($D/clean-d30u08.done)"; exit 0; }
q=$(awk -F'\t' '$1 == "d30u08" || $1 == "yyz2-d30u08" {print $2; exit}' "$TSV" 2> /dev/null)
case "$q" in free*) echo "t1446: Quad's row for d30u08 is free: run tt-project/t1446/clean-d30u08.sh"; exit 0 ;; esac
[ "$(date +%s)" -ge "$LATE" ] && { echo "t1446: 08:00 PST 12-08 has passed and Quad's row for d30u08 is not free"; exit 0; }
echo "t1446: waiting for Quad's row of d30u08 to be free (soak due to end about 04:00 PST 12-08) before our folder there is removed"; exit 1
