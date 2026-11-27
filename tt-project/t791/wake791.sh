#!/bin/bash
# t791, host only, after a wait: the zone tables of finished blx04 profiles, the exabox run folder once that run has
# ended, and one summary of all of it in /home/smarton/fasth3/data/t791/RESULTS.md.
D=$(cd "$(dirname "$0")" && pwd); RUN=exa-ops-t791-1127T082411
cd /home/smarton/fasth3/tt-metal || exit 1
bash $D/parse791.sh
if timeout 60 tt-project/exabox/submit.sh status $RUN >/dev/null 2>&1; then
  timeout 900 tt-project/exabox/submit.sh fetch $RUN 2>&1 | tail -3 || echo "[wake791] fetch failed"
fi
source python_env/bin/activate
python $D/sum791.py > /home/smarton/fasth3/data/t791/RESULTS.md 2>&1; tail -4 /home/smarton/fasth3/data/t791/RESULTS.md
exit 0
