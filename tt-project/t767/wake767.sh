#!/bin/bash
# t767: fetch the exabox batch named in the submit log and write its report (CPU only, no model).
# Usage: wake767.sh <submit log of the run>   -> /home/smarton/fasth3/data/t767/report767.txt
set -u
D=$(dirname "$(readlink -f "$0")"); X=$D/../exabox/submit.sh; O=/home/smarton/fasth3/data/t767
RUN=$(sed -n 's/^run=//p' "$1" | tail -1); [ -n "$RUN" ] || { echo "[t767] no run name in $1"; exit 3; }
timeout 240 $X fetch $RUN > $O/fetch767.log 2>&1 || { echo "[t767] fetch of $RUN failed or timed out: $O/fetch767.log"; exit 1; }
{ date -u "+report of $RUN at %F %T UTC"; python3 $D/rep767.py /home/smarton/fasth3/data/exabox/$RUN
  echo; echo "== exa767.log (tail)"; find /home/smarton/fasth3/data/exabox/$RUN -maxdepth 3 -name exa767.log -exec tail -n 40 {} \;
  for b in $O/out_base_ab10_*_r[12]; do n=${b/out_base_/out_s2nc_}; [ -s $b/results.jsonl ] && [ -s $n/results.jsonl ] || continue
    echo; echo "== blx04 same-job A/B $(basename $b) against s2nc"; python3 $D/read_ab.py $b $n; done
  [ ! -s $D/ab4.results ] || { echo; echo "== blx04 chain ab4"; cat $D/ab4.results; }; } > $O/report767.new 2>&1
mv $O/report767.new $O/report767.txt; echo "[t767] report: $O/report767.txt"
if grep -q '^== ab' $O/report767.txt; then
  $D/../harness/bin/ttp obligation progress o93 "t767 batch results fetched: $O/report767.txt ($(grep -c '^== ab' $O/report767.txt) A/B tables)" > /dev/null 2>&1
fi
exit 0
