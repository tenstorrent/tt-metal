#!/bin/bash
# t828: score every VBench line still open, except the round score828.sh is in, on the exabox nodes' CPUs
# (fasth3-score --exabox), then rewrite the page. While vb-exa.running exists vblist828.py leaves these lines out,
# so score828.sh does not count them as failed; lines exabox did not score go back to score828.sh after it.
P=/home/smarton/fasth3/tt-metal/tt-project
D=$P/t828
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
trap 'rm -f $D/vb-exa.running' EXIT
$PY -I $D/vblist828.py 500 | grep -v -F -f <(cut -d' ' -f4 $D/vb.list) > $D/vb-exa.list.tmp
mv -f $D/vb-exa.list.tmp $D/vb-exa.list
[ -s $D/vb-exa.list ] || { echo "[scorex828] nothing to send"; exit 0; }
touch $D/vb-exa.running
echo "[scorex828] $(wc -l < $D/vb-exa.list) line(s) to exabox $(TZ=America/Los_Angeles date '+%H:%M PST')"
$P/harness/bin/fasth3-score --exabox --list $D/vb-exa.list
rc=$?
ok=0
while read -r f tag dims log; do grep -qs '^VB ' "$log" && ok=$((ok + 1)); done < $D/vb-exa.list
rm -f $D/vb-exa.running
bash $D/refresh828.sh >> $D/refresh.log 2>&1
$P/harness/bin/ttp progress report result --key t828-vb-exa "VBench on exabox: $ok of $(wc -l < $D/vb-exa.list) line(s) scored, page rewritten" > /dev/null 2>&1
echo "[scorex828] rc=$rc scored=$ok of $(wc -l < $D/vb-exa.list) $(TZ=America/Los_Angeles date '+%H:%M PST')"
exit $rc
