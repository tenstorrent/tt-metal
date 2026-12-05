#!/bin/bash
# t1334: once the VBench list of post1334.sh has ended (vb.done), write TABLE.txt again so it holds the
# VBench rows. The post run that started before the table() fix keeps the old function, whose rename fails.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
R=/home/smarton/fasth3/private/blur-mystic
end=$(( $(date +%s) + 2700 ))
until [ -e "$R/vb.done" ]; do
    [ "$(date +%s)" -ge "$end" ] && { echo "no vb.done after 45 min"; exit 1; }
    sleep 30
done
tmp="$R/TABLE.txt.new.$$.$RANDOM"
if "$PY" -I "$T/t1334/table1334.py" > "$tmp" 2>> "$R/log/table.log"; then
    mv "$tmp" "$R/TABLE.txt"; rm -f "$R"/TABLE.txt.tmp.*
    echo "table rewritten $(TZ=America/Los_Angeles date '+%H:%M PST'), VB rows: $(cat "$R"/vb/*.log 2>/dev/null | grep -c '^VB ')"
else
    rm -f "$tmp"; echo "table failed (log/table.log)"; exit 1
fi
