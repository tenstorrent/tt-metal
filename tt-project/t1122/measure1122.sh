#!/bin/bash
# measure1122.sh: the chat agent's first.py (read only, run with -I from another directory) on every exported clip; then TABLE.txt. CPU only.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
O=/home/smarton/fasth3/private/served-vs-dense
mkdir -p $O/measures
cd /home/smarton/fasth3/data/t1122/tmp || exit 1
$P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I /home/smarton/chat-run/first.py $O/clips/*.mp4 > $O/measures/first.txt.tmp 2> $O/measures/first.err || exit 1
mv $O/measures/first.txt.tmp $O/measures/first.txt
/home/smarton/fasth3/tt-metal/python_env/bin/python -I $P/t1122/table1122.py
