#!/bin/bash
# FastH3 task 2071: the last steps once the detached driver has ended (the daemon runs this model-free as the
# wait's on_pass_cmd; safe to run twice: each step leaves a marker in the data folder).
R=/home/smarton/fasth3/tt-metal
T=/home/smarton/fasth3/data/t2071
TTP=$R/tt-project/harness/bin/ttp
PY="python3 $R/tt-project/t2071/finish.py"
cd $R || exit 1
tail -n 1 $T/driver.log | grep -q 'driver done' || { echo "finish: the driver did not end well: $(tail -n 3 $T/driver.log | tr '\n' ' ')"; exit 1; }
$PY check || exit 1
t1424=$(sed -n '/^===DU/,/^===END/p' $T/final.txt | awk '$2 ~ /fasth3\/t1424$/ {print $1}')
led() { # $1 id, $2 text: edit once
  [ -e $T/.ledger-$1.ok ] && return 0
  $TTP machines change edit $1 --what "$2" > $T/ledger-$1.out 2>&1 && touch $T/.ledger-$1.ok || { echo "finish: ledger edit $1 failed: $(tail -n 2 $T/ledger-$1.out)"; return 1; }
}
led 6362 "t778: FastH3's files under /data/smarton/fasth3 on exabox. Task 2071 removed the staged weights, converted weight caches, builds, trees, kernel and package caches, venvs and the result folders on 12-17 and 12-18 (the results are on the project host). Left: bin/ (toolkit), nodes/ (pre-check files), uv-python/ (107 MiB), t778 (65 MiB), t417 (39 MiB), t793, t1424 scripts and logs, small folders, loose logs and t2071-rm.log" || exit 1
led 6401 "t800: exabox toolkit in /data/smarton/fasth3/bin (copied at every submit) with fh-share-build.sh and the opt-in options --share-build and FH_SHARE_KERNELS (commit 7f8d3b969e09). Task 2071 removed the test tree trees/t800a and the kernel caches under jit/ (12-17, 12-18); the toolkit stays" || exit 1
led 7750 "t1424: /data/smarton/fasth3/t1424 on exabox's shared file system. Task 2071 removed the packed python trees (t1424/in); left there: ${t1424:-an unmeasured number of} MiB of batch scripts, logs and job files" || exit 1
if [ ! -e $T/.note-last.ok ]; then
  $PY note > $T/last-note.txt || exit 1
  n=$(wc -c < $T/last-note.txt); [ "$n" -lt 3900 ] || { echo "finish: the last note has $n characters"; exit 1; }
  $TTP note --reply 12c73cc4f8828be1 "$(cat $T/last-note.txt)" > $T/last-note.out 2>&1 || { echo "finish: last note failed: $(tail -n 3 $T/last-note.out)"; exit 1; }
  touch $T/.note-last.ok
fi
$PY result "${TTP_RESULT:-$T/result.final.json}" $T/last-note.out || exit 1
