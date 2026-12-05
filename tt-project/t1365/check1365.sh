#!/bin/bash
# Task 1365, rule 7: the re-encodes of our check clips (and two extras for information) and their rows.
# run as: harness/bin/fasth3-cpu bash tt-project/t1365/check1365.sh   (from the project root)
set -e
here=$(cd "$(dirname "$0")" && pwd)
D=/home/smarton/fasth3/data/t1365
B=/home/smarton/chat-run/cb/b1
M4=/home/smarton/chat-run/r44/1205/row44/mystic4-ex4-i2v-s44.mp4
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
{
  bash "$here/encode1365.sh" console $B/lx-s43.mp4 $D/chk-console 1605
  bash "$here/encode1365.sh" chili $B/em-s44.mp4 $D/chk-chili 5392
  bash "$here/encode1365.sh" chili $M4 $D/extra-chili-mystic4 5392
  bash "$here/encode1365.sh" console $B/em-s44.mp4 $D/extra-console-em44 1605
} > $D/encode.log 2>&1
grep -c ENCODE-DONE $D/encode.log
$PY -I -B "$here/refs1365.py" rows $D/check.jsonl \
  check-console-A-lx-s43=$D/chk-console-A.mp4 check-console-B-lx-s43=$D/chk-console-B.mp4 \
  check-chili-A-em-s44=$D/chk-chili-A.mp4 check-chili-B-em-s44=$D/chk-chili-B.mp4 \
  extra-chili-A-row44-mystic4-s44=$D/extra-chili-mystic4-A.mp4 extra-chili-B-row44-mystic4-s44=$D/extra-chili-mystic4-B.mp4 \
  extra-console-A-em-s44=$D/extra-console-em44-A.mp4 extra-console-B-em-s44=$D/extra-console-em44-B.mp4
