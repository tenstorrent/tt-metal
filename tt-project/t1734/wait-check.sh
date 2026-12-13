#!/bin/bash
# Task 1734: exit 0 once the serving project (sulphur) has a reply newer than the consumed ones on a watched thread.
# Read-only. 1 = not yet.
r=1
AFTER="--after ac9b95971a0161b8 --after 1d3a084bee1bb4d6 --after 7d980a0eba48317a --after 72187384548b36cf --after dffb4716b18d4bd7 --after a899d379dd1934e9 --after 624a6cec1f04faea --after a7c3a6efe525ad02 --after b48ed9950ad53bd5"
for h in 28c507e22b929dd8 c4ad1a202f8c3cd2 70083eaf2389d3a9 a4351d596b2a3ff8 ed44d2b8c3560c57 976e1c9d7685989d 9a4c18e63b0eeffd dffb4716b18d4bd7 a899d379dd1934e9 624a6cec1f04faea 72187384548b36cf 234d6ca06782bb1d a7c3a6efe525ad02 b48ed9950ad53bd5 30096e2497b2828d; do
  ttp ack-wait probe --from sulphur --hash $h $AFTER --peer-task 10640 >/dev/null 2>&1
  c=$?
  if [ $c -eq 0 ]; then echo "reply from sulphur naming $h"; exit 0; fi
  [ $c -ne 1 ] && r=$c
done
echo "no new reply from sulphur on the watched threads"
exit $r
