#!/bin/bash
# Task 1524, the wake after host1524c (the swap units): the finisher, the second reply to sulphur, its id, the commit.
# Usage: bash tt-project/t1524/post2_1524.sh      in the project root, inside a worker run. Sends one note, once.
# Exit 0: all done: copy tt-project/t1524/result.final.json to $TTP_RUN_DIR/result.json.
# 3: not mechanical, nothing sent (the finisher said why). 6: the send failed, nothing recorded (reply2.failed).
# 5: the reply went but its id was not read: take it from reply2.out, then `finish2_1524.py --id ID` and tp-commit.
cd "$(dirname "$0")/../.." || exit 2
D=tt-project/t1524; T=tt-project/harness/bin
if [ -e $D/result.final.json ] && ! grep -q '{{ID}}' $D/result.final.json; then echo "post2: already done"; exit 0; fi
if [ -s $D/reply2.out ]; then echo "post2: the reply was sent before; its id is in $D/reply2.out"; exit 5; fi
python3 -I -B $D/finish2_1524.py | cut -c1-330; rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || exit "$rc"
$T/ttp note --reply ab375718822603d0 "$(cat $D/REPLY2-sulphur.txt)" > $D/reply2.out 2>&1; rc=$?
head -8 $D/reply2.out | cut -c1-300
[ $rc -eq 0 ] || { mv $D/reply2.out $D/reply2.failed; echo "post2: the send failed, rc=$rc"; exit 6; }
id=$(grep -oE '\b[0-9a-f]{16}\b' $D/reply2.out | grep -v ab375718822603d0 | head -1)
[ -n "$id" ] || { echo "post2: no note id in the output"; exit 5; }
python3 -I -B $D/finish2_1524.py --id "$id" || exit 5
$T/ttp note "t1524: second reply to sulphur sent (note $id): loss per stage at frame 0; $(grep -o '"case": "[ACM]"' $D/result.final.json)" | head -3 | cut -c1-200
$T/tp-commit "tt-project: t1524 the swap rows, the second reply to sulphur, the hand-off text" $D/ROWS-host.txt $D/REPLY2-sulphur.txt $D/result.final.json $D/NOTES.md $D/reply2.out | tail -2 | cut -c1-200
$T/tp-commit --check | grep t1524; echo "post2: done, id $id"
