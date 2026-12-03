#!/bin/bash
# waitlook1123.sh <row> <the sequence's .rc file> <the look follower's .rc file>   (read only, model-free: retry_when)
# Exit 0 (wake the task) when the look of the row is made or skipped (chains/look-<row>.rc), when the look follower
# ended, or when the sequence still runs and chains/seq.log got no line for 30 minutes (seq1123s.sh writes one at
# least every 15: a silent log is a stuck or dead sequence). Exit 1 while none holds. One line names the wait.
D=$(cd "$(dirname "$0")" && pwd); C=$D/chains
row=${1:?row}; seq=${2:?the sequence rc file}; fol=${3:?the follower rc file}
[ ! -e $C/look-$row.rc ] || { echo "task 1123: the look of row $row is there ($(head -c 80 $C/look-$row.rc | tr -d '\n'))"; exit 0; }
[ ! -e "$fol" ] || { echo "task 1123: the look follower ended (code $(head -c 20 "$fol" | tr -d '\n')) without a look of row $row"; exit 0; }
age=$(($(date +%s) - $(stat -c %Y "$C/seq.log" 2> /dev/null || echo 0)))
[ -e "$seq" ] || [ "$age" -lt 1800 ] || { echo "task 1123: no sequence log line for $((age / 60)) minutes"; exit 0; }
echo "task 1123 waits: no look of row $row yet (row state: $(cat $C/$row.done 2> /dev/null || echo running or waiting)), the sequence's last log line is $((age / 60)) min old"
exit 1
