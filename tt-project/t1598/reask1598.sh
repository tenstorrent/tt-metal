#!/bin/bash
# t1598: the on_pass_cmd of the first wait stage (probe: wake1598.sh). It runs model-free once that probe passed:
# sulphur answered note d7746a026831224b, or the note has been filed for 30 minutes with no answer. In the second case
# it sends the one re-ask the spec allows (text: note-sulphur-2.txt, id 2db7b8ab820d0e2e = the harness's id of that
# text) and records it in reask.id, so it is never sent twice. It touches no box and writes no hand-off: the next wait
# stage (an answer to the note or to the re-ask) follows. Exit 1 wakes a run with its output.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 1
N=d7746a026831224b; R=2db7b8ab820d0e2e; D=/home/smarton/fasth3/data/t1598; TTP=tt-project/harness/bin/ttp
TXT=tt-project/t1598/note-sulphur-2.txt
mkdir -p $D
if $TTP ack-wait probe --from sulphur --hash $N > /dev/null 2>&1; then echo "sulphur answered note $N: no re-ask"; exit 0; fi
if [ -s $D/reask.id ]; then echo "the re-ask was sent before: $(head -n 1 $D/reask.id)"; exit 0; fi
F=; [ -s $D/filed.epoch ] && F=$(tr -cd 0-9 < $D/filed.epoch)
if [ -z "$F" ] || [ $(($(date +%s) - F)) -lt 1800 ]; then
  echo "note $N: no answer, and not filed for 30 minutes yet: no re-ask sent"; exit 1
fi
[ -s $TXT ] || { echo "the re-ask text $TXT is missing: nothing sent"; exit 1; }
OUT=$($TTP note --to sulphur "$(cat $TXT)" 2>&1); RC=$?
echo "$OUT" | tail -n 5 | cut -c1-400
if [ $RC -ne 0 ]; then echo "the re-ask was not sent (rc $RC)"; exit 1; fi
P=$(echo "$OUT" | grep -oE '\b[0-9a-f]{16}\b' | head -n 1)
{ echo $R; date +%s; [ -n "$P" ] && [ "$P" != $R ] && echo "printed id $P"; } > $D/reask.id.tmp
mv $D/reask.id.tmp $D/reask.id
echo "re-ask sent to sulphur: $R"
exit 0
