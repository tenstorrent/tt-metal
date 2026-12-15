#!/bin/bash
# tt-project/t1917/sendr5d.sh: run 7630, the feed check of R5 (ErosMax stream recipe, forward 1 fed the authors' fp32
# input). Job r5b's "input" row read -0.0001: drive1917e.py records the held rows before the feed, and that CPU run has
# its own noise. The driver now reads the held rows back after the feed (pass row key fed_check). This script waits for
# the route to yyz2-d30u08, stages the driver there (sha256 checked), sends job r5d (r5b again) through the box's broker
# (send.sh run: device-lint, occupancy, -t 600 --preemptable) after two broker reads 40 s apart list no job of task
# 1916, compares on the box's CPUs 60-63 at nice 19 and posts the row to the coordinator and to ltx-rt-mac.
# Run detached: ttp detach t1917-r5d --step none --idle-ok "waits on the route and the yyz2-d30u08 broker" -- bash tt-project/t1917/sendr5d.sh
# Codes: 0 done; 4 the driver did not stage; 6 the device job failed; 7 no check in its rows; 75 the wait is over.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
BOX=yyz2-d30u08; Q=/mnt/raid/smarton/fasth3-d30u08/t1917; PY=/mnt/raid/smarton/fasth3-d30u08/venv/bin/python
K=/home/smarton/fasth3/tt-metal/tt-project/harness/templates/broker-box
P=/home/smarton/fasth3/private/t1917; D=tt-project/t1917/drive1917e.py; TAG=${TAG:-r5d}
END=$(( $(date +%s) + ${WAIT_S:-28800} ))
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
S() { timeout 900 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX "$@"; }
over() { [ "$(date +%s)" -ge $END ] && { echo "sendr5d: $(now) $1; nothing more sent"; exit 75; }; }
hosts() { ttp note "ROWS per-forward read, hosts: $(now) $1" > /dev/null 2>&1; echo "sendr5d: $(now) $1"; }
clear_read() {  # 0: the broker answered and lists no job of task 1916; 1: it lists one; 2: no answer
  local o; o=$(timeout 25 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX "tt-device-mcp status" 2> /dev/null) || return 2
  [ -n "$o" ] || return 2
  o=${o%%RECENT*}
  case $o in */t1916/*) return 1 ;; esac
  return 0
}
if [ ! -e tt-project/t1917/broker/$TAG.rec ]; then
  until timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX true 2> /dev/null; do over "the route to $BOX did not come back"; sleep 120; done
  echo "sendr5d: $(now) $BOX answers"
  H=$(sha256sum < $D | cut -c1-64); ok=0
  for i in 1 2 3 4 5; do
    timeout 300 ttp copy -- rsync -a $D $BOX:$Q/bin/drive1917e.py > /dev/null 2>&1 \
      && [ "$(S "nice -n 19 sha256sum < $Q/bin/drive1917e.py" < /dev/null | cut -c1-64)" = "$H" ] && { ok=1; break; }
    sleep 120
  done
  [ $ok = 1 ] || { hosts "the driver with the feed check did not reach $BOX in 5 tries: job $TAG is not sent. The next run of task 1917 stages it."; exit 4; }
  echo "sendr5d: $(now) driver staged, sha256 $H"
  while :; do
    if clear_read; then sleep 40; clear_read && break; fi
    over "task 1916's jobs still run or wait, or the broker does not answer"
    sleep 50
  done
  echo "sendr5d: $(now) two reads 40 s apart list no job of task 1916: sending $TAG"
  $K/send.sh run $BOX 1917 $TAG 570 "task 1917 ErosMax stream recipe (v1t), forward 1 fed the fp32 input, with the readback of the fed rows" -- \
    env T1917_MODEL=v1t T1917_FL_PROMPT=$Q/in/eros/prompt.txt T1917_FL_FIRST=$Q/in/eros/first.png T1917_FL_LAST=$Q/in/eros/last.png \
    bash $Q/bin/job1917e.sh v1t=fede eros 243 12.0; c=$?
  echo "sendr5d: $(now) $TAG ended, code $c"
else
  echo "sendr5d: $TAG already has its record; not sent again"; c=0
fi
for i in 1 2 3 4; do
  S "grep -a -h -E 'T1917 (ROW|FAILED|PASS)|^=== arm|^job1917e' $Q/out/$TAG/job.log 2> /dev/null | sed 's/^.*T1917 /T1917 /' | cut -c1-2400" > $P/$TAG-rows.txt 2> /dev/null
  [ -s $P/$TAG-rows.txt ] && break; sleep 120
done
[ $c = 0 ] || { hosts "device job $TAG on $BOX ended with code $c: no feed check from it yet (rows so far in $P/$TAG-rows.txt). The next run of task 1917 reads its log."; exit 6; }
O=$P/$TAG-forward1.txt
for i in 1 2 3 4; do
  S "cd $Q && nice -n 19 taskset -c 60-63 env OMP_NUM_THREADS=4 $PY -I bin/cmpfw1917.py --ref in/cpu-eros243 --dev out/$TAG/fede-v1t.pt --rows-per-frame 448 --cond-rows dev --k 0" > $O 2> $O.err \
    && grep -q '^NOTE ' $O && break
  sleep 120
done
V=$(grep -m1 "device video model output of forward" $O 2> /dev/null | grep -o '[-0-9.]*/[0-9.]*' | head -1)
A=$(grep -m1 "device sound model output of forward" $O 2> /dev/null | grep -o '[-0-9.]*/[0-9.]*' | head -1)
C=$(/usr/bin/python3 -I - $P/$TAG-rows.txt << 'EOF'
import json, sys
chk = None
for line in open(sys.argv[1], errors="replace"):
    if "T1917 ROW " not in line:
        continue
    try:
        row = json.loads(line.split("T1917 ROW ", 1)[1])
    except Exception:
        continue
    if row.get("kind") in ("pass", "pass-cut") and row.get("fed_check"):
        chk = row["fed_check"][0]
if not chk or "error" in chk:
    print("NONE " + (chk or {}).get("error", "no fed_check in the pass row"))
    sys.exit(0)
v, a = chk["video"], chk["sound"]
took = v["pcc"] >= 0.9999 and a["pcc"] >= 0.9999
bits = lambda x: "bit-equal, sha256 %s" % x["sha_held"] if x["equal"] else "not bit-equal: sha256 %s held, %s fp32 as bfloat16" % (x["sha_held"], x["sha_cpu"])
print(("TOOK " if took else "NOT ") + "video PCC %.6f / rel RMS %.4f over %d rows (%s); sound PCC %.6f / rel RMS %.4f over %d rows (%s)"
      % (v["pcc"], v["rel_rms"], v["rows"], bits(v), a["pcc"], a["rel_rms"], a["rows"], bits(a)))
EOF
)
case "$C" in
  TOOK*) T="the feed took: ${C#TOOK }. Model output of forward 1 against fp32 in this job: video ${V:-not read}, sound ${A:-not read} (r5b: 0.9938/0.112 and 0.9992/0.040)." ;;
  NOT*) T="THE FEED DID NOT TAKE: ${C#NOT }. Model output of forward 1 against fp32 in this job: video ${V:-not read}, sound ${A:-not read}. The row of r5b does not stand as a fed-in row until this is explained." ;;
  *) hosts "job $TAG ran, but its rows carry no feed check (${C#NONE }); rows in $P/$TAG-rows.txt. The next run of task 1917 reads its log."; exit 7 ;;
esac
X="ROWS per-forward read R5 feed check: ErosMax stream recipe, forward 1 of the small pass, job $TAG on $BOX (r5b again, with a readback). The input row of r5b (-0.0001/1.414) set the device's own start noise, recorded before the feed, beside the fp32 run's input (that CPU run has its own noise), so it read 0. The check: the rows the device held after the feed, read back, against the authors' fp32 input as bfloat16: $T"
X=${X:0:880}
echo "$X" > $P/note-$TAG.txt
ttp note "$X" > /dev/null 2>&1
ttp note --reply e507442db34a726d "$X [Authored by AI]" > $P/note-$TAG.id 2>&1
ttp obligation progress o942 "R5 feed check posted $(now): $P/note-$TAG.txt" > /dev/null 2>&1
echo "sendr5d: $(now) the feed check is posted (${#X} characters): $X"
exit 0
