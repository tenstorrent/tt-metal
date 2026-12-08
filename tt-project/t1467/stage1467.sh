#!/bin/bash
# FastH3 task 1467, blx04 side: staging on yyz2-d35u08 for the HyperFlow Flash timing order (message id 3970; the
# coordinator's update of 18:35 PST 12-07). Host CPU only on both sides; from tt-project/t1452/stage1452e.sh.
# The box is touched only while Quad's row for it reads free, and each call there ends before the row's "until" time.
#   stage1467.sh free                 read only: the seconds Quad's row gives a call now (0 = not free)
#   stage1467.sh send                 rsync /home/smarton/fasth3/data/t1467/stage (bin, in, ship) to the box, at most
#                                     280 s a call; a rerun goes on where the last one stopped
#   stage1467.sh drive STEP [ARG]     call setup1467.sh STEP on the box in pieces of at most 270 s until it says done;
#                                     waits (2 min a look) while the row does not read free. Exit 0 done, 1 failed,
#                                     7 the end time (STAGE1467_END, epoch; default 4 h from the start) came first
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; A=yyz2-d35u08
S=/home/smarton/fasth3/data/t1467/stage; T=/mnt/raid/smarton/fasth3-dev1452
Q=/home/smarton/quad/results/yyz2-803/box-status.tsv
SSH="$P/harness/bin/ssh -o BatchMode=yes -o ConnectTimeout=15"
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
free_s() {  # seconds a call may take now: 0 unless the row reads free, is under 25 min old and leaves 60 s or more
  python3 -I - "$Q" << 'PY'
import sys, datetime, zoneinfo
tz = zoneinfo.ZoneInfo("America/Los_Angeles"); now = datetime.datetime.now(tz)
def when(s):
    try:
        t = datetime.datetime.strptime(s.strip(), "%H:%M PST %m-%d").replace(year=now.year, tzinfo=tz)
    except ValueError:
        return None
    return t
out = 0
try:
    for line in open(sys.argv[1]):
        c = line.rstrip("\n").split("\t")
        if c[0] != "d35u08" or len(c) < 7:
            continue
        seen = when(c[6])
        if c[1] == "free" and c[5].startswith("yes") and seen and (now - seen).total_seconds() < 1500:
            out = 270
            until = when(c[4]) if c[4].strip() else None
            if until:
                out = min(out, int((until - now).total_seconds()) - 150)
            if c[4].strip() and not until:
                out = 0
        break
except OSError:
    out = 0
print(out if out >= 60 else 0)
PY
}
cd $R || exit 1
case ${1:?free, send or drive} in
free) free_s ;;
send)
  s=$(free_s); [ "$s" -ge 60 ] || { echo "send: Quad's row does not read free for $A now"; exit 75; }
  (cd $S && find . -type f ! -name MANIFEST1467.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST1467.sha256)
  $P/harness/bin/ttp lock --shared $A -- timeout $s rsync -a --partial -e "$SSH" $S/ $A:$T/ < /dev/null ;;
drive)
  STEP=${2:?step}; ARG=${3:-}; END=${STAGE1467_END:-$(($(date +%s) + 14400))}; fails=0; calls=0
  case $STEP in flash|srca|port) ;; *) echo "flash, srca or port"; exit 2 ;; esac
  while [ "$(date +%s)" -lt "$END" ] && [ $calls -lt 120 ]; do
    s=$(free_s)
    if [ "$s" -lt 60 ]; then echo "drive $STEP $(now): Quad's row does not read free; next look in 2 min"; sleep 120; continue; fi
    calls=$((calls + 1)); rc=0
    $P/harness/bin/ttp lock --shared $A -- timeout -k 10 $((s + 25)) $SSH $A "bash $T/bin/setup1467.sh $STEP $s $ARG" < /dev/null 2>&1 | tail -n 6 | cut -c1-300
    rc=${PIPESTATUS[0]}
    echo "drive $STEP $(now): call $calls of $s s, rc $rc"
    case $rc in
      0) echo "drive $STEP: DONE"; exit 0 ;;
      7) ;;
      75|124|255) sleep 60 ;;
      *) fails=$((fails + 1)); [ $fails -lt 3 ] || { echo "drive $STEP: FAILED 3 times"; exit 1; }; sleep 30 ;;
    esac
  done
  echo "drive $STEP: the end time or 120 calls came first"; exit 7 ;;
*) echo "free, send or drive"; exit 2 ;;
esac
