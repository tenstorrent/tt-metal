#!/bin/bash
# FastH3 task 1528: own copy of tt-project/t1467/fetchflash1467.sh at fasth3-opt e586be182c02 for the yyz2-d26u02 picture lane: on the box it
# works on CPUs 42-45 (off the push checks' 4,5,36-41) and its default OUT_DIR is /home/smarton/fasth3/data/t1528/fetch.
# FastH3 task 1467: one HyperFlow Flash clip of the broker lane (tasks/t1467/flash.sh, output out/flash/LABEL) from
# a lane box back to blx04: its record (a few kB) and the load records, and with `pick` also frames 0, 8, 24, 120, 240
# (about 4 MB; 10 s 1344x768 clips only, task 1452's cmp1452.py as staged in bin/). Never the yuv (376 MB: the link
# carries about 0.5 MB/s and slows logins to every Beanfield box; one copy at a time). On the box it is CPU only
# (nice 19, off the cores of other work, under our own job lock there). It opens no device.
#   BOX1467=yyz2-d26u02 ttp lock --shared yyz2-d26u02 -- bash tt-project/t1528/fetchflash1528.sh LABEL TOKEN [OUT_DIR] [pick]
#   e.g. ... fetchflash1528.sh bdev1 ex4s-n243-f6-e-s44
# It prints the record's hashes beside the blx04 twin's (TWIN1467, default task 1474's flashd1 clip, blx04 job 756, the port line of ddc859a8060c) and a line
# `TWIN same` or `TWIN differs: <fields>`; OUT_DIR/LABEL-TOKEN.json is the record (OUT_DIR default
# /home/smarton/fasth3/data/t1528/fetch). Rows for a clip that differs:
#   tt-project/harness/bin/fasth3-cpu python -I tt-project/t1452/cmp1452.py rows TWIN.npz OUT_DIR/LABEL-TOKEN.npz PAIR.jpg
# Exit 0 fetched, 2 bad arguments, 5 a step failed 3 times.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
P=tt-project/harness/bin; BOX=${BOX1467:-yyz2-d26u02}; T=/mnt/raid/smarton/fasth3-dev1452
LABEL=${1:?label, e.g. bdev1}; TOK=${2:?plan token, e.g. ex4s-n243-f6-e-s44}; D=${3:-/home/smarton/fasth3/data/t1528/fetch}; PICK=${4:-}
case $BOX in yyz2-d26u02) FC=42-45 ;; yyz2-d35u08) FC=16-19 ;; *) echo "BOX1467: yyz2-d26u02 or yyz2-d35u08"; exit 2 ;; esac
case $LABEL in ''|*[!a-z0-9]*) echo "label: a-z and 0-9"; exit 2 ;; esac
case $TOK in ''|*[!A-Za-z0-9-]*) echo "token: letters, digits and -"; exit 2 ;; esac
case $D in /home/smarton/fasth3/data/*) ;; *) echo "OUT_DIR: a folder under /home/smarton/fasth3/data"; exit 2 ;; esac
case $D in *..*) echo "OUT_DIR: no .."; exit 2 ;; esac
N=$LABEL-$TOK; R=$T/out/flash/$LABEL
TWIN=${TWIN1467:-/home/smarton/fasth3/data/t1474/out/flashd1/flashd1-ex4s-n243-f6-e-s44.json}
mkdir -p "$D"
rsh() { timeout "$1" $P/ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX "$2" < /dev/null; }
three() {  # a step, up to 3 tries 20 s apart; no call in the minutes of tt-buddy's reach check (ending in 7, 8, 9)
  local i
  for i in 1 2 3; do
    while case $(date +%M) in ?7|?8|?9) true ;; *) false ;; esac; do sleep 15; done
    "$@" && return 0; echo "try $i failed: $1"; sleep 20
  done
  return 1
}
get() { rsh 120 "cat $1" > "$2.part" && [ -s "$2.part" ] && mv "$2.part" "$2"; }
three get $R/$N.json "$D/$N.json" || exit 5
three get $R/setup.jsonl "$D/$LABEL-setup.jsonl" || echo "no setup.jsonl fetched"
if [ "$PICK" = pick ]; then
  pick() { rsh 280 "flock -n $T/job.lock nice -n 19 taskset -c $FC $T/venv/bin/python -I $T/bin/cmp1452.py pick $R/frames/$N.yuv $T/out/pick-$N.npz && ls -la $T/out/pick-$N.npz | cut -c1-110"; }
  three pick || exit 5
  three get $T/out/pick-$N.npz "$D/$N.npz" || exit 5
fi
python3 -I - "$D/$N.json" "$TWIN" <<'PY'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
diff = []
for k in ("noise_sha256", "latent_sha256", "frames_sha256"):
    same = a.get(k) == b.get(k) and a.get(k) is not None
    print("%s %s: box %s | blx04 %s" % ("same   " if same else "DIFFERS", k, str(a.get(k))[:90], str(b.get(k))[:90]))
    if not same:
        diff.append(k)
print("box record: seed %s, forwards %s, job %s, tree %s" % (a.get("seed"), a.get("forwards"), a.get("job"), str(a.get("sha") or a.get("tree"))[:12]))
print("TWIN same (noise, latent and frames sha256 equal blx04's)" if not diff else "TWIN differs: " + ", ".join(diff))
PY
echo "fetchflash1528 done $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')"
