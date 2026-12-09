#!/bin/bash
# t1588 follower, blx04 side: waits for the chain's end. When the proof clip's bytes equal the blx04 twin's it writes
# the READY file on the box (and $D/READY here) and posts the READY line; anything else exits non-zero for a worker.
# Usage: ttp detach ready1588 --idle-ok "waits on the chain" -- tt-project/t1588/ready1588.sh <the chain's rc file>
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
D=/home/smarton/fasth3/data/t1588; RC=${1:?the rc file of the chain}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
for _ in $(seq 480); do [ -e $RC ] && break; sleep 30; done   # 4 h at most
[ -e $RC ] || { echo "READY_NO: the chain has not ended after 4 h"; exit 3; }
[ "$(cat $RC)" = 0 ] || { echo "READY_NO: the chain ended rc=$(cat $RC)"; exit 4; }
tail -n 1 $D/ROWS.txt | grep -q '^BYTES_EQUAL ' || { echo "READY_NO: $(tail -n 1 $D/ROWS.txt | cut -c1-200)"; exit 5; }
python3 - $D/ROWS.txt "$(TZ=America/Toronto date '+%Y-%m-%d %H:%M EST')" $D/out/flashon-d30/flashon-d30-ex4s-n243-f6-e-s44.json $P/t1588/READY.tmpl > $D/READY.new <<'PY' || { echo "READY_NO: the text could not be made"; exit 6; }
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
twin, proof = rows[0], rows[1]
load = (json.load(open(sys.argv[3])).get("host") or {}).get("load1")
if load is None or load > 16:  # a seconds row needs the 1-minute host load beside it, 16 at most
    secs = "No seconds row from this clip: the 1-minute host load was %s (over 16 or unread), the row is to be taken again." % load
else:
    secs = ("The call took %s s here at a 1-minute host load of %.1f (this box's own row, never set beside blx04's)."
            % (proof["call_s"], load))
p = ("Flash 10 s 1344x768 first + last, seed 44, 6 forwards, job %s on tree %s: latent sha256 %s, frames sha256 %s, "
     "audio sha256 %s, noise equal: all equal to blx04's clip of the same request and seed (blx04 job %s, tree %s; "
     "blx04 has the same bytes on trees f2edeb8e48a6, 4c8f8bd1563f and f56c19aae289, none on ba296b215de6 itself). "
     "%s"
     % (proof["job"], proof["tree"], proof["latent_sha256"], proof["frames_sha256"], proof["audio_sha256"],
        twin["job"], twin["tree"], secs))
assert all(proof["equal_to_twin"].values()), proof["equal_to_twin"]
sys.stdout.write(open(sys.argv[4]).read().replace("@WHEN@", sys.argv[2]).replace("@PROOF@", p))
PY
mv $D/READY.new $D/READY
scp -q -o BatchMode=yes -o ConnectTimeout=15 $D/READY $BOX:$T/READY.new && $SSH $BOX "mv $T/READY.new $T/READY && sha256sum $T/READY | cut -c1-16" || { echo "READY_NO: the file did not reach the box"; exit 7; }
$P/harness/bin/ttp note "$(cat $D/READY)" > /dev/null 2>&1 || echo "the READY note was not posted: post it from $D/READY"
$P/harness/bin/ttp progress report result --key d30-ready "READY file written on yyz2-d30u08: the proof clip's bytes equal blx04's" > /dev/null 2>&1 || true
echo "READY_OK $(sha256sum $D/READY | cut -c1-16)"
