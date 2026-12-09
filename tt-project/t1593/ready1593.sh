#!/bin/bash
# t1593 follower, blx04 side: waits for the chain's end. When the proof clip's bytes equal the blx04 twin's it posts
# the ROWS line, writes the READY file on the box (and $D/READY here) and posts the READY line; anything else exits
# non-zero for a worker. CPU and disk only: opens no device, takes no lock.
# Usage: ttp detach ready1593 --idle-ok "waits on the chain" -- tt-project/t1593/ready1593.sh <the chain's rc file>
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08
D=/home/smarton/fasth3/data/t1593; RC=${1:?the rc file of the chain}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
for _ in $(seq 480); do [ -e $RC ] && break; sleep 30; done   # 4 h at most
[ -e $RC ] || { echo "READY_NO: the chain has not ended after 4 h"; exit 3; }
[ "$(cat $RC)" = 0 ] || { echo "READY_NO: the chain ended rc=$(cat $RC)"; exit 4; }
tail -n 1 $D/ROWS.txt | grep -q '^BYTES_EQUAL ' || { echo "READY_NO: $(tail -n 1 $D/ROWS.txt | cut -c1-200)"; exit 5; }
python3 -I $P/t1593/cmp1593.py $D/out/flashon-c21/flashon-c21-ex4s-n243-f6-e-s44.json > $D/CMP.txt || { echo "READY_NO: no compare rows"; exit 6; }
MORE=$($SSH $BOX "cd $T && ls DONE-transformer DONE-adapters 2> /dev/null | tr '\n' ' '") || MORE=unread
python3 -I - $D/CMP.txt "$(TZ=America/Toronto date '+%Y-%m-%d %H:%M EST')" $P/t1593/READY.tmpl "$MORE" > $D/READY.new 3> $D/ROWS.note <<'PY' || { echo "READY_NO: the text could not be made"; exit 6; }
import json, os, sys
cmp_, rows = None, []
for l in open(sys.argv[1]):
    if l.startswith("CMP "):
        cmp_ = json.loads(l[4:])
    elif l.startswith("ROW "):
        rows.append(json.loads(l[4:]))
box, twin = rows
assert cmp_ and all(cmp_["equal"].values()), cmp_
def secs(r):
    return ("encoder %s s, denoise %s s (%s s a forward), VAE decode %s s, the call %s s, at a 1-minute host load of %s"
            % (r["encoder_s"], r["denoise_s"], r["forward_s"], r["vae_s"], r["call_s"], r["load1"]))
again = ""
if box["load1"] is None or box["load1"] > 16:
    again = " This box's load was over 16 (or unread): its seconds row is to be taken again."
p = ("Flash 10 s 1344x768 first + last, hedgehog ex4, seed 44, 6 forwards, job %s on tree %s: noise, latent (sha256 %s), "
     "frames (%s) and audio all equal, byte for byte, to blx04's clip of the same commit, request and seed (blx04 job %s). "
     "Warm seconds, each box's own (seconds across boxes are relative): yyz2-c21u08 %s; blx04 %s (taken while blx04 was "
     "loaded).%s"
     % (box["job"], box["tree"], cmp_["box_latent"], cmp_["box_frames"], twin["job"], secs(box), secs(twin), again))
have = sys.argv[4].split()
m = []
for mark, what in (("DONE-transformer", "the base H3 transformer (62 G, public Hugging Face)"),
                   ("DONE-adapters", "the LightX2V and HyperFlow 8-step adapters (models/lightx2v-h3-turbo, 4 G, copied from blx04)")):
    m.append("%s: %s" % (what, "in and equal" if mark in have else "not yet in, only once %s exists in the folder" % mark))
sys.stdout.write(open(sys.argv[3]).read().replace("@WHEN@", sys.argv[2]).replace("@PROOF@", p).replace("@MORE@", "; ".join(m) + "."))
os.write(3, ("ROWS: proof clip on yyz2-c21u08 against blx04 job 366 (ltx-rt ba296b215de6, Flash 10 s 1344x768 first + last, "
             "seed 44): bytes equal (noise, latent, frames, audio). yyz2-c21u08: %s. blx04: %s.%s"
             % (secs(box), secs(twin), again)).encode())
PY
mv $D/READY.new $D/READY
$P/harness/bin/ttp note "$(cat $D/ROWS.note)" > /dev/null 2>&1 || echo "the ROWS note was not posted: post it from $D/ROWS.note"
scp -q -o BatchMode=yes -o ConnectTimeout=15 $D/READY $BOX:$T/READY.new && $SSH $BOX "mv $T/READY.new $T/READY && sha256sum $T/READY | cut -c1-16" || { echo "READY_NO: the file did not reach the box"; exit 7; }
$P/harness/bin/ttp note "$(cat $D/READY)" > /dev/null 2>&1 || echo "the READY note was not posted: post it from $D/READY"
$P/harness/bin/ttp progress report result --key c21-ready "READY file written on yyz2-c21u08: the proof clip's bytes equal blx04's" > /dev/null 2>&1 || true
echo "READY_OK $(sha256sum $D/READY | cut -c1-16)"
