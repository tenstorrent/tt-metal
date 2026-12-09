#!/bin/bash
# t1598, blx04 side: after a job on f202. CPU and disk only; reads the box under the shared lock.
# Usage: collect1598.sh rows [<label>]    our last job's state, who has the box, the records copied to blx04, and the
#                                          proof clip beside its blx04 twin (CMP, two ROW lines, BYTES_EQUAL or BYTES_DIFFER)
#        collect1598.sh ready              only after BYTES_EQUAL: the READY text from READY.tmpl, written on the box
#                                          and to $D/READY; prints the ROWS and READY lines for `ttp note`
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; TTP=$P/harness/bin/ttp
. $P/t1598/lane1598.env
D=/home/smarton/fasth3/data/t1598; SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
[ -n "$T" ] || { echo "collect1598: T is empty in lane1598.env"; exit 75; }
case ${1:?rows or ready} in
rows)
  LABEL=${2:-flashon-f202}; case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 2 ;; esac
  mkdir -p $D/out/$LABEL
  $TTP lock --shared $BOX -- $SSH $BOX $T/bin/gate1598.sh status > $D/status.last 2>&1; cut -c1-300 $D/status.last | head -n 8
  $TTP lock --shared $BOX -- nice -n 19 rsync -a --include='*.json' --include='*.jsonl' --exclude='*' \
    --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" $BOX:$T/out/$LABEL/ $D/out/$LABEL/ || { echo "COLLECT_NO: the records could not be copied"; exit 3; }
  R=$D/out/$LABEL/$LABEL-ex4s-n243-f6-e-s44.json
  [ -s $R ] || { echo "COLLECT_NO: no record of the proof clip yet ($R)"; exit 3; }
  python3 -I $P/t1598/cmp1598.py $R > $D/CMP.new || { echo "COLLECT_NO: no compare rows"; exit 6; }
  mv $D/CMP.new $D/CMP.txt; cat $D/CMP.txt
  ;;
ready)
  tail -n 1 $D/CMP.txt 2> /dev/null | grep -q '^BYTES_EQUAL' || { echo "READY_NO: $(tail -n 1 $D/CMP.txt 2> /dev/null | cut -c1-200)"; exit 5; }
  python3 -I - $D/CMP.txt "$(TZ=America/Toronto date '+%Y-%m-%d %H:%M EST')" $P/t1598/READY.tmpl "$T" > $D/READY.new 3> $D/ROWS.note <<'PY' || { echo "READY_NO: the text could not be made"; exit 6; }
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
    return ("encoder %s s, start-picture encode %s s, denoise %s s (%s forwards of %s s + %s s set-up), audio %s s, VAE decode %s s, "
            "the call %s s (%s s between the stages), at a 1-minute host load of %s"
            % (r["encoder_s"], r["vae_encode_s"], r["denoise_s"], r["forwards"], r["forward_s"], r["setup_s"], r["audio_s"],
               r["vae_s"], r["call_s"], r["residue_s"], r["load1"]))
p = ("Flash 10 s 1344x768 first + last, hedgehog ex4, seed 44, 6 forwards, job %s on tree %s: noise, latent (sha256 %s), "
     "frames (%s) and audio all equal, byte for byte, to blx04's clip of the same commit, request and seed (blx04 job %s). "
     "Warm seconds, each box's own (seconds across boxes are relative): f202 %s; blx04 %s (taken while blx04 was loaded)."
     % (box["job"], box["tree"], cmp_["box_latent"], cmp_["box_frames"], twin["job"], secs(box), secs(twin)))
sys.stdout.write(open(sys.argv[3]).read().replace("@WHEN@", sys.argv[2]).replace("@PROOF@", p).replace("@T@", sys.argv[4]))
os.write(3, ("ROWS: proof clip on f202 against blx04 job 366 (ltx-rt ba296b215de6, Flash 10 s 1344x768 first + last, seed 44): "
             "bytes equal (noise, latent, frames, audio). f202: %s. blx04: %s." % (secs(box), secs(twin))).encode())
PY
  mv $D/READY.new $D/READY
  $TTP lock $BOX -- sh -c "scp -q -o BatchMode=yes -o ConnectTimeout=15 $D/READY $BOX:$T/READY.new && $SSH $BOX 'mv $T/READY.new $T/READY && sha256sum $T/READY | cut -c1-16'" \
    || { echo "READY_NO: the file did not reach the box"; exit 7; }
  echo "READY_OK $T/READY $(sha256sum $D/READY | cut -c1-16)"
  echo "then: ttp note \"\$(cat $D/ROWS.note)\"; ttp note \"READY: f202 $T/READY bytes equal\""
  ;;
*) echo "rows or ready"; exit 2 ;;
esac
