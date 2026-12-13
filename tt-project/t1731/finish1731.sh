#!/bin/bash
# FastH3 task 1731, blx04 side, model-free end step of the yyz2-d35u02 set-up (lane1731.sh all runs it after the rows).
# Only when /home/smarton/fasth3/data/t1731/PROOF.txt has both BYTES_EQUAL_TIP and REPEAT_EQUAL (the proof clip rendered
# twice on the box, the two equal to each other and by bytes to the same clip's records of the lanes yyz2-d30u08 and
# yyz2-c21u08 at trees with ltx-rt commit a3bcb6465a02; tiptwin1731.sh writes those rows. blx04 job 343, the twin
# lane1731.sh compares with, is of a tree before that commit and differs):
#   1. USABLE and READY in the box's lane folder (ready1731.sh put: the evidence and the rules)
#   2. the box's line with its rules as comment lines in harness/bin/fasth3-lanes.txt (one commit of that path)
#   3. one `ttp note "ROWS yyz2-d35u02 usable: ..."` (tree, weights, the reference-route files, free space, 1-minute load,
#      proof seconds, lock, folder)
#   4. one line to Quad as the reply to its note f2de711c1d41031e (the coordinator's update of 22:09 PST 12-12)
# Before step 1, once and best-effort: the LightX2V reference adapter (1.4 G, public, no token) is fetched onto the box,
# while the lane is not yet READY and no device job of ours runs (box1731.sh ends with 75 if one does).
# Safe to run twice: each step has its marker in $D (REF_LINE, READY_PUT, LANES_DONE, ROWS_SENT, QUAD_TOLD). Otherwise it writes nothing.
# Exit 0 steps 1 to 3 done (step 4 is best-effort: no QUAD_TOLD marker means the reply is still owed);
# 4 the rows do not say equal (a model run judges them); 5, 6, 7: step 1, 2, 3 failed.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1731; BOX=yyz2-d35u02; T=/mnt/raid/smarton/fasth3-d35u02
H=$P/harness; TTP=$H/bin/ttp; LF=$H/bin/fasth3-lanes.txt; SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
cd /home/smarton/fasth3/tt-metal || exit 2
now() { TZ=America/Los_Angeles date '+%H:%M PST %m-%d'; }
if ! { grep -q '^BYTES_EQUAL_TIP' $D/PROOF.txt 2> /dev/null && grep -q '^REPEAT_EQUAL' $D/PROOF.txt; }; then
  echo "FINISH_NO: $D/PROOF.txt lacks BYTES_EQUAL_TIP or REPEAT_EQUAL: nothing written"; exit 4
fi
if [ ! -e $D/REF_LINE ]; then
  RF=minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
  if [ ! -e $D/READY_PUT ]; then
    timeout 280 $SSH -o ServerAliveInterval=30 $BOX $T/bin/box1731.sh get lightx2v-ref2v \
      https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/$RF \
      e470d3043fb3b8b4f8f77be39e3498071d18f09fd8658150eeb5bc6bb9a32d43 models/lightx2v-h3-turbo/$RF > $D/ref-get.out 2>&1
  fi
  if grep -qE '^GET_OK lightx2v-ref2v|^get lightx2v-ref2v: already done' $D/ref-get.out 2> /dev/null; then
    echo "on the box (models/lightx2v-h3-turbo/, fetched there with no token, sha256 equal to blx04's copy)" > $D/REF_LINE
  else
    echo "not on the box (one try failed, $D/ref-get.out); it is public on Hugging Face (lightx2v/Minimax-h3-Turbo) and can be fetched there with no token" > $D/REF_LINE
  fi
fi
if [ ! -e $D/READY_PUT ]; then
  $P/t1731/ready1731.sh put > $D/ready.out 2>&1
  grep -q '^READY_PUT' $D/ready.out || { echo "FINISH_NO: ready1731.sh put: $(tail -n 2 $D/ready.out | tr '\n' ' ' | cut -c1-300)"; exit 5; }
  now > $D/READY_PUT
fi
if ! grep -q "^$BOX $BOX $T\$" $LF; then
  T1731_SINCE="$(cat $D/READY_PUT)" python3 -I - $LF <<'PY' || { echo "FINISH_NO: the lanes file edit failed"; exit 6; }
import os, sys
p = sys.argv[1]; s = open(p).read(); anchor = "yyz2-c21u08 yyz2-c21u08 /mnt/raid/smarton/fasth3-c21u08\n"
assert s.count(anchor) == 1
block = """# yyz2-d35u02 (bh-glx-803-d35u02, Beanfield; a borrowed box, the owner's word of 20:45 PST 12-12, message id 5098; task 1731):
# READY %s (the proof clip rendered twice there: the two equal to each other and, by noise, latent, frames and sound
# hashes, to the same clip from the lanes yyz2-d30u08 and yyz2-c21u08 at trees with ltx-rt commit a3bcb6465a02;
# it differs from blx04 job 343, whose tree 14036f3c9c2f is from before ltx-rt commit a3bcb6465a02, which changed this clip's matmul pins). No broker on the
# box: a job is a direct run under the lock all projects share, from blx04 in the project root:
# `tt-project/t1731/gate1731.sh && ttp lock --timeout 600 yyz2-d35u02 -- ssh -o BatchMode=yes yyz2-d35u02
# /mnt/raid/smarton/fasth3-d35u02/bin/job1731.sh flash <tag> <budget s, 150..570> <label> <plan> [<file under tasks/>]`
# (exit 75 = busy or another project's process on the box, nothing opened: hand off waiting, no retry loop).
# Rules: one FastH3 device job at a time under that lock, its body at most 570 s; before each job read whether a Quad test
# holds or wants the box (gate1731.sh; gate1731.sh quad while it runs) and leave when one starts (job1731.sh stop <tag>,
# release the lock, wait for Quad's word); tree, venv, caches and results only under /mnt/raid/smarton/fasth3-d35u02,
# other projects' folders there neither touched nor read; no credential, key, token or login on the box; no sudo; no
# reset, power cycle or chip write by us (a failed device open, a hang or a killed job: stop, one urgent note to Quad,
# nothing more there until Quad's word); no change to TDP, clock, PCIe caps, Vmin or bricks; nothing done to the
# telemetry pod; no tree build and no render on its host, and no CPU step of ours there while a device job holds the
# lock; nothing over about 200 MB into blx04's copy queue; each job's seconds to bin/fasth3-box-hours, the box's
# 1-minute load beside every seconds row. The rules and what is on the box are in the lane's USABLE and READY.
yyz2-d35u02 yyz2-d35u02 /mnt/raid/smarton/fasth3-d35u02
""" % os.environ["T1731_SINCE"]
open(p + ".new1731", "w").write(s.replace(anchor, anchor + block))
os.rename(p + ".new1731", p)
PY
fi
if [ ! -e $D/LANES_DONE ]; then
  if [ -n "$(git -C $H status --porcelain -- bin/fasth3-lanes.txt)" ]; then
    git -C $H commit -q -m "FastH3 lanes: yyz2-d35u02 is a lane (proof clip twice, repeat-equal and byte-equal to the same clip from the lanes yyz2-d30u08 and yyz2-c21u08; task 1731, order o674)

Co-Authored-By: Claude <noreply@anthropic.com>" -- bin/fasth3-lanes.txt || { echo "FINISH_NO: the commit of bin/fasth3-lanes.txt failed"; exit 6; }
  fi
  git -C $H log -n 1 --format=%h -- bin/fasth3-lanes.txt > $D/LANES_DONE
fi
if [ ! -e $D/ROWS_SENT ]; then
  F=$($SSH $BOX "df -h --output=avail $T | tail -n 1 | tr -d ' '; cut -d' ' -f1 /proc/loadavg; ls /dev/tenstorrent | grep -c '^[0-9]'" 2> /dev/null | tr '\n' ' ')
  set -- $F
  S=$(python3 -I - $D/out/flashon-d35p/flashon-d35p-ex4s-n243-f6-e-s44.json $D/out/flashon-d35q/flashon-d35q-ex4s-n243-f6-e-s44.json <<'PY'
import json, sys
print(" and ".join("%.1f s" % float(json.load(open(p)).get("call_s") or 0) for p in sys.argv[1:]))
PY
)
  MSG="ROWS yyz2-d35u02 usable: a FastH3 device lane since $(cat $D/READY_PUT) (task #1731, order o674). Lock name: yyz2-d35u02 (one lock shared by all projects). Folder: $T. Proof: Flash 10 s 1344x768 first+last, seed 44, 6 forwards, rendered twice on the box (${S:-seconds in PROOF.txt} for the render call), the two renders equal to each other. Twin: the same request from the same noise on the lanes yyz2-d30u08 (tree a3bcb6465a02) and yyz2-c21u08 (tree 4b4bad81c4ce), with noise, latent, frames and sound hashes all equal. The clip differs from blx04 job 343 (tree 14036f3c9c2f), the twin the earlier set-ups used: ltx-rt commit a3bcb6465a02 (the BALANCED all-gather matmul pins of this request) landed after that job and changes its bytes, and blx04 has no record of the clip at a later tree. Tree: ltx-rt a03c58046a92 with its build 7521c0d87053 and venv. Weights on the box, each sha256 equal to blx04's copy: base H3 with its transformer, HyperFlow Flash (first+last), LightX2V 4-step v1.3, HyperFlow 8-step, ErosMax v1t with its upscaler, Mystic. Reference-route files: the LightX2V ref2va adapter (minimax_h3_ref2v_turbo_4step_v1.0, 1.4 G) is $(cat $D/REF_LINE); the ErosMax -r2v route as served loads the same v1t file (the serving project's note 2f3c8ab9b03d4728), which is on the box, while the card's own ref2va file (10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix, 40 G) is not on the box and can be fetched there with no token (public, TenStrip/10Eros-Max); the merged ErosMax+Mystic file (v1tm, 40 G) is not on the box and cannot be fetched (a built file on no public source, too large for blx04's copy queue): v1t and Mystic, which it is built from, are both there, so it would be built there as a CPU step. Also not there: HyperFlow Flash's reference weights (ref2va_bf16). Warm caches: Flash 10 s 1344x768 only, another model's first job builds its own (tasks file build.env, sends of at most 570 s). Free space ${1:-?} on /mnt/raid, 1-minute host load ${2:-?}, ${3:-?} chips. How to send a job and the box rules: the comment lines above the box's row in tt-project/harness/bin/fasth3-lanes.txt (commit $(cat $D/LANES_DONE)) and $T/USABLE; rows in $D/PROOF.txt. Quad's tests go first there: gate1731.sh before each job, and we leave when a Quad test starts."
  $TTP note "$MSG" > $D/rows-note.out 2>&1 || { echo "FINISH_NO: the ROWS note was not taken: $(tail -n 2 $D/rows-note.out | tr '\n' ' ' | cut -c1-300)"; exit 7; }
  now > $D/ROWS_SENT
fi
QT="reply to Quad still owed ($D/quad-reply.out)"
if [ ! -e $D/QUAD_TOLD ]; then
  if $TTP note --reply f2de711c1d41031e "FastH3 task #1731: the proof clip on yyz2-d35u02 came out the same both times and equals by bytes the same clip from yyz2-d30u08 and yyz2-c21u08. The box is now a FastH3 lane: one device job at a time under ttp lock yyz2-d35u02, no reset by us, and we leave when a test of yours starts. [Authored by AI]" > $D/quad-reply.out 2>&1; then
    now > $D/QUAD_TOLD
  fi
fi
[ -e $D/QUAD_TOLD ] && QT="Quad told $(cat $D/QUAD_TOLD)"
$TTP progress report result --key d35u02-proof "yyz2-d35u02 proof clip twice, repeat-equal and byte-equal to the lanes' records of the tip's pins; USABLE, lanes row and ROWS note written" > /dev/null 2>&1
echo "FINISH_OK: USABLE and READY put $(cat $D/READY_PUT), lanes row at harness commit $(cat $D/LANES_DONE), ROWS note sent $(cat $D/ROWS_SENT), $QT; LightX2V reference adapter: $(cut -c1-40 $D/REF_LINE)"
