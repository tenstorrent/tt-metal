#!/bin/bash
# task 1917, run 7644: the patient form of watchfw1917.sh, for a route to the yyz2 boxes that opens only for minutes
# at a time (down since about 00:45 PST 12-15; the 120 s polls and the 5 / 8 / 6 tries of watchfw1917.sh missed the
# windows of 02:01 and 03:41 PST). It reads and copies only: no device use, nothing started on the run's box.
# For each forward K0..3 of a half-precision CPU run it
#   1. asks the run's box every POLL_S seconds (30) for forwardNN.pt,
#   2. pulls it to the project host: rsync keeps a cut copy in $L/.part and goes on from it at the next window; the
#      file gets its name only when whole, and its sha256 must equal the box's (read once, kept in $L/.sum-<file>);
#      for forward 4 the final latent comes first (the smaller file),
#   3. reads half precision against fp32 on the project host (both runs' files are here; fasth3-cpu: one process, 4
#      threads, nice 19) and posts that row to the coordinator and to ltx-rt-mac,
#   4. copies the file to yyz2-d30u08, reads the three-way row there (the device's pass file is only on that box) and
#      posts it, as watchfw1917.sh did.
# Every step is tried until it passes or the watch is over (WAIT_S, then code 75). A forward whose note file exists is skipped.
# watchfw1917b.sh <r3|twin> <first forward to wait for, 0-3>
# Run detached: ttp detach t1917-fw3-<series> --step none --idle-ok "waits on the route and the CPU run" -- bash tt-project/t1917/watchfw1917b.sh <series> <K0>
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
SER=${1:?series}; K0=${2:?first forward}
BOX=yyz2-d30u08; Q=/mnt/raid/smarton/fasth3-d30u08/t1917; PY=/mnt/raid/smarton/fasth3-d30u08/venv/bin/python
P=/home/smarton/fasth3/private/t1917; D=/home/smarton/fasth3/data/t1917
LPY=/home/smarton/fasth3/tt-metal/python_env/bin/python
FED=(0.8478/0.553 0.9973/0.074 0.9993/0.036 0.9997/0.025)
case $SER in
  r3) SH=yyz2-c21u08; SD=/mnt/raid/smarton/fasth3-c21u08/cpu1917/ref-lxr-fl-s44-bf16; L=$D/r3; BD=in/cpu-bf16
      LR=/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44; DEV=(0.8478/0.553 0.8703/0.510 0.8775/0.494 0.8782/0.493); DJ=j2a
      CMP="--ref in/cpu --half in/cpu-bf16 --dev out/j2a/first-ref2v.pt"; TAG=R3
      HEAD="lxr-fl, 243 frames: the authors' code with the transformer in bfloat16 (yyz2-c21u08) against their fp32 run, each on its own input (free-running), and the device's free pass (job j2a, ref2v v1.0)."
      SHORT="lxr-fl, 243 frames: the authors' code with the transformer in bfloat16 (yyz2-c21u08) against their fp32 run, each on its own input (free-running)." ;;
  twin) SH=yyz2-c31u02; SD=/mnt/raid/smarton/fasth3-t1917/cpu1917/ref-fl107-s42-bf16; L=$D/r4h; BD=in/r4cmp-bf16
      LR=$D/r4; DEV=(0.9954/0.096 0.9933/0.116 0.9921/0.125 0.9897/0.143); DJ=r4a
      CMP="--ref in/r4cmp --half in/r4cmp-bf16 --dev out/r4a/free-fl2v.pt --cond-rows dev"; TAG="R4 half-precision bar"
      HEAD="plain LightX2V first + last, 107 frames, seed 42: the authors' code with the transformer in bfloat16 (yyz2-c31u02) against their fp32 run, each on its own input, and the device's free pass (job r4a)."
      SHORT="plain LightX2V first + last, 107 frames, seed 42: the authors' code with the transformer in bfloat16 (yyz2-c31u02) against their fp32 run, each on its own input (free-running)." ;;
  *) echo "watchfw: unknown series $SER"; exit 2 ;;
esac
END=$(( $(date +%s) + ${WAIT_S:-33600} )); POLL=${POLL_S:-30}
S="ssh -o BatchMode=yes -o ConnectTimeout=12"; E=$P/watchfw3-$SER.err
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
mkdir -p $L $P
patient() {  # patient WHAT command...: the command until it passes; code 75 once the watch is over
  local w=$1; shift
  until "$@"; do
    [ "$(date +%s)" -ge "$END" ] && { echo "watchfw $SER: $(now) the watch is over in: $w"; exit 75; }
    sleep $POLL
  done
}
pull() {  # pull FILE: the run's box -> the project host, sha256 equal to the box's
  local f=$1 a b
  b=$(cat "$L/.sum-$f" 2> /dev/null)
  if [ ${#b} != 64 ]; then
    b=$(timeout 300 $S $SH "nice -n 19 sha256sum < $SD/$f" 2> /dev/null | cut -c1-64)
    [ ${#b} = 64 ] || return 1
    echo "$b" > "$L/.sum-$f"
  fi
  if [ -s "$L/$f" ]; then a=$(sha256sum < "$L/$f" | cut -c1-64); [ "$a" = "$b" ] && return 0; fi
  timeout 20 $S $SH true 2> /dev/null || return 1
  timeout 900 ttp copy -- rsync -a --partial-dir=.part --timeout=60 "$SH:$SD/$f" "$L/$f" > $E 2>&1 || return 1
  a=$(sha256sum < "$L/$f" | cut -c1-64)
  [ "$a" = "$b" ] && return 0
  rm -f "$L/.sum-$f"; return 1  # the file changed on the box after its sum was read: read the sum again
}
push() {  # push FILE: the project host -> yyz2-d30u08 (its sha256 is read in the compare's call)
  timeout 20 $S $BOX true 2> /dev/null || return 1
  timeout 900 ttp copy -- rsync -a --partial-dir=.part --timeout=60 "$L/$1" "$BOX:$Q/$BD/$1" > $E 2>&1
}
post() {  # post NAME TEXT: one row to the coordinator and to ltx-rt-mac
  local t=$2
  [ ${#t} -le 870 ] || t=$(echo "$t" | cut -c1-860)
  echo "$t" > $P/$1.txt
  ttp note "$t" > /dev/null 2>&1
  ttp note --reply e507442db34a726d "$t [Authored by AI]" > $P/$1.id 2>&1
}
for k in $(seq $K0 3); do
  f=forward0$k.pt; K=$((k + 1))
  [ -s $P/note-fw-$SER-forward$K.txt ] && continue
  until timeout 40 $S $SH "test -s $SD/$f" 2> /dev/null || [ -s $L/$f ]; do
    [ "$(date +%s)" -ge "$END" ] && { echo "watchfw $SER: $(now) the watch is over: no $f"; exit 75; }
    sleep $POLL
  done
  echo "watchfw $SER: $(now) $f exists on $SH"
  if [ $k = 3 ]; then
    patient "the pull of the final latent" pull final-latent-video.pt
    echo "watchfw $SER: $(now) final-latent-video.pt is on the project host ($(stat -c %s $L/final-latent-video.pt) bytes, sha256 equal)"
  fi
  patient "the pull of $f" pull $f
  echo "watchfw $SER: $(now) $f is on the project host ($L, $(stat -c %s $L/$f) bytes, sha256 equal)"
  if [ ! -s $P/note-fw-$SER-forward$K-local.txt ]; then  # half precision against fp32, read here: it needs no route
    FL=$P/fw-$SER-forward$K-local.txt
    if timeout 900 tt-project/harness/bin/fasth3-cpu $LPY -I tt-project/t1917/cmpfw1917.py --ref $LR --half $L --k $k > $FL 2> $FL.err && grep -q '^NOTE ' $FL; then
      N=$(grep -m1 '^NOTE ' $FL | sed 's/^NOTE //')
      post note-fw-$SER-forward$K-local "ROWS per-forward read $TAG (forward $K), half precision against fp32: $SHORT PCC/rel RMS over the clip; spans are latent frames (first, early, middle, late, last). $N The device's free pass at this forward against fp32 (job $DJ): ${DEV[$k]}. Read on the project host; device against half follows when yyz2-d30u08 answers."
      ttp obligation progress o942 "$TAG forward $K, half against fp32, posted $(now): $(echo "$N" | cut -c1-200); file $FL" > /dev/null 2>&1
      echo "watchfw $SER: $(now) forward $K half-against-fp32 row posted"
    else
      echo "watchfw $SER: $(now) the compare on the project host gave no row for forward $K ($FL.err: $(tail -n 1 $FL.err 2> /dev/null | cut -c1-200))"
    fi
  fi
  [ $k = 3 ] && patient "the copy of the final latent to $BOX" push final-latent-video.pt
  patient "the copy of $f to $BOX" push $f
  F=$P/fw-$SER-forward$K.txt; a=$(sha256sum < $L/$f | cut -c1-64)
  cmp() { timeout 900 $S $BOX "cd $Q && [ \"\$(sha256sum < $BD/$f | cut -c1-64)\" = $a ] && nice -n 19 taskset -c 60-63 env OMP_NUM_THREADS=4 $PY -I bin/cmpfw1917.py $CMP --k $k" > $F.new 2> $F.err && grep -q '^NOTE ' $F.new; }
  patient "the three-way compare of forward $K on $BOX" cmp
  mv $F.new $F
  N=$(grep -m1 '^NOTE ' $F | sed 's/^NOTE //')
  X=""
  [ $SER = r3 ] && X=" The device fed the fp32 input at this forward (job j2a): ${FED[$k]}."
  T="ROWS per-forward read $TAG (forward $K): $HEAD PCC/rel RMS over the clip; spans are latent frames (first, early, middle, late, last). $N$X"
  [ ${#T} -le 870 ] || T="ROWS per-forward read $TAG (forward $K): $HEAD PCC/rel RMS; spans are latent frames. $N"
  post note-fw-$SER-forward$K "$T"
  ttp obligation progress o942 "$TAG forward $K row posted $(now): $(echo "$N" | cut -c1-200); file $F" > /dev/null 2>&1
  echo "watchfw $SER: $(now) forward $K row posted (${#T} characters)"
done
echo "watchfw $SER: $(now) all forwards read"
