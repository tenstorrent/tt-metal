#!/bin/bash
# task 1917: one row per finished forward of a CPU run, posted by itself (run 7574: the wait follows running jobs).
# For each forward K0..3 it waits for forwardNN.pt on the run's box, pulls it to the project host (so a restart of the
# run begins after it), copies it to yyz2-d30u08, compares there on the CPU at nice 19 (cmpfw1917.py) and posts the row
# to the coordinator and to ltx-rt-mac. It reads and copies only: no device use, nothing started on the run's box.
# watchfw1917.sh <r3|r4|twin> <first forward to wait for, 0-3>
#   r3    the authors' bfloat16 run of lxr-fl (yyz2-c21u08) against their fp32 run (task 1542) and the device (job j2a)
#   r4    the authors' fp32 run of plain first + last, 107 frames (yyz2-d26u08): the device's free pass (job r4a) against it
#   twin  the authors' bfloat16 run of that job (yyz2-c31u02) against the fp32 run and the device's free pass
# Run detached: ttp detach t1917-fw-<series> --idle-ok "waits on the CPU run" -- bash tt-project/t1917/watchfw1917.sh <series> <K0>
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
SER=${1:?series}; K0=${2:?first forward}
BOX=yyz2-d30u08; Q=/mnt/raid/smarton/fasth3-d30u08/t1917; PY=/mnt/raid/smarton/fasth3-d30u08/venv/bin/python
P=/home/smarton/fasth3/private/t1917; D=/home/smarton/fasth3/data/t1917
FREE=(0.8478/0.553 0.8703/0.510 0.8775/0.494 0.8782/0.493); FED=(0.8478/0.553 0.9973/0.074 0.9993/0.036 0.9997/0.025)
case $SER in
  r3) SH=yyz2-c21u08; SD=/mnt/raid/smarton/fasth3-c21u08/cpu1917/ref-lxr-fl-s44-bf16; L=$D/r3; BD=in/cpu-bf16
      CMP="--ref in/cpu --half in/cpu-bf16 --dev out/j2a/first-ref2v.pt"; TAG=R3
      HEAD="lxr-fl, 243 frames: the authors' code with the transformer in bfloat16 (yyz2-c21u08) against their fp32 run, each on its own input (free-running), and the device's free pass (job j2a, ref2v v1.0)." ;;
  r4) SH=yyz2-d26u08; SD=/home/smarton/fasth3-t1917/ref-fl107-s42-fp32; L=$D/r4; BD=in/r4cmp
      CMP="--ref in/r4cmp --dev out/r4a/free-fl2v.pt --cond-rows dev"; TAG=R4
      HEAD="plain LightX2V first + last, 107 frames, seed 42, fl2v v1.3 on both sides: the device's free pass (yyz2-d30u08, job r4a), on its own input, against the authors' fp32 run." ;;
  twin) SH=yyz2-c31u02; SD=/mnt/raid/smarton/fasth3-t1917/cpu1917/ref-fl107-s42-bf16; L=$D/r4h; BD=in/r4cmp-bf16
      CMP="--ref in/r4cmp --half in/r4cmp-bf16 --dev out/r4a/free-fl2v.pt --cond-rows dev"; TAG="R4 half-precision bar"
      HEAD="plain LightX2V first + last, 107 frames, seed 42: the authors' code with the transformer in bfloat16 (yyz2-c31u02) against their fp32 run, each on its own input, and the device's free pass (job r4a)." ;;
  *) echo "watchfw: unknown series $SER"; exit 2 ;;
esac
END=$(( $(date +%s) + ${WAIT_S:-64800} ))
S="ssh -o BatchMode=yes -o ConnectTimeout=12"
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
mkdir -p $L $P
try() {  # try N SLEEP command...: the command up to N times
  n=$1; sl=$2; shift 2
  for i in $(seq $n); do "$@" && return 0; [ $i -lt $n ] && sleep $sl; done; return 1
}
pull() {  # pull FILE: the run's box -> the project host, sha256 equal
  timeout 1500 ttp copy -- rsync -a "$SH:$SD/$1" "$L/$1" || return 1
  a=$(sha256sum < "$L/$1" | cut -c1-64); b=$(timeout 300 $S $SH "nice -n 19 sha256sum < $SD/$1" | cut -c1-64)
  [ -n "$a" ] && [ "$a" = "$b" ]
}
push() {  # push FILE: the project host -> yyz2-d30u08 (sha256 read in the compare's call)
  timeout 1500 ttp copy -- rsync -a "$L/$1" "$BOX:$Q/$BD/$1"
}
for k in $(seq $K0 3); do
  f=forward0$k.pt; K=$((k + 1))
  until timeout 40 $S $SH "test -s $SD/$f" 2> /dev/null; do
    [ "$(date +%s)" -ge "$END" ] && { echo "watchfw $SER: $(now) the watch is over: no $f"; exit 75; }
    sleep 120
  done
  echo "watchfw $SER: $(now) $f exists on $SH"
  try 5 120 pull $f || { echo "watchfw $SER: $(now) the pull of $f failed 5 times"; exit 3; }
  echo "watchfw $SER: $(now) $f is on the project host ($L, $(stat -c %s $L/$f) bytes, sha256 equal)"
  [ $k = 3 ] && { try 5 120 pull final-latent-video.pt && try 8 300 push final-latent-video.pt || echo "watchfw $SER: no final latent copied"; }
  try 8 300 push $f || { echo "watchfw $SER: $(now) the copy of $f to $BOX failed 8 times"; exit 4; }
  F=$P/fw-$SER-forward$K.txt; a=$(sha256sum < $L/$f | cut -c1-64)
  cmp() { timeout 900 $S $BOX "cd $Q && [ \"\$(sha256sum < $BD/$f | cut -c1-64)\" = $a ] && nice -n 19 taskset -c 60-63 env OMP_NUM_THREADS=4 $PY -I bin/cmpfw1917.py $CMP --k $k" > $F 2> $F.err; }
  if ! try 6 300 cmp || ! grep -q '^NOTE ' $F; then
    ttp note "ROWS per-forward read, hosts: $(now) the compare of $TAG forward $K ended with no row on yyz2-d30u08 (6 tries); $f is on the project host in $L; file $F.err, last line: $(tail -n 1 $F.err | cut -c1-200). The next run of task 1917 reads the row." > /dev/null 2>&1
    echo "watchfw $SER: $(now) no row for forward $K"; exit 5
  fi
  N=$(grep -m1 '^NOTE ' $F | sed 's/^NOTE //')
  X=""
  [ $SER = r3 ] && X=" The device fed the fp32 input at this forward (job j2a): ${FED[$k]}."
  [ $SER = r4 ] && X=" The same cell of lxr-fl (job j2a): ${FREE[$k]}."
  T="ROWS per-forward read $TAG (forward $K): $HEAD PCC/rel RMS over the clip; spans are latent frames (first, early, middle, late, last). $N$X"
  [ ${#T} -le 870 ] || T="ROWS per-forward read $TAG (forward $K): $HEAD PCC/rel RMS; spans are latent frames. $N"
  [ ${#T} -le 870 ] || T=$(echo "$T" | cut -c1-860)
  echo "$T" > $P/note-fw-$SER-forward$K.txt
  ttp note "$T" > /dev/null 2>&1
  ttp note --reply e507442db34a726d "$T [Authored by AI]" > $P/note-fw-$SER-forward$K.id 2>&1
  ttp obligation progress o942 "$TAG forward $K row posted $(now): $(echo "$N" | cut -c1-200); file $F" > /dev/null 2>&1
  echo "watchfw $SER: $(now) forward $K row posted (${#T} characters)"
done
if [ $SER = r4 ]; then  # all four fp32 forwards are on yyz2-d30u08: the whole free-pass table, with the latent after each forward
  timeout 900 $S $BOX "cd $Q && nice -n 19 taskset -c 60-63 env OMP_NUM_THREADS=4 $PY -I bin/cmp1917.py --cpu in/r4cmp --out out/r4a --arm fl2v --passes free" > $P/cmp-r4a.txt 2> $P/cmp-r4a.err
  echo "watchfw r4: $(now) the whole table of job r4a ended with $? ($P/cmp-r4a.txt)"
fi
echo "watchfw $SER: $(now) all forwards read"
