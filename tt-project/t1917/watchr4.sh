#!/bin/bash
# task 1917: R4's forward-1 row (plain LightX2V first + last, 107 frames, fl2v v1.3 on both sides, video shift 6).
# Waits for forward00.pt of the authors' fp32 run (the mirror of yyz2-d26u08 on the project host) and for the device's
# free pass of the same job and noise (broker job r4a on yyz2-d30u08), compares them on that box's CPU at nice 19 and
# posts the row. It only reads: no device use, nothing on yyz2-d26u08.
# watchr4.sh <rc file of the r4a sender>
# forward00.pt is pulled by itself (the mirror's pull carries the 0.8 GB block state first: 11 min); the rig writes it by rename.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
RC=${1:?rc file of the r4a sender}; SRC=yyz2-d26u08; SF=/home/smarton/fasth3-t1917/ref-fl107-s42-fp32/forward00.pt
BOX=yyz2-d30u08; Q=/mnt/raid/smarton/fasth3-d30u08/t1917; PY=/mnt/raid/smarton/fasth3-d30u08/venv/bin/python
M=${M:-/home/smarton/fasth3/data/t1917/r4}; P=/home/smarton/fasth3/private/t1917
END=$(( $(date +%s) + ${WAIT_S:-28800} ))
S="ssh -o BatchMode=yes -o ConnectTimeout=12"
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
mkdir -p $P $M
# step 1: forward 1 off the box as soon as it exists (update 7553.2: before Quad's test there at 17:45 PST)
until timeout 40 $S $SRC "test -s $SF"; do
  [ "$(date +%s)" -ge "$END" ] && { echo "watchr4: $(now) the wait is over: no forward 1"; exit 75; }
  sleep 45
done
echo "watchr4: $(now) forward00.pt exists on $SRC"
timeout 1500 ttp copy -- rsync -a "$SRC:$SF" "$M/forward00.pt" || { echo "watchr4: pull failed"; exit 4; }
a=$(sha256sum < "$M/forward00.pt" | cut -c1-64); b=$(timeout 300 $S $SRC "nice -n 19 sha256sum < $SF" | cut -c1-64)
[ -n "$a" ] && [ "$a" = "$b" ] || { echo "watchr4: sha256 of the pull differs ($a / $b)"; exit 4; }
echo "watchr4: $(now) forward00.pt is on the project host ($M, sha256 ${a:0:16}, $(stat -c %s "$M/forward00.pt") bytes)"
ttp note "ROWS per-forward read, times: R4 fp32's forward 1 (fl107, yyz2-d26u08) ended and its saved state is on the project host since $(now) (sha256 equal), so a restart elsewhere begins at forward 2. Its row against the device follows job r4a on yyz2-d30u08. [Authored by AI]" > /dev/null 2>&1
# step 2: the device's pass
until [ -e "$RC" ]; do
  [ "$(date +%s)" -ge "$END" ] && { echo "watchr4: $(now) the wait is over: no device pass"; exit 75; }
  sleep 60
done
echo "watchr4: $(now) the r4a sender ended with $(cat "$RC")"
if ! timeout 40 $S $BOX "test -s $Q/out/r4a/free-fl2v.pt"; then
  ttp note "task 1917 watchr4 $(now): the fp32 forward 1 of fl107 is here, but the device pass out/r4a/free-fl2v.pt on yyz2-d30u08 is not (sender code $(cat "$RC")): no R4 forward-1 row yet; the next run sends r4a again and reads it." > /dev/null 2>&1
  echo "watchr4: $(now) no device pass file"; exit 3
fi
timeout 60 $S $BOX "mkdir -p $Q/in/r4cmp" || { echo "watchr4: mkdir failed"; exit 4; }
timeout 1500 ttp copy -- rsync -a "$M/forward00.pt" "$BOX:$Q/in/r4cmp/forward00.pt" || { echo "watchr4: copy failed"; exit 4; }
a=$(sha256sum < "$M/forward00.pt" | cut -c1-64); b=$(timeout 300 $S $BOX "sha256sum < $Q/in/r4cmp/forward00.pt" | cut -c1-64)
[ -n "$a" ] && [ "$a" = "$b" ] || { echo "watchr4: sha256 differs ($a / $b)"; exit 4; }
F=$P/r4-forward1.txt
timeout 1500 $S $BOX "cd $Q && nice -n 19 $PY bin/cmpcpu1917-b.py --ref in/r4cmp --dev out/r4a/free-fl2v.pt --dev-tag device --cond-rows dev" > $F 2>&1
rc=$?
cells() { grep -m1 "^$1" $F | sed "s/^$1 *//" | tr -s ' '; }
N=$(cells "device video noise against the fp32 run's" | cut -d' ' -f1)
V=$(cells "device video output of forward 1 against fp32"); A=$(cells "device sound output of forward 1 against fp32")
SP=$(grep -m1 '^cells:' $F | sed 's/.*spans \(\[.*\]\) as.*/\1/')
HEAD=$(grep -m1 '^cmpcpu1917' $F | sed 's/.*: //')
if [ $rc != 0 ] || [ -z "$V" ]; then
  ttp note "task 1917 watchr4 $(now): the compare of R4's forward 1 ended with code $rc and no row; file $F, last line: $(tail -n 1 $F | cut -c1-300)" > /dev/null 2>&1
  echo "watchr4: $(now) compare failed, code $rc"; exit 5
fi
T="ROWS per-forward read R4 (forward 1): plain LightX2V first + last, 107 frames, seed 42, adapter fl2v v1.3 on both sides, video shift 6 as served. The device's pass (yyz2-d30u08, job r4a) against the authors' fp32 run, PCC/rel RMS ($HEAD). Noise in: $N. Video output of forward 1, whole clip then latent-frame spans $SP: $V. Sound output: $A. Forward 1 sees the same input on both sides, so this is also the fed-in cell. The same cell of the reference job lxr-fl read 0.846/0.557 (job 358). Forwards 2-4 of the fp32 run end about 23:20 PST; the half-precision twin's forward 1 comes later. [Authored by AI]"
echo "$T" > $P/note-r4-forward1.txt
if [ ${#T} -le 890 ]; then ttp note "$T"; ttp note --reply e507442db34a726d "$T" > $P/note-r4-forward1.id 2>&1; fi
ttp obligation progress o942 "R4 forward-1 row read $(now): device job r4a against the fp32 run, video output of forward 1 $(echo $V | cut -d' ' -f1); file $F" > /dev/null 2>&1
echo "watchr4: $(now) row posted (${#T} characters): $V"
