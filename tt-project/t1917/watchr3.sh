#!/bin/bash
# task 1917: wait for the first forward00.pt of the half-precision run (R3) on either box, compare it against the fp32
# run and the device's forward 1 on yyz2-d30u08 at nice 19, and post the R3 forward-1 row. Reads and copies only.
# Run detached on the project host: ttp detach t1917-r3row --idle-ok "waits on the CPU run" -- bash watchr3.sh
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
Q=/mnt/raid/smarton/fasth3-d30u08/t1917; PY=/mnt/raid/smarton/fasth3-d30u08/venv/bin/python
W=/home/smarton/fasth3/data/t1917/r3; P=/home/smarton/fasth3/private/t1917; mkdir -p $W $P
SRCS="yyz2-d35u02:/mnt/raid/smarton/fasth3-d35u02/cpu1917/ref-lxr-fl-s44-bf16 yyz2-c21u08:/mnt/raid/smarton/fasth3-c21u08/cpu1917/ref-lxr-fl-s44-bf16"
END=$(( $(date +%s) + ${WAIT_S:-14400} )); SRC=
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
S() { timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12 "$@"; }
while [ -z "$SRC" ]; do
  for s in $SRCS; do
    S ${s%%:*} "test -s ${s#*:}/forward00.pt" 2> /dev/null && { SRC=$s; break; }
  done
  [ -n "$SRC" ] && break
  [ "$(date +%s)" -lt $END ] || { echo "watchr3: $(now) no forward00.pt on either box by the end of the watch"; exit 75; }
  sleep 60
done
H=${SRC%%:*}; echo "watchr3: $(now) forward00.pt is on $H"; echo "$H $(now)" > $W/first-box
ttp copy -- rsync -a --timeout=300 $SRC/forward00.pt $W/ || { echo "watchr3: copy from $H failed"; exit 3; }
S yyz2-d30u08 "mkdir -p $Q/in/cpu-bf16" && ttp copy -- rsync -a --timeout=300 $W/forward00.pt yyz2-d30u08:$Q/in/cpu-bf16/ || { echo "watchr3: copy to yyz2-d30u08 failed"; exit 3; }
a=$(sha256sum $W/forward00.pt | cut -c1-16); b=$(S yyz2-d30u08 "sha256sum $Q/in/cpu-bf16/forward00.pt | cut -c1-16")
[ "$a" = "$b" ] || { echo "watchr3: sha256 differs after the copy ($a, $b)"; exit 3; }
S yyz2-d30u08 "cd $Q && nice -n 19 $PY bin/cmpcpu1917.py --ref in/cpu --half in/cpu-bf16 --dev out/j1/fed-ref2v.pt --dev-tag device" > $W/r3-forward1.txt 2> $W/r3-forward1.err \
  || { echo "watchr3: the compare failed: $(tail -2 $W/r3-forward1.err)"; exit 4; }
cp $W/r3-forward1.txt $P/r3-forward1.txt
g() { grep -F "$1" $W/r3-forward1.txt | head -1 | grep -o '[-0-9.]*/[0-9.]*' | tr '\n' ' ' | sed 's/ $//'; }
HV=$(g "half video model output of forward 1"); HS=$(g "half sound model output of forward 1")
DV=$(g "device video output of forward 1 against half"); DS=$(g "device sound output of forward 1 against half")
[ -n "$HV" ] && [ -n "$HS" ] && [ -n "$DV" ] && [ -n "$DS" ] || { echo "watchr3: a cell is missing: no note sent"; exit 5; }
H1="ROWS per-forward read R3 (forward 1): lxr-fl, the authors' code with the transformer in bfloat16 (cast after load, rest fp32, adapter ref2v v1.0, video shift 12 / audio 3, $H, 24 threads) against their fp32 run, same input. PCC/rel RMS, whole then latent frames 0 / 1-11 / 12-42 / 43-70 / 71: video $HV; sound $HS."
H2=" The device's forward 1 against fp32 (job 358): 0.8459/0.557, 0.9998 0.8957 0.7363 0.9365 0.9995; sound 0.9725."
H3=" The device's forward 1 against this half-precision forward 1: video $DV; sound $DS."
H4=" Task 1876's record of this stage (v1.3, 107 frames): device 40.2 % off fp32, authors' bf16 14.0 %."
E=" [Authored by AI]"
T="$H1$H2$H3$H4$E"; [ ${#T} -le 890 ] || T="$H1$H2$H3$E"; [ ${#T} -le 890 ] || T="$H1$H3$E"
echo "$T" > $W/r3-note.txt
ttp note "$T"; ttp note --reply e507442db34a726d "$T" > $W/r3-note.id 2>&1
ttp obligation progress o942 "R3 forward 1 row posted $(now) from $H: half against fp32 video ${HV%% *}, sound $HS; device against half ${DV%% *}; file $P/r3-forward1.txt" > /dev/null 2>&1
echo "watchr3: $(now) row posted (${#T} characters)"
