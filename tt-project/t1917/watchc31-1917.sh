#!/bin/bash
# watchc31-1917.sh (run 7674): forward 4 and the final latent of the fl107 half-precision run after its restart on
# yyz2-c31u02 (restart-c31.sh, detach name t1917-r4-bf16c). For each of the two files: waits until it exists on the box
# (one ssh a poll; code 3 when the render ended without it), pulls it (rsync, sha256 equal to the box), reads half
# precision against fp32 on the project host (fasth3-cpu), posts the row to the coordinator and to ltx-rt-mac and
# records progress on o942. Start it only after restart-c31.sh (Quad has freed the box then).
# ttp detach --step none --idle-ok "waits on the CPU run on yyz2-c31u02" t1917-watchc31 -- bash tt-project/t1917/watchc31-1917.sh
cd /home/smarton/fasth3/tt-metal || exit 2
SH=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1917/cpu1917; SD=$R/ref-fl107-s42-bf16; RC=$R/detach/${NAME:-t1917-r4-bf16c}.rc
P=/home/smarton/fasth3/private/t1917; D=/home/smarton/fasth3/data/t1917; L=$D/r4h; LR=$D/r4
LPY=/home/smarton/fasth3/tt-metal/python_env/bin/python
END=$(( $(date +%s) + ${WAIT_S:-9000} )); POLL=${POLL_S:-45}
S="ssh -o BatchMode=yes -o ConnectTimeout=12"; E=$P/watchc31.err
JOB="plain LightX2V first + last, 107 frames, seed 42"
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
over() { if [ "$(date +%s)" -ge "$END" ]; then echo "watchc31: $(now) the watch is over in: $1"; exit 75; fi; }
waitfile() {  # waitfile FILE: until it exists on the box
  local w
  while :; do
    w=$(timeout 40 $S $SH "if test -s $SD/$1; then echo here; elif test -e $RC; then echo ended \$(cat $RC); else echo wait; fi" 2> /dev/null)
    case $w in
      here) return 0 ;;
      ended*) echo "watchc31: $(now) the render ended ($w) without $1"; exit 3 ;;
    esac
    over "the wait for $1"; sleep $POLL
  done
}
pull() {  # pull FILE: the box -> the project host, sha256 equal to the box's
  local f=$1 a b
  b=$(timeout 120 $S $SH "nice -n 19 sha256sum < $SD/$f" 2> /dev/null | cut -c1-64)
  [ ${#b} = 64 ] || return 1
  timeout 900 ttp copy -- rsync -a --partial-dir=.part --timeout=60 "$SH:$SD/$f" "$L/$f" > $E 2>&1 || return 1
  a=$(sha256sum < "$L/$f" | cut -c1-64)
  [ "$a" = "$b" ] || return 1
  echo "$b  $f" > $L/.sum-$f
}
fetch() {  # fetch FILE: wait, then pull until the sums agree
  waitfile $1
  echo "watchc31: $(now) $1 exists on $SH"
  until pull $1; do over "the pull of $1"; sleep 20; done
  echo "watchc31: $(now) $1 is on the project host ($L, $(stat -c %s $L/$1) bytes, sha256 $(cut -c1-16 $L/.sum-$1))"
}
post() {  # post NAME TEXT: one row to the coordinator and to ltx-rt-mac
  local t=$2
  [ ${#t} -le 880 ] || t=$(echo "$t" | cut -c1-870)
  echo "$t" > $P/$1.txt
  ttp note "$t" > /dev/null 2>&1
  ttp note --reply e507442db34a726d "$t [Authored by AI]" > $P/$1.id 2>&1
}
compare() {  # compare OUT PATTERN command...: up to 3 tries
  local o=$1 pat=$2 i; shift 2
  for i in 1 2 3; do
    timeout 900 tt-project/harness/bin/fasth3-cpu $LPY -I "$@" > $o 2> $o.err && grep -q "$pat" $o && return 0
    sleep 30
  done
  echo "watchc31: $(now) the compare gave no row ($o.err: $(tail -n 1 $o.err 2> /dev/null | cut -c1-200))"
  return 1
}
mkdir -p $L $P
ORIGIN="The run was cut by a reboot of its box (10:23 PST 12-15) at block 40 of 50 of forward 4 and went on from that saved state on the same box."
if [ ! -s $P/note-fw-twin-forward4-local.txt ]; then
  fetch forward03.pt
  FL=$P/fw-twin-forward4-local.txt
  if compare $FL '^NOTE ' tt-project/t1917/cmpfw1917.py --ref $LR --half $L --k 3; then
    N=$(grep -m1 '^NOTE ' $FL | sed 's/^NOTE //')
    post note-fw-twin-forward4-local "ROWS per-forward read R4 half-precision bar (forward 4): $JOB, the authors' code with the transformer in bfloat16 against their fp32 run, each on its own input (free-running). PCC/rel RMS; spans are latent frames (first, early, middle, late, last). $N The device's free pass at this forward against fp32 (job r4a): 0.9897/0.143. $ORIGIN No device-against-half cell: the pass file of the device was only on a box that is gone."
    ttp obligation progress o942 "R4 half-precision bar forward 4, half against fp32, posted $(now): $(echo "$N" | cut -c1-200); file $FL" > /dev/null 2>&1
    echo "watchc31: $(now) forward 4 half-against-fp32 row posted"
  fi
fi
if [ ! -s $P/note-fw-twin-final-local.txt ]; then
  fetch final-latent-video.pt
  FF=$P/fw-twin-final-local.txt
  if compare $FF '^half final video latent' tt-project/t1917/cmpcpu1917.py --ref $LR --half $L; then
    F=$(grep -m1 '^half final video latent' $FF | sed 's/^half final video latent *//')
    post note-fw-twin-final-local "ROWS per-forward read R4 half-precision bar (final latent): $JOB. Final video latent, the authors' code with the transformer in bfloat16 against their fp32 run, PCC/rel RMS over the clip, then by latent-frame span: $F. The device's final latent against fp32 (job r4a): 0.9852/0.172 (by span 0.9998 0.9950 0.9836 0.9815 0.9990). The run was cut by a reboot (10:23 PST 12-15) at block 40 of 50 of forward 4 and went on from that saved state. No device-against-half cell at forward 4 or the final latent: the device's pass file was only on a box that is gone. One device rerun would give both (job r4a again: free pass, under 600 s, through the broker on yyz2-c21u08 after staging); not started, say if you want it."
    ttp obligation progress o942 "R4 half-precision bar final latent, half against fp32, posted $(now): $F; file $FF" > /dev/null 2>&1
    echo "watchc31: $(now) final-latent row posted"
  fi
fi
[ -s $P/note-fw-twin-forward4-local.txt ] && [ -s $P/note-fw-twin-final-local.txt ] || exit 4
echo "watchc31: $(now) both rows posted"
