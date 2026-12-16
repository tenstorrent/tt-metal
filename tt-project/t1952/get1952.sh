#!/bin/bash
# t1936 on yyz2-c21u08, run on the box: download the public ErosMax low-step file in place (the owner's agent,
# message id 6347): plain resumable https, no token, no login, nothing installed; only while /mnt/raid has the
# rest of the file + 100 G free; the sha256 must equal our own copy's (the hash the model card publishes, equal to
# our file's on record: tt-project/t1417/notes/rows-eros-files.txt). Start, detached:
#   ssh yyz2-c21u08 'setsid nohup bash /mnt/raid/smarton/fasth3-t1936/get1936.sh > /dev/null 2>&1 < /dev/null &'
# Lines in get.log: GET_WAIT (not enough room, nothing fetched), GET_START, GET_FAIL (part kept, start it again),
# GET_MISMATCH (file removed), GET_DONE.
set -u
D=/home/smarton/fasth3/data/t1952/ref2va; F=$D/v1r.safetensors
URL=https://huggingface.co/TenStrip/10Eros-Max/resolve/main/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix.safetensors
SIZE=40222934056; SHA=de05ba910c5c360f0d5a0f51c6130dcde3c48ba76a64ccf04e2f61446a8b9c3b
cd $D || exit 3
say() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST') $*" | tee -a $D/get.log; }
[ -e $F ] && { echo "GET_DONE already there"; exit 0; }
exec 9> $D/get.lock; flock -n 9 || { echo "GET_BUSY a download runs"; exit 75; }
have=$(stat -c %s $F.part 2> /dev/null || echo 0)
free=$(df --output=avail -B1 /home/smarton/fasth3/data | tail -n 1)
need=$((SIZE - have + 340 * 1024 * 1024 * 1024))
[ "$free" -ge "$need" ] || { say "GET_WAIT free $((free >> 30)) G, needs $((need >> 30)) G"; exit 75; }
say "GET_START free $((free >> 30)) G, part $have B"
nice -n 19 ionice -c 3 curl -sS -L --fail --retry 5 --retry-delay 10 -C - -o $F.part "$URL" 2>> $D/get.log; rc=$?
[ $rc = 0 ] || { say "GET_FAIL curl rc $rc, part $(stat -c %s $F.part 2> /dev/null) B kept for a resume"; exit 6; }
got=$(nice -n 19 sha256sum $F.part | cut -c1-64)
if [ "$got" = $SHA ]; then
  mv $F.part $F; echo "$SHA  v1r.safetensors" > $D/SHA256SUMS; say "GET_DONE sha256 equal, $(stat -c %s $F) B"
else
  rm -f $F.part; say "GET_MISMATCH sha256 $got, file removed"; exit 6
fi
