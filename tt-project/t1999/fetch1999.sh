#!/bin/bash
# t1999, box side (yyz2-c21u08; staged as <lane>/t1999/fetch.sh): public fetch of TenStrip/10Eros-Max's 8-step file,
# which is the serving project's v1t.safetensors by sha256 and size (task 807; the repo's own x-linked-etag says so).
# No token: an own HF_HOME with the implicit token off, as t1593's box1593.sh fetch. CPU and network only.
# Usage: fetch.sh <sha256 wanted>.  Ends 0 with FETCH_OK and models/erosmax-v1/v1t.safetensors in place.
T=/mnt/raid/smarton/fasth3-c21u08; D=$T/models/erosmax-v1; F=10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors
WANT=${1:?sha256}
LOW="nice -n 19 ionice -c3 taskset -c 8-15"
mkdir -p $D/hf || exit 3
t0=$(date +%s)
$LOW env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 HF_HOME=$T/hf-home \
  HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 \
  $T/venv/bin/hf download TenStrip/10Eros-Max --include $F --local-dir $D/hf --max-workers 4
echo "hf rc $? after $(( $(date +%s) - t0 )) s (this venv's hf can end a whole download with rc 1: the sha256 is the judge)"
[ -s $D/hf/$F ] || { echo "FETCH_FAIL no file $D/hf/$F"; exit 1; }
got=$($LOW sha256sum $D/hf/$F | cut -c1-64)
echo "sha256 $got bytes $(stat -c %s $D/hf/$F)"
[ "$got" = "$WANT" ] || { echo "FETCH_FAIL sha256 differs from $WANT"; exit 1; }
mv $D/hf/$F $D/v1t.safetensors && rm -rf $D/hf && echo "FETCH_OK $(( $(date +%s) - t0 )) s"
