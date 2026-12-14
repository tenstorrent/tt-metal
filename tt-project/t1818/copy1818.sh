#!/bin/bash
# Task 1818: copy the one ref2v 8-step adapter file from blx04 to FastH3's own folder on yyz2-d30u08
# (ttp copy rsync, never scp), then compare sha256 on both ends. Prints COPY-OK <sha> or COPY-BAD.
set -u
F=minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors
SRC=/home/smarton/models/lightx2v-h3-turbo/$F
DST=/mnt/raid/smarton/fasth3-d30u08/models/lightx2v-h3-turbo
WANT=9bac880b1a5d7ac052171cf6cce769f0cceaaa42ffa51de4b8e41143a2bdd2d2
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15"
ttp copy -- rsync -a --partial --timeout=120 --bwlimit=50000 \
    --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" "$SRC" "yyz2-d30u08:$DST/" || { echo "COPY-BAD rsync rc=$?"; exit 1; }
HERE=$(nice -n 19 sha256sum "$SRC" | cut -d' ' -f1)
THERE=$($SSH yyz2-d30u08 "nice -n 19 sha256sum $DST/$F | cut -d' ' -f1; stat -c %s $DST/$F" | tr '\n' ' ')
echo "here $HERE there $THERE want $WANT"
if [ "$HERE" = "$WANT" ] && [ "${THERE%% *}" = "$WANT" ]; then echo "COPY-OK $WANT"; else echo "COPY-BAD"; exit 1; fi
