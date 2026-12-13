#!/bin/bash
# t1725, box side (yyz2-d35u02): the reference transformer's weights, which the lane (task 1731) did not fetch.
# CPU and disk only: opens no device. From public Hugging Face with no token; the judge is sha256 against blx04's list.
#   box1725.sh ref     fetch MiniMaxAI/MiniMax-H3 transformer_ref/ (about 65 GB), then sha256 -> DONE-transformer-ref
# Holds $T/job.lock shared, as the lane's CPU steps do (a device job holds it exclusive: then exit 75).
set -uo pipefail
T=/mnt/raid/smarton/fasth3-d35u02; D=$T/models/minimax-h3; L=$T/in/SHA256SUMS.minimax-h3; M=$T/DONE-transformer-ref
[ "$(hostname -s)" = bh-glx-803-d35u02 ] || { echo "box1725: this is $(hostname -s), not yyz2-d35u02"; exit 2; }
[ "${1:-}" = ref ] || { echo "box1725.sh ref"; exit 2; }
LOW="nice -n 19 ionice -c3 taskset -c 60-63"
CLEAN="env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0"
exec 8>> $T/job.lock
flock -n -s 8 || { echo "box1725: a device job holds $T/job.lock: no CPU step now"; exit 75; }
[ -e $M ] && { echo "REF_OK: already done"; exit 0; }
[ -e $T/DONE-venv ] && [ -s $L ] || { echo "box1725: no venv or no sha256 list"; exit 3; }
F=$T/tmp/sha-transformer-ref.list; grep -F -- '  ./transformer_ref/' $L > $F; n=$(grep -c . $F)
[ "$n" -ge 2 ] || { echo "box1725: no transformer_ref line in the list"; exit 3; }
INC=(); while read -r _ f; do INC+=(--include "${f#./}"); done < $F
# hf's exit code is not the judge (this venv's hf ends a whole download with rc 1): the sha256 check is
$LOW $CLEAN HF_HOME=$T/hf-home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 \
  $T/venv/bin/hf download MiniMaxAI/MiniMax-H3 "${INC[@]}" --local-dir $D --max-workers 4 > $T/tmp/hf-transformer-ref.log 2>&1 \
  || echo "hf rc $?: $(tail -n 1 $T/tmp/hf-transformer-ref.log | cut -c1-200)"
echo "FETCH_END: $n files asked, $(du -sh $D/transformer_ref 2> /dev/null | cut -f1) in $D/transformer_ref"
cd $D || exit 3
if $LOW sha256sum -c --quiet $F; then echo "REF_OK: $n files equal blx04's list"; touch $M; else echo "REF_BAD"; exit 5; fi
