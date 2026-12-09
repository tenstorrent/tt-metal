#!/bin/bash
# box1667.sh fetch | sha   FastH3 task 1667, f201 side: the references transformer (transformer_ref, 62 G) from Hugging
# Face (no login, no token), the way box1597.sh fetches `transformer`, then sha256 against blx04's list.
# CPU, disk and network only: no device. Marker: DONE-transformer-ref.
set -u
T=/home/smarton/fasth3-f201; L=$T/in/SHA256SUMS.minimax-h3; D=$T/models/minimax-h3; RE='  \./transformer_ref/'
[ "$(hostname -s | tr A-Z a-z)" = om-f2-gbh01 ] || { echo "box1667: this is $(hostname -s), not f201"; exit 2; }
LOW="nice -n 19 ionice -c3 taskset -c 56-63"
CLEAN="env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0"
case ${1:?fetch or sha} in
fetch)
  [ -e $T/DONE-transformer-ref ] && { echo "fetch: already done"; exit 0; }
  HFENV="$CLEAN HF_HOME=$T/hf-home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1"
  INC=(); while read -r _ f; do INC+=(--include "${f#./}"); done < <(grep -E -- "$RE" $L)
  [ ${#INC[@]} -ge 2 ] || { echo "fetch: no line of the list matches"; exit 3; }
  # hf's own exit code is not the judge: the sha256 check is
  $LOW $HFENV $T/venv/bin/hf download MiniMaxAI/MiniMax-H3 "${INC[@]}" --local-dir $D --max-workers 4 > $T/tmp/hf-transformer-ref.log 2>&1 \
    || echo "hf rc $?: $(tail -n 1 $T/tmp/hf-transformer-ref.log | cut -c1-200)"
  echo "FETCH_END transformer_ref $(TZ=America/Toronto date '+%H:%M:%S EST'): $((${#INC[@]} / 2)) files asked, $(du -sh $D/transformer_ref 2> /dev/null | cut -f1)"
  ;;
sha)
  [ -e $T/DONE-transformer-ref ] && { echo "sha: already done"; exit 0; }
  cd $D || exit 3
  F=$T/tmp/sha-transformer-ref.list; grep -E -- "$RE" $L > $F; n=$(grep -c . $F)
  [ "$n" -ge 2 ] || { echo "sha: no line of the list matches"; exit 3; }
  if $LOW sha256sum -c --quiet $F; then echo "SHA_OK transformer_ref: $n files equal blx04's list"; touch $T/DONE-transformer-ref; else echo "SHA_BAD transformer_ref"; exit 5; fi
  ;;
*) echo "fetch or sha"; exit 2 ;;
esac
