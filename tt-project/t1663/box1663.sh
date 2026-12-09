#!/bin/bash
# t1663, box side on lane yyz2-d30u08: transformer_ref of base H3 from public Hugging Face (no token, own HF_HOME),
# judged by blx04's sha256 list. CPU and disk only (4 CPUs, nice 19, idle io): no device, no lock, no sudo.
#   box1663.sh ref      fetch + sha256 check; marker DONE-ref1663
set -u
T=/mnt/raid/smarton/fasth3-d30u08
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "box1663: this is $(hostname -s), not yyz2-d30u08"; exit 2; }
LOW="nice -n 19 ionice -c3 taskset -c 60-63"
CLEAN="env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0"
HFENV="$CLEAN HF_HOME=$T/hf-home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1"
REPO=MiniMaxAI/MiniMax-H3; D=$T/models/minimax-h3; L=$T/in/t1663/SHA256SUMS.transformer_ref; M=$T/DONE-ref1663
case ${1:-} in
ref)
  [ -e $M ] && { echo "REF_OK: done already"; exit 0; }
  mkdir -p $T/tmp $T/hf-home
  exec 8> $T/tmp/box1663.lock; flock -n 8 || { echo "box1663: a fetch runs already"; exit 75; }
  [ -s $L ] || { echo "REF_BAD: no list $L"; exit 3; }
  [ -d $D ] || { echo "REF_BAD: no $D"; exit 3; }
  INC=(); while read -r _ f; do INC+=(--include "${f#./}"); done < $L
  # hf's own exit code is not the judge (this venv's hf ends a whole download with rc 1): the sha256 check is
  $LOW $HFENV $T/venv/bin/hf download $REPO "${INC[@]}" --local-dir $D --max-workers 4 > $T/tmp/hf-ref1663.log 2>&1 \
    || echo "hf rc $?: $(tail -n 1 $T/tmp/hf-ref1663.log | cut -c1-200)"
  echo "FETCH_END: $((${#INC[@]} / 2)) files asked, $(du -sh $D/transformer_ref 2> /dev/null | cut -f1) in $D/transformer_ref"
  cd $D || exit 3
  if $LOW xargs -a $L -d '\n' -P 4 -I{} sh -c 'echo "$1" | sha256sum -c --quiet' sh {}; then
    echo "REF_OK: $(wc -l < $L) files equal blx04's list"; touch $M
  else
    echo "REF_BAD: sha256 differs from blx04's list"; exit 5
  fi
  ;;
*) echo "box1663.sh ref"; exit 2 ;;
esac
