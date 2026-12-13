#!/bin/bash
# t1725, box side (yyz2-d35u02): the reference transformer's weights, which the lane (task 1731) did not fetch.
# CPU, net and disk only: opens no device, takes no lock (coordinator update 23:05 PST 12-12: it runs beside device
# jobs, at nice 19, idle io class, one file at a time at 50 MB/s at most).
#   box1725.sh ref     MiniMaxAI/MiniMax-H3 transformer_ref/ (16 files, 66.3 GB) -> DONE-transformer-ref
# Public Hugging Face with no token or login (curl -q, no netrc). Only *.safetensors and *.json of blx04's sha256
# list. A file gets its name only once its sha256 equals blx04's: until then it is <name>.part (resumed by a rerun).
# Removes nothing but its own *.part files.
set -uo pipefail
T=/mnt/raid/smarton/fasth3-d35u02; D=$T/models/minimax-h3; L=$T/in/SHA256SUMS.minimax-h3; M=$T/DONE-transformer-ref
U=https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/main
[ "$(hostname -s)" = bh-glx-803-d35u02 ] || { echo "box1725: this is $(hostname -s), not yyz2-d35u02"; exit 2; }
[ "${1:-}" = ref ] || { echo "box1725.sh ref"; exit 2; }
LOW="nice -n 19 ionice -c3 taskset -c 60-63"
say() { echo "box1725 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
exec 7>> $T/tmp/box1725.lock
flock -n 7 || { say "another box1725.sh runs"; exit 75; }
[ -e $M ] && { say "REF_OK: already done"; exit 0; }
[ -s $L ] || { say "no sha256 list $L"; exit 3; }
F=$T/tmp/sha-transformer-ref.list
grep -F -- '  ./transformer_ref/' $L | grep -E '\.(safetensors|json)$' > $F; n=$(grep -c . $F)
[ "$n" = 16 ] || { say "$n transformer_ref lines in the list, 16 expected"; exit 3; }
mkdir -p $D/transformer_ref || exit 3
bad=0; k=0
while read -r want f; do
  f=${f#./}; k=$((k + 1))
  case $f in transformer_ref/*[!A-Za-z0-9._-]*|*..*) say "odd name $f"; exit 3 ;; esac
  if [ -e $D/$f ]; then continue; fi   # named only after its sha256 was equal
  $LOW curl -q -sS -L --fail --limit-rate 50M --retry 5 --retry-delay 10 --connect-timeout 30 -C - \
    -o $D/$f.part "$U/$f" 2>> $T/tmp/curl-transformer-ref.log
  rc=$?
  got=$($LOW sha256sum $D/$f.part 2> /dev/null | cut -d' ' -f1)
  if [ "$got" = "$want" ]; then
    mv $D/$f.part $D/$f; say "ok $k/$n $f $(stat -c %s $D/$f) bytes"
  else
    # a whole file with the wrong sum is ours to remove; a short one stays for the next run's resume
    say "BAD $k/$n $f: curl rc $rc, sha256 ${got:-none} is not ${want}"; bad=$((bad + 1))
    [ $rc = 0 ] && rm -f $D/$f.part
  fi
done < $F
[ $bad = 0 ] || { say "REF_BAD: $bad of $n files not there; run it again"; exit 5; }
cd $D && $LOW sha256sum -c --quiet $F || { say "REF_BAD: the final check"; exit 5; }
(cd $D && ls -l transformer_ref | awk 'NR > 1 {print $5, $9}') > $T/tmp/transformer-ref.sizes
say "REF_OK: $n files, $(awk '{s += $1} END {print s}' $T/tmp/transformer-ref.sizes) bytes, each sha256 equal to blx04's list"
touch $M
