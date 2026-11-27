#!/bin/bash
# t807: model-free wake probe (read-only). Exit 0 when a worker has something to judge, else 1 with a line naming the wait.
#   wake807.sh v1      the v1.0 6 s read-out exists (eval-v1.done), or the chain ended, or something went wrong
#   wake807.sh final   the chain and the VBench runner have both ended, or something went wrong
# Either mode also passes at T807_WAKE_BY (epoch; default 11:30 PST 11-27), so a report can be written before 12:00 PST.
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t807; R=/home/smarton/fasth3/data/t807; S=$P/state/runs/3063
BY=${T807_WAKE_BY:-1795807800}
[ "$(date +%s)" -ge "$BY" ] && { echo "t807: wake time reached"; exit 0; }
# failure lines a worker has already judged are counted in wake807.known (a number); only a new one wakes
bad=$(grep -csE 'rc=[1-9]|failed|no progress|still held|eval807 .* rc=' $D/chain807.results); known=$(cat $D/wake807.known 2>/dev/null || echo 0)
[ "${bad:-0}" -gt "$known" ] && { echo "t807: the chain reports a failure ($bad lines, $known known)"; exit 0; }
for f in $R/out/v1/eros8_f158/card13/results.jsonl $R/out/v1/eros8_f158/wf10/results.jsonl; do
  [ -f $f ] && grep '"kind": "cold"' $f | grep -vq '"mean"' && { echo "t807: a cold row has no density ($f)"; exit 0; }
done
[ -f $S/vb807.rc ] && [ "$(cat $S/vb807.rc)" != 0 ] && { echo "t807: the VBench runner ended with rc $(cat $S/vb807.rc)"; exit 0; }
[ -e $D/chain807.done ] && c=1 || c=0
case ${1:-v1} in
  v1) { [ $c = 1 ] || [ -e $D/eval-v1.done ]; } && { echo "t807: v1 read-out ready"; exit 0; } ;;
  final) [ $c = 1 ] && [ -e $D/vb807.done ] && { echo "t807: chain and VBench ended"; exit 0; } ;;
esac
echo "t807: waiting on VBench scoring (vb807 through fasth3-score: blx04's 4 places and exabox): fast scored $(grep -ls '^VB ' $R/vb/*.fast.log 2>/dev/null | wc -l)/70, motion smoothness scored $(grep -ls '^VB ' $R/vb/*.ms.log 2>/dev/null | wc -l)/35; the device chain ended 05:31 PST"
exit 1
