#!/bin/bash
# Task 1469: the check of the copy of ref-s44 from yyz2-d26u02 on blx04 (the box was withdrawn at 18:06 EST 12-08,
# message id 4245; no run reaches it by ssh any more). Reads only blx04's files: the chain's end, the sizes against
# the box's own listing of 23:18 UTC 12-08, the raw frames against the box's yuv.sha256, the PNG frames against
# ref.yuv (post1469.sh's line), the rows after each forward measured here against the box's own.
# Prints one line per check and exits 0 only when every one holds. Usage: bash off1469.sh
set -u
R=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t1469; F=$D/ref-fetch
PO=/home/smarton/fasth3/private/pulse/held-ref-shift12
LOG=$R/tt-project/state/runs/5706/go1469e.log
bad=0
ok() { echo "ok: $*"; }
no() { echo "NOT OK: $*"; bad=1; }

rc=$(head -n 1 "$R/tt-project/state/runs/5706/go1469e.rc" 2> /dev/null)
[ "$rc" = 0 ] && grep -q 'phase all done (post rc 0)' "$LOG" && ok "the chain go1469e ended rc 0, phase all done, post rc 0" \
  || no "the chain go1469e: rc '${rc:-none yet}', $(grep -c 'phase all done' "$LOG") 'phase all done' lines"
n=$(grep -c 'fetch try .* failed' "$LOG"); echo "fetch tries that failed and were repeated: $n"

size() {  # $1 bytes on the box, $2... files
  local want=$1 f got; shift
  for f in "$@"; do
    got=$(stat -L -c %s "$F/$f" 2> /dev/null)
    [ "$got" = "$want" ] && ok "$f $got bytes" || no "$f: ${got:-missing} bytes here, $want on the box"
  done
}
size 270950400 ref.yuv x0-f1.yuv x0-f2.yuv x0-f3.yuv x0-f4.yuv
size 20129243 x0-f1.pt x0-f2.pt x0-f3.pt x0-f4.pt
size 20129427 final-latents.pt
size 41955951 forward00.pt forward01.pt forward02.pt forward03.pt
size 16871 held-box.jsonl
size 6970 progress.jsonl
size 2470 record.json
size 14649 run.log

if [ "${SKIP_SHA:-0}" = 1 ]; then
  echo "sha256 skipped (SKIP_SHA=1)"
else
  out=$(cd "$F" && "$R/tt-project/harness/bin/fasth3-cpu" sha256sum -c yuv.sha256 2>&1)
  [ "$(echo "$out" | grep -c ': OK$')" = "$(grep -c . "$F/yuv.sha256")" ] && ok "sha256 of $(grep -c . "$F/yuv.sha256") raw frame files equals the box's yuv.sha256" \
    || no "sha256 against the box's yuv.sha256: $(echo "$out" | grep -v ': OK$' | head -n 3 | tr '\n' ';')"
fi

np=$(ls "$F/frames" 2> /dev/null | grep -c '^[0-9]*\.png$')
if grep -q 'ref.yuv equals the raw frames made here from the 175 lossless PNG frames' "$D/watch-yyz2-d26u02.log" 2> /dev/null; then
  ok "the 175 PNG frames gave ref.yuv byte for byte (post1469.sh); $np PNG files are here now"
else
  no "no line of post1469.sh says the PNG frames equal ref.yuv ($np PNG files here)"
fi

for k in 1 2 3 4; do
  a=$(grep "^x0-f$k | " "$PO/ROWS.txt" | head -n 1); b=$(grep "^x0-f$k | " "$PO/ROWS-box.txt" | head -n 1)
  [ -n "$a" ] && [ "$a" = "$b" ] && ok "rows after forward $k measured on blx04 equal the box's: $a" \
    || no "rows after forward $k: here '${a:-none}', the box '${b:-none}'"
done
[ $bad = 0 ] && echo "OFF-CHECK: every check holds" || echo "OFF-CHECK: at least one check does not hold"
exit $bad
