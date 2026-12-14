#!/bin/bash
# t1891, blx04 side: puts blx04's finished build of one build key on yyz2-d30u08 as build-<key>, the way
# t1700/stagebuild1700.sh does it for the other lanes (that script refuses this box): one rsync of fasth3-build's
# folder with its excludes, hard links against the box's build-a29b7b89691c for equal files, nothing compiled on
# the box. CPU and disk only: no device, no chip, no sudo. It writes only inside the lane folder.
# usage: stagebuild1891.sh <build key> [seconds to wait for the build, default 7200]
# Exit: 0 staged (last line `STAGED build-<key>`), 3 the build did not finish in time, 5 the copy failed, 6 a check failed.
set -uo pipefail
K=${1:?build key}; WAIT=${2:-7200}
[[ $K =~ ^[0-9a-f]{12}$ ]] || { echo "stagebuild1891: a build key is 12 hex digits, not '$K'"; exit 2; }
SRC=/home/smarton/fasth3/data/builds/$K; BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; N=$T/build-$K.new; F=$T/build-$K
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"; LOW="nice -n 19"
say() { echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST stagebuild1891: $*"; }
if timeout 30 $SSH $BOX "test -e $T/DONE-build-$K && test -d $F"; then say "STAGED build-$K (was there)"; exit 0; fi
end=$(($(date +%s) + WAIT))
until [ -e $SRC/.fh-build-ok ]; do
  [ "$(date +%s)" -lt $end ] || { say "the build $SRC is not finished after $WAIT s"; exit 3; }
  sleep 30
done
say "the build is finished; copy $SRC/ to $BOX:$N/"
EXC=(--exclude=CMakeFiles --exclude=/.git --exclude=/.cpmcache --exclude=/tech_reports --exclude=/docs --exclude=/tt-train
  --exclude=/models --exclude=/tests --exclude=/tt-project --exclude=/build_Release/_deps
  --exclude=/build_Release/CMakeFiles --exclude=__pycache__ --exclude=/.fh-build-ok)
read -r -d '' LISTCMD <<'EOF' || true
find . \( -name CMakeFiles -o -name __pycache__ -o -path ./.git -o -path ./.cpmcache -o -path ./tech_reports -o -path ./docs -o -path ./tt-train -o -path ./models -o -path ./tests -o -path ./tt-project -o -path ./build_Release/_deps -o -path ./.fh-build-ok \) -prune -o \( -type f -printf 'f %s %p\n' \) -o \( -type l -printf 'l %l %p\n' \) -o \( -type d -printf 'd %p\n' \) | LC_ALL=C sort
EOF
ok=
for try in 1 2 3; do
  $LOW timeout -s TERM -k 30 3000 /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp copy -- rsync -a --partial --delete -z \
    --compress-choice=zstd --rsync-path="$LOW rsync" --link-dest=$T/build-a29b7b89691c "${EXC[@]}" $SRC/ $BOX:$N/ < /dev/null
  rc=$?; [ $rc = 0 ] || { say "copy: try $try, rsync rc=$rc"; sleep 20; continue; }
  L=$(cd $SRC && printf '%s\n' "$LISTCMD" | $LOW bash -s) || { say "list: blx04's side failed"; continue; }
  R=$(printf '%s\n' "$LISTCMD" | timeout 300 $SSH $BOX "cd $N && $LOW bash -s") || { say "list: the box's side failed"; sleep 20; continue; }
  [ "$L" = "$R" ] && { ok=1; break; }
  say "list: the two sides differ after try $try ($(diff <(echo "$L") <(echo "$R") | grep -c '^[<>]') lines)"
done
[ -n "$ok" ] || { say "STAGE_FAIL: no whole copy after 3 tries; $N stays"; exit 5; }
say "copied: $(awk '$1 == "f" { n++; s += $2 } END { printf "%d files, %.1f G", n, s / 1073741824 }' <<< "$L")"
SUMCMD='{ ls build_Release/lib/*.so* ttnn/ttnn/_ttnn*.so 2> /dev/null | LC_ALL=C sort | xargs sha256sum; } | sha256sum | cut -c1-16'
A=$(cd $SRC && $LOW bash -c "$SUMCMD"); B=$(timeout 300 $SSH $BOX "cd $N && $LOW bash -c '$SUMCMD'")
[ -n "$A" ] && [ "$A" = "$B" ] || { say "STAGE_FAIL: the libraries' sha256 differ (blx04 $A, box ${B:-unread}); $N stays"; exit 6; }
# the import check with the chips hidden (CPU only), the box's venv
timeout 300 $SSH $BOX "cd $T/tmp && $LOW env -i PATH=$T/venv/bin:/usr/bin:/bin HOME=$T/tmp TT_VISIBLE_DEVICES= TT_METAL_HOME=$N \
  LD_LIBRARY_PATH=$N/build_Release/lib PYTHONPATH=$N/ttnn:$N/tools PYTHONDONTWRITEBYTECODE=1 \
  timeout 240 $T/venv/bin/python -c 'import torch, ttnn; print(\"IMPORT ok\", ttnn.__file__)'" 2>&1 | tail -n 3 | cut -c1-300 | tee /dev/stderr | grep -q "IMPORT ok" \
  || { say "STAGE_FAIL: import ttnn failed on the box; $N stays"; exit 6; }
timeout 60 $SSH $BOX "test ! -e $F && mv $N $F && date > $T/DONE-build-$K" || { say "STAGE_FAIL: the rename or the marker failed"; exit 6; }
say "libraries sha256 $A on both sides"
say "STAGED build-$K"
