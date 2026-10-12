#!/bin/bash
# t446 host setup on blx01 (no device): lean release build of PR 60209 head 2981ef5d2a9 under /var/tmp/fasth3/t446/pr.
# CPU-only; build runs under ionice -c3 nice. Writes $D/setup.rc (0 = ok). Run detached.
set -eo pipefail
F=/var/tmp/fasth3; D=$F/t446; R=$F/t48; W=$D/pr; C=2981ef5d2a9a41394689f68197d90e6ddea711c4
trap 'echo $? > $D/setup.rc' EXIT
mkdir -p $D/tmp; rm -f $D/setup.rc
export HOME=$F/home XDG_CACHE_HOME=$F/home/.cache TMPDIR=$D/tmp
echo "[setup] start $(date -u '+%F %T') UTC df /: $(df -h / | tail -1)"
use=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$use" -le 88 ] || { echo "df / $use% > 88%"; exit 5; }
gb=$(timeout 300 du -sxBG $F 2>/dev/null | cut -f1 | tr -dc 0-9); echo "[setup] $F ${gb}G"
[ "${gb:-0}" -le 440 ] || { echo "$F ${gb}G > 440G"; exit 5; }
if [ ! -e $W/ttnn/ttnn/_ttnn.so ]; then
  ionice -c3 nice -n 10 git -C $R fetch -q origin ttp/ltx23-main-pr
  [ -d $W ] || git -C $R worktree add -q --detach $W $C
  cd $W; [ "$(git rev-parse HEAD)" = $C ]
  ionice -c3 nice -n 10 git submodule update --init --recursive -q
  source $R/python_env/bin/activate
  ionice -c3 nice -n 10 ./build_metal.sh --release
  find $W/build_Release -name '*.o' -delete
  rm -rf $W/.cpmcache
  deactivate
fi
test -e $W/ttnn/ttnn/_ttnn.so
echo "[setup] pr $(git -C $W rev-parse HEAD) $(du -sh $W | cut -f1)"
echo "[setup] done $(date -u '+%F %T') UTC df /: $(df -h / | tail -1)"
