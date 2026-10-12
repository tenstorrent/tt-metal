#!/bin/bash
# t428 host setup on blx01 (no device): lean release builds of the A/B arms under /var/tmp/fasth3/t428.
#   setup428.sh pair1  -> main (origin/main 3ba039aee20) + t48 (ttp/t48-ltx25-integrated 1c5a2127400)
#   setup428.sh pair2  -> removes the t48 tree and its JIT cache, then builds pr (PR 60209 head 2981ef5d2a9)
# CPU-only; builds run under ionice -c3 nice. Writes $D/setup-<stage>.rc (0 = ok). Run detached.
set -eo pipefail
S=${1:?pair1|pair2}; F=/var/tmp/fasth3; D=$F/t428; R=$F/t48
trap 'echo $? > $D/setup-$S.rc' EXIT
mkdir -p $D/tmp; rm -f $D/setup-$S.rc
export HOME=$F/home XDG_CACHE_HOME=$F/home/.cache TMPDIR=$D/tmp
cap() {  # / at most 88% used, project data under /var/tmp/fasth3 at most 450G
  use=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$use" -le 88 ] || { echo "df / $use% > 88%"; exit 5; }
  gb=$(timeout 300 du -sxBG $F | cut -f1 | tr -dc 0-9); echo "[setup] $F ${gb}G, / $use%"
  [ "${gb:-0}" -le ${CAPG:-440} ] || { echo "$F ${gb}G > ${CAPG:-440}G"; exit 5; }
}
build() {  # build <name> <full sha>
  local W=$D/$1 C=$2
  if [ ! -e $W/ttnn/ttnn/_ttnn.so ]; then
    cap
    [ -d $W ] || git -C $R worktree add -q --detach $W $C
    cd $W; [ "$(git rev-parse HEAD)" = $C ]
    ionice -c3 nice -n 10 git submodule update --init --recursive -q
    source $R/python_env/bin/activate
    ionice -c3 nice -n 10 ./build_metal.sh --release
    find $W/build_Release -name '*.o' -delete
    rm -rf $W/.cpmcache  # build-only sources (3.4G); lean trees t420/b, t421/b run without it
    deactivate
  fi
  test -e $W/ttnn/ttnn/_ttnn.so
  echo "[setup] $1 $(git -C $W rev-parse HEAD) $(du -sh $W | cut -f1)"
}
echo "[setup] $S start $(date -u '+%F %T') UTC df /: $(df -h / | tail -1)"
ionice -c3 nice -n 10 git -C $R fetch -q origin main ttp/t48-ltx25-integrated ttp/ltx23-main-pr
case $S in
  pair1)
    build main 3ba039aee20b946489dd863e5f04f808d072f8a9
    build t48 1c5a2127400ecf94c95c5dcf5f35e9307efa9ebf;;
  pair2)
    if [ -d $D/t48 ]; then git -C $R worktree remove --force $D/t48; fi
    rm -rf $D/jit-t48
    CAPG=446 build pr 2981ef5d2a9a41394689f68197d90e6ddea711c4;;
  *) echo "bad stage $S"; exit 2;;
esac
echo "[setup] $S done $(date -u '+%F %T') UTC df /: $(df -h / | tail -1)"
