#!/bin/bash
# t924, project host side: stage what job924.sh needs on one lane (FastH3's own folder there). No device, no lock.
# Made from t1663/stage1663.sh: the route carries about 3.8 MB/s and drops now and then, so every call retries, the
# tree of head 606bbb2b9876 goes as a checksum diff against the lane's tree-a29b7b89691c, and the 6.47 GB weights
# file is fetched on the box itself (box924.sh, public Hugging Face, no token) and judged by its sha256.
# Staged under <lane folder>: tree-606bbb2b9876/, bin/job924.sh, bin/box924.sh, t924/in (drivers), t924/ref (the
# reduced CPU reference), t924/lat/c14_s0.pt, t924/weights/; t924/DONE-stage924 marks all of it whole.
#   stage924.sh c21u08|d30u08      ends with STAGE924 OK or STAGE924 FAILED
set -u
case ${1:-} in c21u08|d30u08) ;; *) echo "usage: stage924.sh c21u08|d30u08"; exit 2 ;; esac
BOX=yyz2-$1; T=/mnt/raid/smarton/fasth3-$1
G=/home/smarton/fasth3/tt-metal; H=$G/tt-project/t924
K=a29b7b89691c; S=/home/smarton/fasth3/data/t924/stage
R=/home/smarton/fasth3/data/t924/ref-small; LAT=/home/smarton/fasth3/data/t792/lat/c14_s0.pt
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15)
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "ssh -o BatchMode=yes -o ConnectTimeout=15")
say() { echo "$(TZ=America/Toronto date +%H:%M:%S) $*"; }
die() { say "STAGE924 FAILED ($1): $*"; exit 1; }
rs() {  # rs <what> <rsync args...>: up to 30 tries 15 s apart; rsync resumes
  local what=$1 i rc=1; shift
  for i in $(seq 30); do "${RS[@]}" "$@"; rc=$?; [ $rc = 0 ] && return 0; say "$what: rsync try $i rc=$rc"; sleep 15; done
  return $rc
}
on() {  # on <remote command>: again only when ssh itself failed (255)
  local i rc=255
  for i in $(seq 30); do "${SSH[@]}" $BOX "$1" < /dev/null; rc=$?; [ $rc = 255 ] || return $rc; sleep 15; done
  return 255
}
C=$(git -C $G rev-parse '606bbb2b9876^{commit}') || die "no commit 606bbb2b9876 here"
TREE=tree-${C:0:12}
[ -e /home/smarton/fasth3/data/builds/$K/build_Release/lib ] || die "no build $K here"
git -C $G diff --quiet $K $C -- ttnn tt_metal || die "the head differs from build $K in ttnn or tt_metal"
[ -e $R/done ] && [ -e $R/idx.pt ] && [ -e $LAT ] || die "no reduced reference or latent here"
mkdir -p $S/in || die mkdir
(  # the part on this host, one lane's call at a time
  flock 7
  if [ ! -e $S/$TREE/COMMIT ]; then
    mkdir -p $S/$TREE
    nice -n 19 git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | nice -n 19 tar -x -C $S/$TREE || exit 1
    echo $K > $S/$TREE/BUILD; echo $C > $S/$TREE/COMMIT
  fi
  cp -p $H/drive924.py $H/drive_flash924.py $H/fasth3_ab.py $S/in/ || exit 1
  cd $S/in && sha256sum drive924.py drive_flash924.py fasth3_ab.py > SHA256SUMS
) 7> $S/lock || die "tree archive or driver copies"
on "test -e $T/tree-$K/COMMIT && test -e $T/DONE-build-$K && mkdir -p $T/t924/in $T/t924/ref $T/t924/lat $T/t924/rows $T/out/t924l $T/out/t924v $T/bin $T/tmp" \
  || die "the lane has no tree-$K or build-$K"
rs scripts $H/job924.sh $H/box924.sh $BOX:$T/bin/ || die "rsync scripts"
on "test -e $T/t924/DONE-weights || { nohup setsid $T/bin/box924.sh > $T/tmp/box924.log 2>&1 < /dev/null & }" || die "start of the fetch on the box"
say "the weights fetch runs on the box; the copies start"
rs tree -c --delete --copy-dest=$T/tree-$K $S/$TREE/ $BOX:$T/$TREE/ || die "rsync tree"
rs drivers --delete $S/in/ $BOX:$T/t924/in/ || die "rsync drivers"
rs latent $LAT $BOX:$T/t924/lat/ || die "rsync latent"
rs reference --delete $R/ $BOX:$T/t924/ref/ || die "rsync reference"
say "copies done; waiting for the weights"
for i in $(seq 120); do  # at most 60 min
  line=$(on "test -e $T/t924/DONE-weights && echo MARK; tail -n 2 $T/tmp/box924.log | cut -c1-200")
  case $line in
  *MARK*) break ;;
  *WEIGHTS_BAD*|*'no lane folder'*) die "fetch on the box: $(echo "$line" | tr '\n' ' ')" ;;
  esac
  [ $((i % 6)) = 0 ] && say "fetch: $(on "du -sh $T/t924/weights 2> /dev/null | cut -f1")"
  sleep 30
done
on "cd $T/t924/in && sha256sum -c --quiet SHA256SUMS && test -e $T/t924/ref/done && test -e $T/t924/ref/idx.pt && test -e $T/t924/lat/c14_s0.pt \
  && test -e $T/t924/DONE-weights && test -e $T/$TREE/models/tt_dit/models/vae/sol_h3/decoder_sol_h3.py && touch $T/t924/DONE-stage924 \
  && cut -c1-12 $T/$TREE/COMMIT && tail -n 1 $T/tmp/box924.log && df -h --output=avail $T | tail -n 1" || die "the check on the box"
say "STAGE924 OK $1"
