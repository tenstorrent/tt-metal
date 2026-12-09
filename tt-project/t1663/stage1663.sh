#!/bin/bash
# t1663: stage what arm lxr-fl needs on lane yyz2-d30u08 (FastH3's own folder there). No device, no lock needed.
# The route to the lane drops now and then and carries about 3.8 MB/s (task 1588), so: every call retries, the tree
# goes as a checksum diff against the lane's tree-a29b7b89691c, transformer_ref (62 G) is fetched on the box from
# public Hugging Face and judged by blx04's sha256 list, only the adapter (1.4 G) is copied, and the converted leaf
# is built on the box by the job (T1663_BUILD=1).
#   stage1663.sh small     tree of the tip, ex4 inputs, sums lists, box1663.sh
#   stage1663.sh big       the adapter (copy) and transformer_ref (fetch on the box), checked; ends with STAGE1663 OK
#   stage1663.sh scripts   job1663.sh and drive1663.py (again before each job)
#   stage1663.sh all       small, scripts, big
set -u
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
G=/home/smarton/fasth3/tt-metal; H=$G/tt-project/t1663
C=c1c2bd5c8ad3c0e59deacc8f1fcaf769ed0edace; K=a29b7b89691c; TREE=tree-${C:0:12}
S=/home/smarton/fasth3/data/t1663/stage
M=/home/smarton/models/minimax-h3; A=/home/smarton/models/lightx2v-h3-turbo
AD=minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
EX=/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15)
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "ssh -o BatchMode=yes -o ConnectTimeout=15")
say() { echo "$(TZ=America/Toronto date +%H:%M:%S) $*"; }
die() { say "STAGE1663 FAILED: $*"; exit 1; }
rs() {  # rs <what> <rsync args...>: up to 30 tries 15 s apart; rsync resumes
  local what=$1 i rc=1; shift
  for i in $(seq 30); do "${RS[@]}" "$@"; rc=$?; [ $rc = 0 ] && return 0; say "$what: rsync try $i rc=$rc"; sleep 15; done
  return $rc
}
on() {  # on <remote command>: again only when ssh itself failed (255)
  local i rc=255
  for i in $(seq 30); do "${SSH[@]}" $BOX "$1"; rc=$?; [ $rc = 255 ] || return $rc; sleep 15; done
  return 255
}

small() {
  [ -e /home/smarton/fasth3/data/builds/$K/.fh-build-ok ] || die "no finished build $K here"
  git -C $G diff --quiet $K $C -- ttnn tt_metal || die "the tip differs from build $K in ttnn or tt_metal"
  mkdir -p $S/$TREE $S/in/t1663 || die mkdir
  if [ ! -e $S/$TREE/COMMIT ]; then
    nice -n 19 git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | nice -n 19 tar -x -C $S/$TREE || die "git archive"
    echo $K > $S/$TREE/BUILD; echo $C > $S/$TREE/COMMIT
  fi
  cp -p $EX/first.jpg $EX/last.jpg $EX/prompt.txt $S/in/t1663/ || die "ex4 inputs"
  (cd $S/in/t1663 && sha256sum first.jpg last.jpg prompt.txt > SHA256SUMS.in) || die sums
  (cd $M && grep '  \./transformer_ref/' SHA256SUMS) > $S/in/t1663/SHA256SUMS.transformer_ref || die "sums of transformer_ref"
  [ "$(wc -l < $S/in/t1663/SHA256SUMS.transformer_ref)" = 16 ] || die "expected 16 sums of transformer_ref"
  (cd $A && sha256sum $AD) > $S/in/t1663/SHA256SUMS.adapter || die "sum of the adapter"
  on "test -e $T/tree-$K/COMMIT && test -e $T/DONE-build-$K && mkdir -p $T/in/t1663 $T/out/t1663 $T/bin $T/tmp" || die "the lane has no tree-$K or build-$K"
  rs tree -c --delete --copy-dest=$T/tree-$K $S/$TREE/ $BOX:$T/$TREE/ || die "rsync tree"
  rs inputs $S/in/t1663/ $BOX:$T/in/t1663/ || die "rsync inputs"
  rs box1663.sh $H/box1663.sh $BOX:$T/bin/ || die "rsync box1663.sh"
  on "cd $T/in/t1663 && sha256sum -c --quiet SHA256SUMS.in && cat $T/$TREE/COMMIT && find $T/$TREE -type f | wc -l" || die "check on the box"
  say "STAGE1663 SMALL OK ($(find $S/$TREE -type f | wc -l) tree files here)"
}

scripts() {
  for f in job1663.sh drive1663.py; do [ -e $H/$f ] || die "no $H/$f"; done
  rs scripts $H/job1663.sh $BOX:$T/bin/ || die "rsync job1663.sh"
  rs scripts $H/drive1663.py $BOX:$T/in/t1663/ || die "rsync drive1663.py"
  on "cd $T && sha256sum bin/job1663.sh in/t1663/drive1663.py | cut -c1-16,65-" || die "scripts on the box"
  say "STAGE1663 SCRIPTS OK $(cd $H && sha256sum job1663.sh drive1663.py | cut -c1-16 | tr '\n' ' ')"
}

big() {
  on "test -e $T/DONE-ref1663 || { nohup setsid $T/bin/box1663.sh ref > $T/tmp/box1663.log 2>&1 < /dev/null & }" || die "start of the fetch on the box"
  say "the fetch of transformer_ref runs on the box; the adapter copy starts"
  on "mkdir -p $T/models/lightx2v-h3-turbo" || die mkdir
  rs adapter $A/$AD $BOX:$T/models/lightx2v-h3-turbo/ || die "rsync adapter"
  on "cd $T/models/lightx2v-h3-turbo && nice -n 19 sha256sum -c --quiet $T/in/t1663/SHA256SUMS.adapter" || die "the adapter's sha256 on the box"
  say "adapter: copied, sha256 equal"
  local i line
  for i in $(seq 120); do  # at most 60 min
    line=$(on "test -e $T/DONE-ref1663 && echo MARK; tail -n 2 $T/tmp/box1663.log | cut -c1-200")
    case $line in
    *MARK*) break ;;
    *REF_BAD*|*box1663:*) die "fetch on the box: $(echo "$line" | tr '\n' ' ')" ;;
    esac
    [ $((i % 6)) = 0 ] && say "fetch: $(on "du -sh $T/models/minimax-h3/transformer_ref 2> /dev/null | cut -f1")"
    sleep 30
  done
  on "test -e $T/DONE-ref1663 && touch $T/DONE-stage1663 && tail -n 2 $T/tmp/box1663.log && df -h --output=avail $T | tail -n 1" || die "no DONE-ref1663 after the wait"
  say "STAGE1663 OK"
}

case ${1:-all} in
small) small ;;
scripts) scripts ;;
big) big ;;
all) small; big ;;
*) echo "stage1663.sh small|scripts|big|all"; exit 2 ;;
esac
