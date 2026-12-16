#!/bin/bash
# t1999, blx04 side: stage ErosMax on FastH3's broker lane on yyz2-c21u08. Files only: opens no device, no sudo;
# reads blx04's ErosMax files and changes none. Ledger entry 11197 (yyz2-c21u08).
# Usage: stage1999.sh build | tree | check | weights | weights-lane | leaf | all
# all = (build, tree, check) beside weights. weights fetches v1t on the box from its public source (sha256 against
# blx04's file); weights-lane copies it from blx04 through the copy lane instead.
# Disk rule (message id 6345): /mnt/raid keeps 200 G free; a copy that would leave under 205 GiB is not started (exit 4).
# Exit: 4 disk rule, 5 ssh or box step failed, 6 a blx04 input is not as expected, 7 rsync failed (rerun resumes).
set -uo pipefail
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08
D=/home/smarton/fasth3/data/t1999
SRC=/home/sulphur/models/v1
V1T_BYTES=40222982712
K=91b739f8f40b; B0=/home/smarton/fasth3/data/builds/$K
C=b8e76868a126399105c3dbf92aff1208c0354efb; W12=tree-${C:0:12}
LEAF=comfy_pruned_v1t_40222982712_resident_adaln
LEAF0=/home/smarton/fasth3/data/t1707/eros/dit_cache/minimax-h3/$LEAF
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
GIB=1073741824
mkdir -p $D
say() { echo "stage1999 $(TZ=America/Los_Angeles date '+%H:%M:%S %Z'): $*"; }
free_b() { $SSH $BOX "df --output=avail -B1 /mnt/raid | tail -n 1" | tr -d ' '; }
room() {  # room <bytes the copy adds>
  local f; f=$(free_b) || { say "ssh failed reading df"; exit 5; }
  [[ $f =~ ^[0-9]+$ ]] || { say "df gave '$f'"; exit 5; }
  local left=$(( (f - $1) / GIB ))
  say "room: $((f / GIB)) GiB free, the copy adds $(( $1 / GIB )) GiB, leaves $left GiB"
  [ $left -ge 205 ] || { say "STOP disk rule: the copy would leave $left GiB, under 205"; exit 4; }
}
boxcpu() {  # a CPU-only command on the box: the shared cpu lock only to start, 5 minutes at most; then no lock, nice 19
  ttp lock --cpu $BOX --timeout 300 -- $SSH $BOX "$1"; local rc=$?
  if [ $rc = 75 ]; then say "cpu lock not given within 5 min: running without it at nice 19"; $SSH $BOX "$1"; rc=$?; fi
  return $rc
}
minutes() { local s=$(( $(date +%s) - $2 )); echo "MINUTES $1 $(( (s + 30) / 60 )) ($s s)" | tee -a $D/minutes.txt; }
shas() { grep -aE '^[0-9a-f]{64}  ' | sed -E 's#  .*/#  #'; }

build() {
  if $SSH $BOX "test -e $T/DONE-build-$K"; then say "build $K is there: $($SSH $BOX "head -c 200 $T/DONE-build-$K")"; return 0; fi
  [ -e $B0/ttnn/ttnn/_ttnn.so ] || { say "no finished build $B0"; exit 6; }
  room $(( 4 * GIB ))
  local t0; t0=$(date +%s)
  nice -n 19 ionice -c3 rsync -a --partial -z --compress-choice=zstd --rsync-path="nice -n 19 ionice -c2 -n7 rsync" -e "$SSH" \
    --exclude=CMakeFiles --exclude=/.git --exclude=/.cpmcache --exclude=/tech_reports --exclude=/docs --exclude=/tt-train \
    --exclude=/models --exclude=/tests --exclude=/tt-project --exclude=/build_Release/_deps \
    --exclude=/build_Release/CMakeFiles --exclude='__pycache__' --link-dest=../build-a29b7b89691c \
    $B0/ $BOX:$T/build-$K/ || { say "rsync of the build failed, rc $?"; exit 7; }
  minutes build $t0
  local line="$C (the ltx-rt tip of 2026-12-16 12:10 PST) on blx04's build of key $K (made there by fasth3-build at nice 19), copied from blx04 by task 1999, not compiled on this box, sent $(TZ=America/Toronto date '+%Y-%m-%d %H:%M EST')"
  $SSH $BOX "cd $T/build-$K && ls ttnn/ttnn/_ttnn.so && ls build_Release/lib | head -n 3 && du -sh . | cut -f1 && echo \"$line\" > $T/DONE-build-$K.new && mv $T/DONE-build-$K.new $T/DONE-build-$K" || { say "build not complete on the box"; exit 5; }
}

tree() {
  local W=$D/$W12
  if [ ! -s $W/COMMIT ]; then
    rm -rf $W.new; mkdir -p $W.new
    nice -n 19 git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | nice -n 19 tar -x -C $W.new || { say "git archive failed"; exit 6; }
    echo $C > $W.new/COMMIT; mv $W.new $W
  fi
  nice -n 19 rsync -a --partial --link-dest=../tree-77a54c85f2b5 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" \
    $W/ $BOX:$T/$W12/ || { say "rsync of the tree failed, rc $?"; exit 7; }
  say "tree on the box: $($SSH $BOX "cat $T/$W12/COMMIT")"
}

check() {  # the lane's own import check of a build with a staged tree: CPU only, the chips hidden
  boxcpu "cd $T && bin/build1593.sh check $K $W12"; local rc=$?
  say "import check rc $rc"; [ $rc = 0 ] || exit 5
}

lane_v1t() {  # the copy from blx04 through the shared copy lane (one slot, 2000 KB/s: 5.6 h or more for v1t)
  # --inplace: a resumed copy writes no second 37 GiB file beside the first
  nice -n 19 ionice -c3 rsync -a --partial --inplace --rsync-path="nice -n 19 ionice -c2 -n7 rsync" -e "$SSH" \
    $SRC/v1t.safetensors $BOX:$T/models/erosmax-v1/v1t.safetensors || { say "rsync of v1t failed, rc $?"; exit 7; }
}

fetch_v1t() {  # fetch_v1t <sha256>: the same file from its public source, fetched on the box with no token (fetch1999.sh)
  $SSH $BOX "mkdir -p $T/t1999 && cat > $T/t1999/fetch.sh.new && mv $T/t1999/fetch.sh.new $T/t1999/fetch.sh" < $P/t1999/fetch1999.sh || { say "ssh failed staging fetch.sh"; exit 5; }
  # the fetch runs on the box by itself (a second start while one runs does nothing); this side only reads its rc
  $SSH $BOX "cd $T/t1999 && (setsid nohup flock -n fetch.lock bash -c 'rm -f fetch.rc; bash fetch.sh $1 > fetch.log 2>&1; echo \$? > fetch.rc' > /dev/null 2>&1 < /dev/null &); echo started" || { say "ssh failed starting the fetch"; exit 5; }
  local bad=0 out rc
  while :; do
    sleep 60
    if out=$($SSH $BOX "cat $T/t1999/fetch.rc 2> /dev/null || echo run; du -sb $T/models/erosmax-v1 | cut -f1; tail -n 1 $T/t1999/fetch.log 2> /dev/null | tr '\r' '\n' | tail -n 1 | cut -c1-200" 2>&1); then bad=0
    else bad=$((bad + 1)); [ $bad -lt 2 ] && continue; say "ssh failed twice in a row while the fetch runs on the box (it goes on there): $out"; exit 5; fi
    echo "$(TZ=America/Los_Angeles date '+%H:%M:%S %Z') $(tr '\n' ' ' <<< "$out")" > $D/fetch-progress.txt
    rc=$(head -n 1 <<< "$out")
    [ "$rc" = run ] && continue
    say "fetch on the box ended, rc $rc: $(tail -n 1 <<< "$out")"
    [ "$rc" = 0 ]; return
  done
}

weights() {
  if [ ! -s $D/sha-blx04.txt ]; then
    say "sha256 of v1t and the upscaler on blx04"
    $P/harness/bin/fasth3-cpu sha256sum $SRC/v1t.safetensors $SRC/upscaler.safetensors | shas > $D/sha-blx04.new
    [ "$(wc -l < $D/sha-blx04.new)" = 2 ] || { say "sha256 on blx04 failed"; exit 6; }
    mv $D/sha-blx04.new $D/sha-blx04.txt
  fi
  cat $D/sha-blx04.txt
  local want got; want=$(awk '$2 == "v1t.safetensors" {print $1}' $SRC/SHA256SUMS); got=$(awk '$2 == "v1t.safetensors" {print $1}' $D/sha-blx04.txt)
  [ -n "$got" ] && [ "$got" = "$want" ] || { say "v1t on blx04 is $got, its SHA256SUMS says $want"; exit 6; }
  if $SSH $BOX "test -e $T/models/erosmax-v1/DONE-v1t"; then say "v1t is on the box"; return 0; fi
  local have; have=$($SSH $BOX "stat -c %s $T/models/erosmax-v1/v1t.safetensors 2> /dev/null || echo 0") || { say "ssh failed"; exit 5; }
  [[ $have =~ ^[0-9]+$ ]] || { say "stat gave '$have'"; exit 5; }
  [ $have -ge $V1T_BYTES ] || room $(( V1T_BYTES - have ))
  $SSH $BOX "mkdir -p $T/models/erosmax-v1" || exit 5
  local t0; t0=$(date +%s)
  if [ $have -ge $V1T_BYTES ]; then say "v1t has its full size on the box: no transfer"
  elif [ "${LANE_COPY:-0}" = 1 ]; then lane_v1t
  else fetch_v1t "$got" || { say "public fetch failed: v1t goes through the copy lane instead"; $SSH $BOX "rm -rf $T/models/erosmax-v1/hf"; lane_v1t; }
  fi
  minutes v1t $t0
  boxcpu "nice -n 19 ionice -c3 sha256sum $T/models/erosmax-v1/v1t.safetensors $T/models/upscaler/upscaler.safetensors" | shas > $D/sha-box.new
  [ "$(wc -l < $D/sha-box.new)" = 2 ] || { say "sha256 on the box failed"; exit 5; }
  mv $D/sha-box.new $D/sha-box.txt; cat $D/sha-box.txt
  [ "$(awk '$2 == "v1t.safetensors" {print $1}' $D/sha-box.txt)" = "$got" ] || { say "v1t differs on the box"; exit 5; }
  local u0 u1; u0=$(awk '$2 == "upscaler.safetensors" {print $1}' $D/sha-blx04.txt); u1=$(awk '$2 == "upscaler.safetensors" {print $1}' $D/sha-box.txt)
  if [ "$u0" = "$u1" ]; then
    say "upscaler: the lane's file equals blx04's ($u0): a link beside v1t"
    $SSH $BOX "cd $T/models/erosmax-v1 && ln -sfn ../upscaler/upscaler.safetensors upscaler.safetensors" || exit 5
  else
    say "upscaler: the lane's file ($u1) differs from blx04's ($u0): copying blx04's beside v1t"
    nice -n 19 rsync -a --partial -e "$SSH" $SRC/upscaler.safetensors $BOX:$T/models/erosmax-v1/upscaler.safetensors || exit 7
    [ "$($SSH $BOX "sha256sum $T/models/erosmax-v1/upscaler.safetensors" | cut -c1-64)" = "$u0" ] || { say "upscaler differs on the box"; exit 5; }
  fi
  $SSH $BOX "cd $T/models/erosmax-v1 && printf '%s  v1t.safetensors\n%s  upscaler.safetensors\n' $got $u0 > SHA256SUMS && touch DONE-v1t && ls -l" || exit 5
  say "free after the weights: $(( $(free_b) / GIB )) GiB"
}

leaf() {  # the ErosMax DiT cache leaf (38.6 GiB): only when the disk rule leaves room for it
  if $SSH $BOX "test -e $T/DONE-erosmax-leaf"; then say "the leaf is on the box"; return 0; fi
  [ -d $LEAF0 ] || { say "no leaf $LEAF0"; exit 6; }
  local b have; b=$(find -L $LEAF0 -type f -printf '%s\n' | awk '{s += $1} END {print s}')
  have=$($SSH $BOX "du -sb $T/cache/dit/minimax-h3/$LEAF 2> /dev/null | cut -f1") || { say "ssh failed"; exit 5; }
  [[ ${have:-0} =~ ^[0-9]+$ ]] || have=0
  [ ${have:-0} -ge $b ] || room $(( b - ${have:-0} ))
  $SSH $BOX "mkdir -p $T/cache/dit/minimax-h3/$LEAF" || exit 5
  local t0; t0=$(date +%s)
  nice -n 19 ionice -c3 rsync -a -L --partial --inplace --rsync-path="nice -n 19 ionice -c2 -n7 rsync" -e "$SSH" \
    $LEAF0/ $BOX:$T/cache/dit/minimax-h3/$LEAF/ || { say "rsync of the leaf failed, rc $?"; exit 7; }
  minutes leaf $t0
  # one hash over the sorted per-file sha256 list, on both sides
  local m0 m1 cmd='find -L . -type f | LC_ALL=C sort | xargs -d "\n" sha256sum | sha256sum | cut -c1-64'
  m0=$(cd $LEAF0 && $P/harness/bin/fasth3-cpu bash -c "$cmd" | grep -aE '^[0-9a-f]{64}$')
  m1=$(boxcpu "cd $T/cache/dit/minimax-h3/$LEAF && nice -n 19 ionice -c3 bash -c '$cmd'" | grep -aE '^[0-9a-f]{64}$')
  echo "leaf manifest blx04 $m0 box $m1 bytes $b" | tee $D/leaf-manifest.txt
  [ -n "$m0" ] && [ "$m0" = "$m1" ] || { say "the leaf differs on the box"; exit 5; }
  $SSH $BOX "echo '$LEAF $m0 bytes $b' > $T/DONE-erosmax-leaf" || exit 5
  say "free after the leaf: $(( $(free_b) / GIB )) GiB"
}

case ${1:?build, tree, check, weights, leaf or all} in
build) build ;; tree) tree ;; check) check ;; weights) weights ;; leaf) leaf ;;
weights-lane) LANE_COPY=1 weights ;;
all) ( build; tree; check; say "BT_DONE" ) & p1=$!; ( weights; say "WEIGHTS_DONE" ) & p2=$!
  wait $p1; r1=$?; wait $p2; r2=$?; say "ALL_END build+tree+check rc $r1, weights rc $r2"
  [ $r1 = 0 ] || exit $r1; exit $r2 ;;
*) echo "build, tree, check, weights, weights-lane, leaf or all"; exit 2 ;;
esac
