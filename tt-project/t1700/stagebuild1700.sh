#!/bin/bash
# t1700, blx04 side: puts blx04's finished build of one build key on a lane, the way t1593/tip1593.sh (copy, lines
# 34-48) put build-a29b7b89691c on yyz2-c21u08: one rsync of fasth3-build's folder, nothing compiled on the lane.
# The firmware precompile's output (tt_metal/pre-compiled) and the sfpi compiler (runtime/sfpi) are files of the
# build and travel with it; .git, .cpmcache, CMake's object folders, build_Release/_deps, models/, tests/,
# tt-project/, docs/, tech_reports/ and tt-train/ stay on blx04. The kernel cache is no part of a build: the first
# device job of a new build compiles its kernels cold.
# Usage: stagebuild1700.sh <lane alias> <lane folder> <build key>
#   ttp detach stageb1700 --idle-ok "copies a build to the lane" -- tt-project/t1700/stagebuild1700.sh \
#     yyz2-c21u08 /mnt/raid/smarton/fasth3-c21u08 ee42344e8464
# Steps: the source is finished (<build>/.fh-build-ok, the file fasth3-build writes last and reads to say `reused`)
# -> rsync into <lane folder>/build-<key>.new -> the file list (type, size, name) equal on both sides -> sha256 of
# ttnn/ttnn/_ttnn.so and of every library file in build_Release/lib equal -> `import torch, ttnn` with the lane's
# venv, the chips hidden (TT_VISIBLE_DEVICES empty, as t1593/box1593.sh check) -> rename to build-<key> -> the
# marker DONE-build-<key>. A second run with the marker there prints STAGED and exits 0; a run after a broken one
# takes up the .new folder where it stopped.
# CPU and disk only: no device, no chip, no sudo, no lane lock (the earlier copies to the yyz2 lanes held none:
# t1593/stage1593.sh:3, t1588/stage1588.sh:3). On the lane it writes only inside the lane folder; on blx04 only its
# own lock file under /home/smarton/fasth3/data/t1700. The lane side runs at nice 19; the import check on 8 CPUs.
# yyz2-d30u08 is refused.
# Exit: 0 staged (last line `STAGED <lane> build-<key>`), 2 usage, 3 the source build is not finished, 4 the lane
# did not answer or is refused (not ours, no venv, older glibc, under 60 G free, a build-<key> without its marker),
# 5 the copy failed, 6 a check failed (the .new folder stays, no marker), 75 another run is staging the same build.
set -uo pipefail
[ $# = 3 ] || { echo "usage: stagebuild1700.sh <lane alias> <lane folder> <build key>"; exit 2; }
BOX=$1; T=$2; K=$3
case $BOX in ''|-*|*[!A-Za-z0-9_.-]*) echo "stagebuild1700: not a lane alias: '$BOX'"; exit 2 ;; esac
[[ $K =~ ^[0-9a-f]{12}$ ]] || { echo "stagebuild1700: a build key is 12 hex digits, not '$K'"; exit 2; }
case $T in
/*fasth3-[a-z0-9]*) ;;
*) echo "stagebuild1700: the lane folder is an absolute path with a fasth3-<lane> part, not '$T'"; exit 2 ;;
esac
case $T in *..*|*//*|*/|*[!A-Za-z0-9_./-]*) echo "stagebuild1700: not a safe lane folder: '$T'"; exit 2 ;; esac
case $BOX$T in *d30u08*) echo "stagebuild1700: yyz2-d30u08 is refused: this script stages no build there"; exit 2 ;; esac

SRC=/home/smarton/fasth3/data/builds/$K; D=/home/smarton/fasth3/data/t1700
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
LOW="nice -n 19 ionice -c2 -n7"  # lane side: best-effort io 7, not the idle class (t1593/stage1593.sh:56)
CPUS=8-15                         # the import check's CPUs on the lane (t1593/box1593.sh:7)
MINFREE=60                        # G free in the lane folder, or nothing is sent
N=$T/build-$K.new
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') stagebuild1700: $*"; }
now() { TZ=America/Toronto date '+%Y-%m-%d %H:%M EST'; }

mkdir -p $D || { say "cannot make $D"; exit 2; }
exec 8> $D/stagebuild-$BOX-$K.lock
flock -n 8 || { say "another run is staging build-$K to $BOX (it holds $D/stagebuild-$BOX-$K.lock)"; exit 75; }
CH=
trap 'say "stopped by a signal; $N stays for the next run"; [ -z "$CH" ] || kill -TERM $CH 2> /dev/null; exit 143' TERM INT

# 1. the lane, read only
PR=$($SSH $BOX bash -s -- $T $K <<'EOF'
T=$1; K=$2
yn() { if "$@" 2> /dev/null; then echo 1; else echo 0; fi; }
echo "host=$(hostname -s)"
echo "ready=$(yn test -e $T/READY)"
echo "marker=$(yn test -e $T/DONE-build-$K)"
echo "so=$(yn test -s $T/build-$K/ttnn/ttnn/_ttnn.so)"
echo "final=$(yn test -e $T/build-$K)"
echo "new=$(yn test -e $T/build-$K.new)"
echo "venv=$(yn test -x $T/venv/bin/python -a -e $T/DONE-venv)"
echo "glibc=$(getconf GNU_LIBC_VERSION 2> /dev/null | awk '{print $2}')"
echo "free=$(df -BG --output=avail $T 2> /dev/null | tail -n 1 | tr -dc 0-9)"
echo "probed=1"
EOF
) || { say "the lane $BOX did not answer"; exit 4; }
val() { awk -F= -v k="$1" '$1 == k { print $2; exit }' <<< "$PR"; }
[ "$(val probed)" = 1 ] || { say "the answer of $BOX is not whole: $(tr '\n' ' ' <<< "$PR" | cut -c1-200)"; exit 4; }
H=$(val host)
case $H in *d30u08*) say "$BOX is $H: yyz2-d30u08 is refused"; exit 2 ;; esac
case $BOX in yyz2-*) case $H in *-${BOX#yyz2-}) ;; *) say "$BOX answers as $H: not that lane"; exit 4 ;; esac ;; esac
[ "$(val ready)" = 1 ] || { say "no READY file in $T on $BOX: not a lane folder of ours, nothing written"; exit 4; }
if [ "$(val marker)" = 1 ] && [ "$(val so)" = 1 ]; then
  say "$T/DONE-build-$K was there already: nothing sent"
  echo "STAGED $BOX build-$K"; exit 0
fi

# 2. the source: finished by fasth3-build's own test, at the key's commit, with its firmware precompiled
[ -e $SRC/.fh-build-ok ] || { say "SOURCE_NOT_FINISHED: no $SRC/.fh-build-ok (fasth3-build writes it last; its log is $SRC.log)"; exit 3; }
if [ -e $SRC.lock ] && ! flock -n $SRC.lock true; then say "SOURCE_NOT_FINISHED: a fasth3-build holds $SRC.lock"; exit 3; fi
for f in build_Release/lib/libtt_metal.so build_Release/lib/_ttnncpp.so ttnn/ttnn/_ttnn.so; do
  [ -s $SRC/$f ] || { say "SOURCE_NOT_FINISHED: no $SRC/$f"; exit 3; }
done
HEAD=$(git -C $SRC rev-parse HEAD 2> /dev/null) || HEAD=
case $HEAD in $K*) ;; *) say "SOURCE_NOT_FINISHED: $SRC is at commit '$HEAD', not at the key $K"; exit 3 ;; esac
[ "$(cut -d' ' -f1 $SRC/.fh-build-ok)" = $K ] || { say "SOURCE_NOT_FINISHED: $SRC/.fh-build-ok names another key: $(head -c 120 $SRC/.fh-build-ok)"; exit 3; }
[ -n "$(ls -A $SRC/tt_metal/pre-compiled 2> /dev/null | head -n 1)" ] && [ -d $SRC/runtime/sfpi ] \
  || { say "SOURCE_NOT_FINISHED: $SRC has no tt_metal/pre-compiled or no runtime/sfpi: a lane job would compile the firmware itself"; exit 3; }
say "source: $SRC, commit $HEAD, $(cat $SRC/.fh-build-ok)"

# 3. the lane's side of the copy
if [ "$(val final)" = 1 ]; then
  say "$T/build-$K is there without a whole marker (marker $(val marker), _ttnn.so $(val so)): another script's build, or a broken one. Not touched; move it away by hand, then run this again"; exit 4
fi
[ "$(val venv)" = 1 ] || { say "no venv in $T (venv/bin/python and DONE-venv): the import check cannot run, nothing sent"; exit 4; }
LG=$(getconf GNU_LIBC_VERSION 2> /dev/null | awk '{print $2}'); RG=$(val glibc)
if [ -n "$LG" ] && [ -n "$RG" ]; then
  [ "$(printf '%s\n' "$LG" "$RG" | sort -V | head -n 1)" = "$LG" ] || { say "$BOX has glibc $RG, older than blx04's $LG the build was linked against: nothing sent"; exit 4; }
else
  say "glibc not compared (blx04 '$LG', $BOX '$RG'): the import check decides"
fi
FREE=$(val free)
case $FREE in ''|*[!0-9]*) say "the free space of $T is unread: nothing sent"; exit 4 ;; esac
[ "$FREE" -ge $MINFREE ] || { say "$T has $FREE G free, under $MINFREE G: nothing sent"; exit 4; }
say "lane: $BOX ($H), glibc $RG, $FREE G free, .new folder there: $(val new)"

# 4. the copy into build-<key>.new, then the file list of both sides (the same find on both, the rsync excludes pruned)
EXC=(--exclude=CMakeFiles --exclude=/.git --exclude=/.cpmcache --exclude=/tech_reports --exclude=/docs --exclude=/tt-train
  --exclude=/models --exclude=/tests --exclude=/tt-project --exclude=/build_Release/_deps
  --exclude=/build_Release/CMakeFiles --exclude=__pycache__ --exclude=/.fh-build-ok)
read -r -d '' LISTCMD <<'EOF' || true
find . \( -name CMakeFiles -o -name __pycache__ -o -path ./.git -o -path ./.cpmcache -o -path ./tech_reports -o -path ./docs -o -path ./tt-train -o -path ./models -o -path ./tests -o -path ./tt-project -o -path ./build_Release/_deps -o -path ./.fh-build-ok \) -prune -o \( -type f -printf 'f %s %p\n' \) -o \( -type l -printf 'l %l %p\n' \) -o \( -type d -printf 'd %p\n' \) | LC_ALL=C sort
EOF
send() {  # 50 min a try at most; --partial keeps what a broken try sent
  local rc
  nice -n 19 timeout -s TERM -k 30 3000 rsync -a --partial --delete -z --compress-choice=zstd \
    --rsync-path="$LOW rsync" -e "$SSH -o ServerAliveInterval=30 -o ServerAliveCountMax=4" \
    "${EXC[@]}" $SRC/ $BOX:$N/ < /dev/null &
  CH=$!; wait $CH; rc=$?; CH=
  return $rc
}
ok=; why=5; L=; R=
for try in 1 2 3; do
  say "copy: try $try, $SRC/ to $BOX:$N/"
  send; rc=$?
  if [ $rc != 0 ]; then say "copy: rsync rc=$rc"; why=5; sleep 20; continue; fi
  L=$(cd $SRC && printf '%s\n' "$LISTCMD" | nice -n 19 bash -s) || { say "list: blx04's side failed"; why=6; continue; }
  R=$(printf '%s\n' "$LISTCMD" | $SSH $BOX "cd $N && $LOW bash -s") || { say "list: the lane's side failed"; why=6; sleep 20; continue; }
  if [ "$L" = "$R" ]; then ok=1; break; fi
  why=6
  say "list: the two sides differ after try $try ($(diff <(echo "$L") <(echo "$R") | grep -c '^[<>]') lines): $(diff <(echo "$L") <(echo "$R") | grep '^[<>]' | head -n 3 | tr '\n' ' ' | cut -c1-300)"
done
[ -n "$ok" ] || { say "STAGE_FAIL: no whole copy after 3 tries; $N stays, no marker"; exit $why; }
SIZE=$(awk '$1 == "f" { n++; s += $2 } END { printf "%d files, %.1f G", n, s / 1073741824 }' <<< "$L")
[ "$(grep -c '^f ' <<< "$L")" -ge 1000 ] || { say "STAGE_FAIL: the list has only $SIZE: not a build"; exit 6; }
say "list: equal on both sides, $SIZE"

# 5. sha256 of _ttnn.so and the libraries, blx04's sums checked on the lane
SUMS=$(cd $SRC && { printf '%s\n' ttnn/ttnn/_ttnn.so build_Release/lib/libtt_metal.so build_Release/lib/_ttnncpp.so
  find build_Release/lib -maxdepth 1 -type f \( -name '*.so' -o -name '*.so.*' \); } | LC_ALL=C sort -u | xargs -d '\n' nice -n 19 sha256sum) \
  || { say "STAGE_FAIL: sha256 on blx04 failed"; exit 6; }
[ "$(grep -c . <<< "$SUMS")" -ge 3 ] || { say "STAGE_FAIL: fewer than 3 library sums on blx04"; exit 6; }
printf '%s\n' "$SUMS" | $SSH $BOX "cd $N && $LOW sha256sum -c --quiet" \
  || { say "STAGE_FAIL: a library's sha256 on $BOX is not blx04's; $N stays, no marker"; exit 6; }
say "sha256: $(grep -c . <<< "$SUMS") library files equal on both sides (_ttnn.so $(awk '$2 == "ttnn/ttnn/_ttnn.so" { print substr($1, 1, 16) }' <<< "$SUMS"))"

# 6. the import with the lane's venv: the chips hidden, no device call, no device file left open
IMP=$($SSH $BOX bash -s -- $T $K $CPUS <<'EOF'
set -o pipefail
T=$1; K=$2; B=$T/build-$K.new; C=$T/tmp/stagebuild-$K
mkdir -p $T/home $C/jit || exit 3
nice -n 19 ionice -c2 -n7 taskset -c $3 timeout -s TERM -k 10 300 \
  env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 TT_VISIBLE_DEVICES= \
  B=$B LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B HF_HUB_OFFLINE=1 TT_METAL_CACHE=$C/jit \
  $T/venv/bin/python -I -B - > $C/imp.log 2>&1 <<'PY'
import os, sys
B = os.environ["B"]
sys.path[:0] = [B + "/ttnn", B + "/tools"]
import torch, ttnn
def name(m):
    try:
        return m.__file__ or ""
    except Exception:
        return ""
root = os.path.realpath(B) + os.sep
f = os.path.realpath(ttnn.__file__)
so = sorted({os.path.realpath(name(m)) for m in list(sys.modules.values()) if name(m).endswith("_ttnn.so")})
assert f.startswith(root), "ttnn came from " + f
assert all(s.startswith(root) for s in so), "the extension came from %s" % so
held = []
for n in os.listdir("/proc/self/fd"):
    try:
        p = os.readlink("/proc/self/fd/" + n)
    except OSError:
        continue
    if p.startswith("/dev/tenstorrent"):
        held.append(p)
assert not held, "a device file is open: %s" % held
print("IMPORT_OK ttnn %s, extension %s, torch %s, python %s" % (f, " ".join(so) or "not listed", torch.__version__, sys.version.split()[0]))
PY
rc=$?
grep -a '^IMPORT_OK' $C/imp.log | cut -c1-300 || tail -n 12 $C/imp.log | cut -c1-240
exit $rc
EOF
); rc=$?
case $IMP in *IMPORT_OK*) ;; *) rc=1 ;; esac
[ $rc = 0 ] || { say "STAGE_FAIL: the import on $BOX failed (rc=$rc; log $T/tmp/stagebuild-$K/imp.log); $N stays, no marker: $(tail -n 4 <<< "$IMP" | tr '\n' ' ' | cut -c1-400)"; exit 6; }
say "import: $(grep -a IMPORT_OK <<< "$IMP" | cut -c1-240)"

# 7. the final name, then the marker (text as tip1593.sh's, which later scripts read for `copied from blx04`)
NOTE="$HEAD copied from blx04 (its build of key $K, made by fasth3-build at nice 19), sent $(now) by t1700 stagebuild1700.sh: $SIZE, file list, library sha256 and import checked"
$SSH -n $BOX "cd $T && [ ! -e build-$K ] && mv -T build-$K.new build-$K && echo '$NOTE' > DONE-build-$K.new && mv DONE-build-$K.new DONE-build-$K && cat DONE-build-$K" \
  || { say "STAGE_FAIL: the rename or the marker on $BOX failed; a next run resumes from $N, or refuses a build-$K left without its marker"; exit 6; }
echo "STAGED $BOX build-$K"
