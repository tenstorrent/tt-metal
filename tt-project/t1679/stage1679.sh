#!/usr/bin/env bash
# stage1679.sh <commit> [0|1]
# FastH3 task 1679, blx04 side, run by chain1679.sh under the box's lock (from stage1667.sh): the tree of <commit>
# (an ltx-rt commit, by git archive from the project root's objects), the inputs and the two scripts go to yyz2-d30u08.
# The optional 0|1 pins sharded DiT weights off/on for both arms (MINIMAX_H3_DIT_FSDP); without it the tree decides.
# Everything here is niced; the box only receives files (rsync) and runs short checks.
set -uo pipefail
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
P=/home/smarton/fasth3/tt-metal/tt-project; H=$P/t1679; G=/home/smarton/fasth3/tt-metal   # the project root: read only (rev-parse, diff, archive)
K=a29b7b89691c; BASE=tree-c1c2bd5c8ad3
D=/home/smarton/fasth3/data/t1679; S=$D/stage; IN=$S/in/t1679
A=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
# the served HyperFlow file: models/tt_dit/docs/served_source_config_20261110.json (and the box's in/SHA256SUMS.adapters)
SERVED=9297f4505bfdef59c3014d11274411809c19b0abfe26161cab2b425a696df447
REF=/home/smarton/fasth3/data/t1667/in/ref.mp4      # task 1667's reference; job1679.sh wants the file, the warm-up makes its own references
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15)
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "ssh -o BatchMode=yes -o ConnectTimeout=15")
say() { echo "$(TZ=America/Toronto date +%H:%M:%S) $*"; }
die() { say "STAGE1679 FAILED: $*"; exit 1; }
rs() {
  local what=$1 i rc=1; shift
  for i in $(seq 30); do "${RS[@]}" "$@"; rc=$?; [ $rc = 0 ] && return 0; say "$what: rsync try $i rc=$rc"; sleep 15; done; return $rc
}
on() {
  local i rc=255
  for i in $(seq 30); do "${SSH[@]}" $BOX "$1"; rc=$?; [ $rc = 255 ] || return $rc; sleep 15; done; return 255
}

[ $# -ge 1 ] || die "usage: stage1679.sh <commit> [0|1]"
FSDP=${2:-}; case $FSDP in ''|0|1) ;; *) die "the second argument is 0 or 1 (sharded DiT weights), or nothing" ;; esac
C=$(git -C $G rev-parse --verify --quiet "$1^{commit}") || die "no commit $1 in $G"
case $C in *[!0-9a-f]*) die "bad commit id $C" ;; esac
[ ${#C} = 40 ] || die "bad commit id $C"
TREE=tree-${C:0:12}
[ -e /home/smarton/fasth3/data/builds/$K/.fh-build-ok ] || die "no finished build $K here"
git -C $G diff --quiet $K $C -- ttnn tt_metal || die "commit ${C:0:12} differs from build $K in ttnn or tt_metal"
for f in $H/job1679.sh $H/drive1679.py $A; do [ -s $f ] || die "missing $f"; done
[ "$(tail -n 1 $H/drive1679.py)" = '# READY1679' ] || die "drive1679.py is not whole"
PROMPT=/home/smarton/fasth3/tt-metal/tt-project/t1667/prompt.txt
[ -s $PROMPT ] || die "no prompt: $PROMPT"

# --- the reference: 1920x1080, 24 fps, with sound, 14 s or more (headers only, ffprobe)
[ -s $REF ] || die "no reference $REF: make it with mkref1679.sh <source clip with sound>"
V=$(nice -n 19 ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate -of csv=p=0 $REF | head -n 1)
AU=$(nice -n 19 ffprobe -v error -select_streams a -show_entries stream=codec_name -of csv=p=0 $REF | head -n 1)
DUR=$(nice -n 19 ffprobe -v error -show_entries format=duration -of csv=p=0 $REF | head -n 1)
[ "$V" = 1920,1080,24/1 ] || die "the reference's video is '$V', not 1920,1080,24/1"
[ -n "$AU" ] || die "the reference has no sound"
awk -v d="${DUR:-0}" 'BEGIN { exit !(d + 0 >= 14.0) }' || die "the reference is ${DUR:-?} s long, under 14 s"
say "reference: $V, sound $AU, $DUR s, $(stat -c %s $REF) bytes; prompt $PROMPT"

# --- the tree of the commit and the inputs, in a local stage folder
mkdir -p $S/$TREE $IN || die mkdir
if [ ! -e $S/$TREE/COMMIT ]; then
  nice -n 19 git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | nice -n 19 tar -x -C $S/$TREE || die "git archive"
  echo $K > $S/$TREE/BUILD; echo $C > $S/$TREE/COMMIT
fi
[ "$(cat $S/$TREE/COMMIT)" = $C ] || die "the stage folder $S/$TREE holds another commit"
OLD=/home/smarton/fasth3/data/t1667/stage/in/t1667/ADAPTER.sha256; [ -s $IN/ADAPTER.sha256 ] || { [ -s $OLD ] && cp -p $OLD $IN/ADAPTER.sha256; }
if [ ! -s $IN/ADAPTER.sha256 ] || [ $A -nt $IN/ADAPTER.sha256 ]; then
  say "sha256 of the adapter here (2.8 G, niced)"
  X=$(nice -n 19 sha256sum $A | head -c 64); [ ${#X} = 64 ] || die "sha256sum of $A"
  echo "$X  ${A##*/}" > $IN/ADAPTER.sha256
fi
X=$(head -c 64 $IN/ADAPTER.sha256)
[ "$X" = $SERVED ] || die "the adapter here has sha256 $X, the served file has $SERVED"
cmp -s $REF $IN/ref.mp4 || nice -n 19 cp $REF $IN/ref.mp4 || die "copy of the reference"
cp $PROMPT $IN/prompt.txt && cp $H/drive1679.py $IN/drive1679.py || die "copy of the prompt and the driver"
echo ${C:0:12} > $IN/TREE
rm -f $IN/FSDP; [ -z "$FSDP" ] || echo $FSDP > $IN/FSDP
(cd $IN && nice -n 19 sha256sum ref.mp4 prompt.txt drive1679.py TREE > SHA256SUMS.in) || die "sums of the inputs"

# --- the box: base tree and build there, room for the weight leaf the first job may have to write (63 G)
on "test -e $T/$BASE/COMMIT && test -e $T/DONE-build-$K && test -s $T/models/lightx2v-h3-turbo/${A##*/} && mkdir -p $T/in/t1679 $T/out/t1679 $T/bin $T/tmp" ||
  die "on the box: no $BASE, no build $K or no adapter file"
ROOM=$(on "df -Pk $T | awk 'NR == 2 { print int(\$4 / 1048576) }'; ls -d $T/cache/dit/minimax-h3/transformer_ref_resident_adaln*hyperflow_8step* 2> /dev/null | head -n 2")
FREE=$(echo "$ROOM" | head -n 1); LEAF=$(echo "$ROOM" | sed -n 2p)
case $FREE in ''|*[!0-9]*) die "no free-space figure from the box: $ROOM" ;; esac
NEEDG=5; [ -n "$LEAF" ] || NEEDG=80
say "box: $FREE G free; HyperFlow transformer_ref leaf: ${LEAF:-none yet, the first job converts and writes it (about 63 G, 6 min) and renders nothing}"
[ $FREE -ge $NEEDG ] || die "the box has $FREE G free, $NEEDG G needed"

rs tree -c --delete --copy-dest=$T/$BASE $S/$TREE/ $BOX:$T/$TREE/ || die "rsync tree"
rs inputs -c --delete $IN/ $BOX:$T/in/t1679/ || die "rsync inputs"
rs script $H/job1679.sh $BOX:$T/bin/ || die "rsync job1679.sh"
on "chmod 755 $T/bin/job1679.sh && cd $T/in/t1679 && nice -n 19 sha256sum -c --quiet SHA256SUMS.in && test \"\$(cat $T/$TREE/COMMIT)\" = $C && test \"\$(cat $T/$TREE/BUILD)\" = $K && tail -n 1 drive1679.py" ||
  die "check on the box"
on "cd $T && nice -n 19 sha256sum bin/job1679.sh in/t1679/drive1679.py | cut -c1-16,65-"
(cd $H && sha256sum job1679.sh drive1679.py | cut -c1-16,65-)
echo "STAGE1679 OK ${C:0:12}"
