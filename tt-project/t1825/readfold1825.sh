#!/bin/bash
# readfold1825.sh: once the fold check render on yyz2-d35u02 is done (job fold1825, state `done`): fetch it, check
# FILES.sha256, encode its lossless frames with the line of lx107.sh (word for word), then line B1 (dark96.py,
# b1any.py) beside the fp32 arm of the same pipeline (/home/smarton/fasth3/data/t1740/lx107/dark96-ref.txt), and the
# verdict by the rule line of 09:42 PST 12-13 in tt-project/t1740/RULE.txt. Each stage is skipped when its output
# exists, so a rerun resumes. Exit 0: all done; 75: the fetch is not complete yet, run it again; other: stop.
cd /home/smarton/fasth3/tt-metal || exit 1
D=/home/smarton/fasth3/data/fold-check/read; H=yyz2-d35u02; RD=/mnt/raid/smarton/fasth3-t1825fold/out
PIC=/home/smarton/fasth3/data/t1431/frames/ex4-first.png; PY=python_env/bin/python; CPU=tt-project/harness/bin/fasth3-cpu
TTP=tt-project/harness/bin/ttp; REF=$D/fold-lx-n107-s44.mp4; BASE=/home/smarton/fasth3/data/t1740/lx107/dark96-ref.txt
mkdir -p $D/in
if [ ! -e $D/in/CHECKED ]; then
  # no box lock: a plain read at nice 19 (coordinator update 01:45 PST 12-14)
  timeout 270 $TTP copy -- rsync -a --partial --inplace --rsync-path="nice -n 19 rsync" -e "ssh -o BatchMode=yes -o ConnectTimeout=12" \
    $H:$RD/FILES.sha256 $H:$RD/record.json $H:$RD/render.log $H:$RD/render-minutes.txt $H:$RD/final-latents.pt $H:$RD/frames.tar $D/in/
  rc=$?
  [ $rc = 0 ] || { echo "fetch: not complete (rc $rc), $(du -s --block-size=1M $D/in | cut -f1) MB here: run again"; exit 75; }
  (cd $D/in && sha256sum -c FILES.sha256 > sha.txt 2>&1) || { echo "fetch: sha256 differs: $(grep -v ': OK' $D/in/sha.txt | head -3 | tr '\n' ' ')"; exit 2; }
  touch $D/in/CHECKED; echo "fetch: files equal to FILES.sha256"
fi
if [ ! -s $REF ]; then
  n=$(tar -tf $D/in/frames.tar | grep -c -E '^frames/[0-9]{4}\.png$'); t=$(tar -tf $D/in/frames.tar | grep -c -v -E '^frames/$')
  [ "$n" = 107 ] && [ "$t" = 107 ] || { echo "untar: $n numbered png of $t entries, expected 107 of 107"; exit 3; }
  rm -rf $D/x && mkdir $D/x && tar -xf $D/in/frames.tar -C $D/x --no-same-owner || exit 3
  $CPU /usr/bin/ffmpeg -nostdin -v error -y -threads 4 -framerate 24 -i $D/x/frames/%04d.png -an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p \
    -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24 $D/ref.tmp.mp4 2>> $D/err.txt && mv $D/ref.tmp.mp4 $REF || { echo "encode: failed, see $D/err.txt"; exit 4; }
  echo "encode: $(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 $REF) frames in $REF"
fi
[ -s $D/dark96-fold.txt ] || $CPU $PY -I tt-project/t1740/dark96.py $PIC $REF > $D/dark96-fold.txt 2>> $D/err.txt || { echo "dark96: failed, see $D/err.txt"; exit 5; }
$PY -I tt-project/t1740/b1any.py $D/dark96-fold.txt $BASE > $D/b1.txt 2>> $D/err.txt || { echo "b1any: failed, see $D/err.txt"; exit 5; }
# verdict: bright end at frames 8, 24, 96, fold arm minus fp32 arm; 'moves' when +0.5 or more at two of three frames
$PY -I - $D/b1.txt > $D/verdict.txt <<'P'
import re, sys
rows = {}
for line in open(sys.argv[1]):
    m = re.match(r"\s*(\S+\.mp4)\s", line)
    if not m:
        continue
    rows[m.group(1)] = [float(x) for x in re.findall(r"f(?:8|24|96) [+-][0-9.]+/([+-][0-9.]+)", line)][:3]
fold, base = rows["fold-lx-n107-s44.mp4"], rows["ref-lx-n107-s44.mp4"]
assert len(fold) == 3 and len(base) == 3, rows
diff = [f - b for f, b in zip(fold, base)]
word = "moves" if sum(d >= 0.5 for d in diff) >= 2 else "does not move"
fmt = lambda v: "/".join(f"{x:+.2f}" for x in v)
print(f"{word}: bright end at frames 8/24/96, full range: device-style fold {fmt(fold)}, fp32 adapter {fmt(base)}, "
      f"difference {fmt(diff)} (rule: +0.5 or more at two of three frames; device latent with the same decode +0.82/+0.58/+0.70)")
P
[ -s $D/verdict.txt ] || { echo "verdict: failed, see $D/b1.txt"; exit 6; }
echo "render minutes: $(cat $D/in/render-minutes.txt 2>/dev/null)"; grep -a "device-style fold" $D/in/render.log | head -1 | cut -c1-400
cat $D/verdict.txt
