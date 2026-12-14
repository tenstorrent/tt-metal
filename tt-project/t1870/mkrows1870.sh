#!/bin/bash
# t1870 decode split, project host: bring the authors' decode's small files from yyz2-d26u08 (not the whole-clip
# npy), verify their sha256, make the rows (rows-dsplit1870.py, a quick numpy script over four frames), assemble
# ROWS-decode-split.md from dsplit-head.md + rows + the case text + dsplit-tail.md, copy it to the packet.
# Use: bash tt-project/t1870/mkrows1870.sh     (re-run as more frames land; case-decode-split.txt overrides the auto case)
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project/t1870
D=/home/smarton/fasth3/data/flash-fl-voice-packet/decode-split
W=/home/smarton/fasth3-t1870/dsplit; BOX=yyz2-d26u08
PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
PIC=/home/smarton/fasth3/data/t1543/lxr-rfl/anchor-first.png
SSH="timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=15"
mkdir -p $D/auth/v6
# only the before-clamp frames come over (rgb = clip of it; the -vae and -rgb files and the whole clip stay on the box)
timeout 200 $R/tt-project/harness/bin/ttp copy -- rsync -a --partial --include 'auth-f*-preclamp.npy' --exclude 'auth-f*.npy' \
  --exclude 'auth-rgb-preclamp-f16.npy' $BOX:$W/out/v6/ $D/auth/v6/ > /dev/null 2>&1 \
  || echo "mkrows: the pull from $BOX failed (rows from what is here)"
$SSH $BOX "cd $W/out/v6 && sha256sum auth-f*.npy 2> /dev/null" > $D/auth/v6/FRAMES.sha256 2> /dev/null
(cd $D/auth/v6 && grep -- '-preclamp.npy' FRAMES.sha256 > PULLED.sha256 && sha256sum -c --quiet PULLED.sha256) \
  || echo "mkrows: authors' frames: none yet or a sha256 mismatch"
for arm in v6 t6; do
  [ -s $D/box/$arm/small.npz ] || continue
  OMP_NUM_THREADS=4 nice -n 19 taskset -c 16-23 $PY -I $P/rows-dsplit1870.py $D $arm $PIC > $D/rows-$arm.md || echo "mkrows: rows of $arm failed"
done
CASE=$D/case-auto-v6.txt; [ -s $P/case-decode-split.txt ] && CASE=$P/case-decode-split.txt
{
  cat $P/dsplit-head.md
  echo; echo "## Rows, arm v6 (first + last picture, with a voice)"; echo; cat $D/rows-v6.md
  if [ -s $D/rows-t6.md ]; then
    echo; echo "## Rows, arm t6 (the twin without a voice): the device side only, the authors' decode was not run"; echo
    cat $D/rows-t6.md
  fi
  echo; echo "## Which case the rows show"; echo; cat $CASE
  echo; echo "## What is left"; echo
  MISS=""; for f in 000 008 024 120; do [ -s $D/auth/v6/auth-f$f-preclamp.npy ] || MISS="$MISS $f"; done
  if [ -s $D/auth/v6/DONE ]; then
    echo "Nothing for v6: the whole clip is decoded (auth-luma.json: mean luma of every frame; the float16 clip stays on"
    echo "yyz2-d26u08 at $W/out/v6/auth-rgb-preclamp-f16.npy, its sha256 in OUT.sha256 below)."
  else
    echo "Authors' decode of v6 still runs on yyz2-d26u08 (16 threads, 28 tiles per chunk, chunks in the order 0, 6, 7, 1, then"
    echo "the rest). Frames not here yet:${MISS:- none}. Rows left: border (i) at those frames, its frame 120 minus frame 0,"
    echo "device minus authors and PSNR at those frames. The mean luma of every frame (auth-luma.json), the whole clip as"
    echo "float16, meta.json and OUT.sha256 are written at the end of the run (a marker file FRAMES-DONE shows the four frames"
    echo "are out; to free the CPUs then, stop python pid 3577752 on yyz2-d26u08: the whole clip is the optional part)."
    python3 -I $P/dsplit-eta1870.py $D/auth/v6/progress.jsonl
    echo "Check: \`tt-project/harness/bin/ttp detach --check --host yyz2-d26u08 /home/smarton/fasth3-t1870/detach/dsplit1870\`"
    echo "(0 = ended well; last line of $W/out/v6/progress.jsonl shows the unit count of 392). Then"
    echo "\`bash tt-project/t1870/mkrows1870.sh\` rewrites this file with the new rows (about a minute per new frame to copy)."
  fi
  echo "Arm t6: the authors' decode was not run (not cheap here: four frames are 4 chunks, 66 min of 16 free threads). To run it"
  echo "after v6: put out/t6/dump/vae-latent.npy at yyz2-d26u08:$W/in/t6/ and start"
  echo "\`ttp detach --remote yyz2-d26u08 --dir /home/smarton/fasth3-t1870/detach dsplit1870t6 -- bash $W/bin/dsplit26-1870.sh t6 1\`."
  echo; cat $P/dsplit-tail.md
  echo; echo "Authors' decode, frames written so far (sha256, checked after the copy from yyz2-d26u08):"; echo; echo '```'
  cat $D/auth/v6/FRAMES.sha256 2> /dev/null; [ -s $D/auth/v6/OUT.sha256 ] && cat $D/auth/v6/OUT.sha256
  echo '```'
} > $P/ROWS-decode-split.md
cp $P/ROWS-decode-split.md $D/
cp $D/note-auto-v6.txt $P/note-decode-split.txt && cp $P/note-decode-split.txt $D/
(cd $D && find . -type f ! -name SHA256SUMS ! -name '.*' ! -path './in/*' | sort | xargs sha256sum > SHA256SUMS)
cat $D/rows-v6.md; echo; cat $D/case-auto-v6.txt; echo; cat $P/note-decode-split.txt; wc -c < $P/note-decode-split.txt
tail -n 1 $D/auth/v6/progress.jsonl 2> /dev/null | cut -c1-160
