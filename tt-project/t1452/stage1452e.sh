#!/bin/bash
# FastH3 task 1452, blx04 side, ErosMax lane (the coordinator's order of 13:00 PST 12-07). Packs what the build of
# tt-metal ltx-rt 74d30a3909cd (task 1442's rebuilt tree, read only) added to its checkout, plus the small inputs of
# the smoke clip (task 1422's srv-ex4fl-10-f4-eu-s44), and copies them to one Beanfield box under
# /mnt/raid/smarton/fasth3-dev1452. Host CPU only on both sides, at nice 19 here: nothing opens a device.
#   stage1452e.sh pack          build /home/smarton/fasth3/data/t1452/stage-e (CPU work through fasth3-cpu)
#   stage1452e.sh bin ALIAS     rsync only bin/ (a few kB), so the weight download can start before the rest is there
#   stage1452e.sh send ALIAS    rsync it all (at most 280 s a call; a rerun goes on where the last one stopped)
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; E=$P/t1452; B=$P/worktrees/t1442-build
D=/home/smarton/fasth3/data/t1452; S=$D/stage-e; T=/mnt/raid/smarton/fasth3-dev1452
SHA=74d30a3909cd40dedd637b3e458001c13a5e30f0
CPU=$P/harness/bin/fasth3-cpu
X=/home/smarton/fasth3/data/t1422
SSH="$P/harness/bin/ssh -o BatchMode=yes -o ConnectTimeout=15"
case ${1:?pack, bin or send} in
pack)
  [ "$(git -C $B rev-parse HEAD)" = $SHA ] || { echo "$B is not at $SHA"; exit 1; }
  git -C $B diff --quiet HEAD -- ttnn tt_metal || { echo "$B has changes under ttnn or tt_metal"; exit 1; }
  [ "$(cat $P/t1442/build1442.done)" = 0 ] || { echo "the build of $B is not done clean"; exit 1; }
  mkdir -p $S/bin $S/in/frames $S/in/twin $S/ship
  if [ ! -e $S/ship/bundle.tar.xz ]; then
    $CPU tar -C $B -cf $D/bundle-e.tar --exclude='*.a' --exclude='libbenchmark*' build_Release/lib ttnn/ttnn/_ttnn.so \
      runtime/hw runtime/matmul_model runtime/sfpi-version.cmake tt_metal/llrt/hal/generated tt_metal/pre-compiled
    $CPU xz -T4 -3 $D/bundle-e.tar
    mv $D/bundle-e.tar.xz $S/ship/bundle.tar.xz
  fi
  # blx04's compiler files, to check the box's sfpi 7.95.0 file by file
  [ -s $S/in/SHA256SUMS.sfpi ] || (cd $B/runtime && $CPU bash -c 'find sfpi -type f -print0 | sort -z | xargs -0 sha256sum') > $S/in/SHA256SUMS.sfpi
  # the base model's files the clip reads, from blx04's own list: the base transformers stay out but for one
  # config.json, which makes the folder the pipeline asks for (the ErosMax file takes the transformer's place)
  grep -E ' \./(text_encoder|vae|audio_vae|tokenizer|processor|scheduler|audio_scheduler)/| \./(model_index|modular_model_index)\.json$| \./transformer/config\.json$' \
    /home/smarton/models/minimax-h3/SHA256SUMS > $S/in/SHA256SUMS.h3-parts
  cp /home/smarton/models/minimax-h3/modular_model_index.json $S/in/
  cp $E/setup1452e.sh $E/imp1452e.py $E/drive1452.py $E/job1452e.sh $S/bin/
  cp $E/req1452.txt $X/cases.json $S/in/
  cp $X/frames/ex4-first.png $X/frames/ex4-last.png $S/in/frames/
  cp $X/out/srv/srv-ex4fl-10-f4-eu-s44.json $S/in/twin/
  (cd $S && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
  echo "stage: $(find $S -type f | wc -l) files, $(du -sh $S | cut -f1), bundle $(stat -c %s $S/ship/bundle.tar.xz) bytes" ;;
bin)
  A=${2:?ssh alias}; cd $R
  $P/harness/bin/ttp lock --shared $A -- timeout 120 rsync -a --partial -e "$SSH" $S/bin $S/MANIFEST.sha256 $A:$T/ < /dev/null ;;
send)
  A=${2:?ssh alias}; cd $R
  $P/harness/bin/ttp lock --shared $A -- timeout 280 rsync -a --partial -e "$SSH" $S/ $A:$T/ < /dev/null ;;
*) echo "pack, bin or send"; exit 2 ;;
esac
