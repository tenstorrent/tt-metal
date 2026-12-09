#!/bin/bash
# Lane side, CPU only (a copy of task 1634's pack1634c.sh; own folder t1656/, the seeds are an argument): packs the
# lossless frames of the timed clips of each label with zstd and writes the frames' sha256, for the copy to the
# project host. Run only under the lane's own `ttp lock`, at nice 19:
#   ttp lock <lane> -- ssh <lane> "timeout -s TERM 520 nice -n 19 ionice -c3 bash <lane folder>/t1656/pack1656.sh <case> <seeds a,b,c> <label>..."
# A clip packed before is kept, so a run that was cut short is simply sent again. Touches only t1656/out/<label>/pack/.
set -uo pipefail
case $(hostname -s) in
bh-glx-803-c21u08) T=/mnt/raid/smarton/fasth3-c21u08 ;;
bh-glx-803-d30u08) T=/mnt/raid/smarton/fasth3-d30u08 ;;
*) echo "pack1656: this is $(hostname -s), not yyz2-c21u08 or yyz2-d30u08"; exit 2 ;;
esac
O=$T/t1656/out
CS=${1:?case, seeds, then labels}; SEEDS=${2:?seeds a,b,c}; shift 2; rc=0
for l in "$@"; do
  mkdir -p $O/$l/pack || exit 3
  for s in ${SEEDS//,/ }; do
    c=$l-$CS-s$s; y=$O/$l/frames/$c.yuv; z=$O/$l/pack/$c.yuv
    [ -s $y ] || { echo "pack: missing $y"; rc=1; continue; }
    [ -s $z.zst ] && [ -s $z.sha256 ] && continue
    sha256sum < $y | cut -c1-64 > $z.sha256.tmp && zstd -9 -T4 -q -f $y -o $z.zst.tmp && mv -f $z.zst.tmp $z.zst \
      && mv -f $z.sha256.tmp $z.sha256 && echo "packed $c" || { echo "pack: failed $c"; rc=1; }
  done
done
echo "PACK_END rc=$rc"; exit $rc
