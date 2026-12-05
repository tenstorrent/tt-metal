#!/usr/bin/env bash
# after1320.sh: task #1320, CPU only, after the start-picture device job (chain1320) has ended
# (RULE-WOBBLE.txt addition 10). Waits for chain1320.done, then per arm (one pass 6, two passes 8+3, one pass 4):
# (1) the job's clip (new join) against task 1236's clip (old join) frame by frame (cmp1320.py, must end CLEAN);
# (2) the float chunk decodes joined on the host three ways (join1320.py: host-new, host-old, host-float);
# (3) every clip exported raw and with serving's sharpen; (4) rows on both scales; (5) PSNR and PCC new against old;
# (6) sha256 of every file read. Deletes nothing.
# Run: ttp detach --idle-ok "waits on the blx04 broker" after1320 -- bash tt-project/t1320/after1320.sh
set -u
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1320
D=/home/smarton/fasth3/data/t1320
E=$D/export
O=$D/out/v1t
V=/home/smarton/fasth3/data/t1236/out/v1t
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
PY="/home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B"
LX=/home/smarton/fasth3/data/t1299/out/lxh/lxh-ex4s-n243-f4-a-s44.yuv
declare -A ARM=([6]=ex4s-10-f6-eu-s44 [2p]=ex4s-10-f8-2p-s44 [4]=ex4s-10-f4-eu-s44)
rm -f "$T/after.done"
waited=0
while [ ! -e "$T/chain1320.done" ]; do
  sleep 30; waited=$((waited + 30))
  [ $waited -ge 14400 ] && { echo "AFTER: chain1320.done not there after 4 h"; echo 9 > "$T/after.done"; exit 0; }
done
echo "AFTER: chain ended rc $(cat "$T/chain1320.done") at $(TZ=America/Los_Angeles date '+%H:%M PST')"
mkdir -p "$E" "$D/tmp"
export TMPDIR=$D/tmp
ls -la "$O" 2>&1 | cut -c1-200
args=("lx=$LX" "lx.raw=$E/lx.raw.mp4" "lx.sharp=$E/lx.sharp.mp4")
pargs=()
status=0
: > "$T/cmp-sp.txt"; : > "$T/join-sp.txt"
for k in 6 2p 4; do
  arm=${ARM[$k]}
  new=$(ls "$O"/*"$arm".yuv 2>/dev/null | head -1)
  old=$V/v1t-$arm.yuv
  [ -s "$new" ] || { echo "AFTER: arm $k has no clip from the job"; status=3; continue; }
  name=$(basename "$new" .yuv)
  echo "AFTER: arm $k clip $new"
  python3 -I -c "
import json, sys, numpy as np
r = json.load(open(sys.argv[1] + '.json'))
z = np.load(sys.argv[1] + '.rows.npy', mmap_mode='r')
print('AFTER: latents', sys.argv[1] + '.rows.npy', 'shape', tuple(z.shape), 'dtype', str(z.dtype), 'latent_dtype', r.get('latent_dtype'),
      'latent_sha256', r.get('latent_sha256'), 'decode_args', json.dumps(r.get('decode_args')))
" "$O/$name" 2>&1 | cut -c1-500
  $CPU $PY "$T/cmp1320.py" "$old" "$new" "$T/cmp-sp-$k.json" >> "$T/cmp-sp.txt" 2>&1 || { echo "AFTER: cmp failed arm $k"; status=4; }
  tail -1 "$T/cmp-sp.txt"
  args+=("e$k=$old" "e$k.raw=$E/e$k.raw.mp4" "e$k.sharp=$E/e$k.sharp.mp4")
  declare -A CL=([n$k]=$new)
  pargs+=("n$k-e$k=$old,$new")
  if [ -s "$O/$name.fparts.index" ] && [ -e "$O/$name.float.done" ]; then
    ( source "$ROOT/python_env/bin/activate" && $CPU python -B "$T/join1320.py" "$O" "$name" --device "$new" --old "$old" ) \
      >> "$T/join-sp.txt" 2>&1 && {
      CL[hn$k]=$O/$name.hnew.yuv; CL[ho$k]=$O/$name.hold.yuv; CL[hf$k]=$O/$name.hfloat.yuv; CL[hc$k]=$O/$name.hfloatnc.yuv
      cp -f "$O/$name.join.json" "$T/join-sp-$k.json"
      pargs+=("hn$k-ho$k=$O/$name.hold.yuv,$O/$name.hnew.yuv" "hn$k-hf$k=$O/$name.hfloat.yuv,$O/$name.hnew.yuv")
    } || { echo "AFTER: join failed arm $k"; tail -5 "$T/join-sp.txt" | cut -c1-300; status=5; }
  else
    echo "AFTER: arm $k has no float decode (markers: $(ls "$O" | grep -c "$name.float"))"
    cat "$O/$name.float.err" 2>/dev/null | tail -5 | cut -c1-300
  fi
  for n in n$k hn$k ho$k hf$k hc$k; do
    y=${CL[$n]:-}
    [ -s "$y" ] || continue
    [ -s "$E/$n.raw.mp4" ] || $CPU $PY "$T/wobble1320.py" export "$y" "$E/$n.raw.mp4" || { echo "AFTER: export failed $n"; status=6; continue; }
    [ -s "$E/$n.sharp.mp4" ] || $CPU $PY "$T/wobble1320.py" export "$y" "$E/$n.sharp.mp4" sharp || { echo "AFTER: export failed $n"; status=6; continue; }
    args+=("$n=$y" "$n.raw=$E/$n.raw.mp4" "$n.sharp=$E/$n.sharp.mp4")
    case $n in n*) pargs+=("$n.raw-e$k.raw=$E/e$k.raw.mp4,$E/$n.raw.mp4" "$n.sharp-e$k.sharp=$E/e$k.sharp.mp4,$E/$n.sharp.mp4") ;; esac
  done
  unset CL
done
grep -h "JOIN1320" "$T/join-sp.txt" | cut -c1-400
for s in gray y; do
  suf=""; [ $s = y ] && suf=-y
  out=$T/rows-sp$suf.json
  rm -f "$out.tmp"
  WOBBLE_SCALE=$s $CPU $PY "$T/wobble1320.py" read "$out.tmp" "${args[@]}" || { echo "AFTER: read failed $s"; status=7; continue; }
  mv "$out.tmp" "$out"
  $CPU $PY "$T/wobble1320.py" table "$out" lx > "${out%.json}.txt" || { echo "AFTER: table failed $s"; status=7; }
done
[ ${#pargs[@]} -gt 0 ] && { $CPU $PY "$T/psnr1320.py" "$T/psnr-sp.json" "${pargs[@]}" > "$T/psnr-sp.txt" 2>&1 || { echo "AFTER: psnr failed"; status=8; }; }
{
  sha256sum "$T/wobble1320.py" "$T/cmp1320.py" "$T/join1320.py" "$T/psnr1320.py"
  for a in "${args[@]}"; do sha256sum "${a#*=}"; done
  sha256sum "$O"/*.rows.npy
} > "$T/clips-sp.sha256" 2>&1
df -BG --output=avail /home | tail -1
echo "AFTER: done status $status at $(TZ=America/Los_Angeles date '+%H:%M PST')"
echo $status > "$T/after.done"
