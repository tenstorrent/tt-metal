#!/bin/bash
# task 1414: the arms of /home/smarton/fasth3/private/blur-olderos/poststep/RULE-POSTSTEP.txt.
# Each clip: decode -> filter (none for K) -> serving's x264 encode. CPU only, through fasth3-cpu.
# usage: arms1414.sh <set>...   sets: s42 s43 s44 (served raw mp4), l44 (seed 44 lossless frames),
#        card (the card's CPU clip, lossless), c42 c43 c44 (TT Console, control only)
# Outputs $D/<set>/<arm>.mp4, times in $D/times.tsv (set arm wall user sys). Finished clips are skipped.
set -euo pipefail
ROOT=/home/smarton/fasth3/tt-metal
D=/home/smarton/fasth3/data/t1414
if [ "${1:-}" != inner ]; then exec "$ROOT/tt-project/harness/bin/fasth3-cpu" bash "$0" inner "$@"; fi
shift
ENC="-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24"
UP="scale=1614:922:flags=lanczos"
HQ="hqdn3d=0.0001:0.0001:6:4.5"
G3="noise=c0s=3:c0f=t"
G6="noise=c0s=6:c0f=t"
declare -A VF=(
  [K]="" [U]="$UP"
  [A1]="$UP,cas=strength=0.4:planes=1" [A2]="$UP,cas=strength=0.67:planes=1" [A3]="$UP,cas=strength=0.9:planes=1"
  [B1]="$UP,cas=strength=0.4:planes=1,$G3" [B2]="$UP,cas=strength=0.67:planes=1,$G3" [B3]="$UP,cas=strength=0.9:planes=1,$G3"
  [B2g6]="$UP,cas=strength=0.67:planes=1,$G6"
  [C]="cas=strength=0.67:planes=1"
  [H]="$HQ" [HA2]="$HQ,$UP,cas=strength=0.67:planes=1" [HC]="$HQ,cas=strength=0.67:planes=1"
)
ALL="K U A1 A2 A3 B1 B2 B3 B2g6 C H HA2 HC"
SV=/home/smarton/fasth3/private/blur-olderos/twopass/clips
for set in "$@"; do
  arms=$ALL
  case $set in
    s42|s43|s44) src=(-i "$SV/q7a-ex4fl-10-sv-${set}-raw.mp4") ;;
    l44) src=(-f rawvideo -pix_fmt yuv420p -s 1344x768 -r 24 -i /home/smarton/fasth3/data/t1388/out/q7a/q7a-ex4fl-10-sv-s44.yuv) ;;
    card) src=(-i /home/smarton/fasth3/private/blur-olderos/cardref/clips/cpu-card-olderos.lossless.mkv) ;;
    c42|c43|c44) src=(-i "/home/smarton/chat-run/cb/b1/ttc-s${set#c}.mp4"); arms=K ;;
    *) echo "unknown set $set" >&2; exit 2 ;;
  esac
  mkdir -p "$D/$set"
  for arm in $arms; do
    out=$D/$set/$arm.mp4
    [ -s "$out" ] && continue
    vf=()
    [ -n "${VF[$arm]}" ] && vf=(-vf "${VF[$arm]}")
    /usr/bin/time -f "$set $arm %e %U %S" -o "$D/$set/.time.$arm" \
      ffmpeg -v error -y -threads 4 -filter_threads 4 "${src[@]}" -an "${vf[@]}" $ENC -threads 4 "$D/$set/.tmp.$arm.mp4"
    mv "$D/$set/.tmp.$arm.mp4" "$out"
    cat "$D/$set/.time.$arm" >> "$D/times.tsv"
    rm -f "$D/$set/.time.$arm"
  done
  echo "$set done: $(ls "$D/$set"/*.mp4 | wc -l) clips"
done
