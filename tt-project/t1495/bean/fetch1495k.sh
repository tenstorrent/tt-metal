#!/bin/bash
# Task 1495, run 6645: the last fetch of arm W from yyz2-d26u08 before its folder there is removed. The read's own
# files are here already (W/FRAMES). This brings only the small records and, most useful first, the latents a later
# check can use (pass-1 result, upscaler output, final latent). Read-only on the box; two streams, one rsync each
# at a time. It ends when its lists are here or when it is stopped (ttp detach --stop); a rerun resumes.
# usage: fetch1495k.sh
set -u
D=${T1495_DATA:-/home/smarton/fasth3/data/t1495}/W
b=yyz2-d26u08; O=/home/smarton/fasth3-d26u08/cpu1495/out-W
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
mkdir -p "$D/fetch" "$D/out"
one() {  # id, files...: one rsync for these files of the box's out folder, tried until it ends with rc 0
  local id=$1 i; shift
  printf '%s\n' "$@" > "$D/fetch/$id.list"
  for i in $(seq 1 40); do
    timeout 600 rsync -a --partial --timeout=60 -e "$SSH" --files-from="$D/fetch/$id.list" "$b:$O/" "$D/out/" \
      < /dev/null > "$D/fetch/$id.txt" 2>&1 && { echo "$(date +%s) $id here" >> "$D/fetch/keep.progress"; return 0; }
    sleep 15
  done
  return 1
}
SMALL=(p1-keyframe0-latent.npy p2-keyframe0-latent.npy ref0-latent.npy p1-sigmas.npy p2-sigmas.npy start-picture.png
  fwd.sha256 fwd.logged spent node p1-latent-audio.npy p2-latent-audio.npy p1-noise-audio.npy p2-noise-audio.npy
  p1-x-in-0-audio.npy p1-x0-0-audio.npy p2-x-in-0-audio.npy p2-up-video.npy.none)
unset 'SMALL[-1]'
( one k1 "${SMALL[@]}"; one k1b p1-latent-video.npy; one k1c p2-up-video.npy ) &
( one k2 p2-latent-video.npy ) &
wait
