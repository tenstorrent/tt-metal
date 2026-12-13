#!/bin/bash
# FastH3 task 1730, blx04 side: the READY and USABLE markers of the yyz2-d26u08 device lane (after ready1594.sh).
# Usage: ready1730.sh show|put   (show: print the text; put: also write it to the box's lane folder as READY and USABLE,
# and beside this script as USABLE). Refuses put unless $D/PROOF.txt ends with BYTES_EQUAL.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1730; BOX=yyz2-d26u08; T=/home/smarton/fasth3-d26u08
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
F=$($SSH $BOX "cd $T && for m in venv src build check flash base transformer adapters; do [ -e DONE-\$m ] && echo \"M \$m yes\" || echo \"M \$m no\"; done
  for d in models/flash models/minimax-h3 models/minimax-h3/transformer models/lightx2v-h3-turbo cache/dit cache/jit tt-metal venv; do [ -e \$d ] && echo \"S \$d \$(timeout 60 du -sh \$d 2>/dev/null | cut -f1)\"; done
  echo \"A \$(df -h --output=avail $T | tail -1 | tr -d ' ')\"; echo \"C \$(cat tt-metal/COMMIT 2>/dev/null)\"") || { echo "ready1730: no answer from $BOX"; exit 1; }
m() { echo "$F" | awk -v k="$1" '$1=="M" && $2==k {print ($3=="yes") ? "sha256 equal to blx04" : "NOT on the box"}'; }
s() { echo "$F" | awk -v k="$1" '$1=="S" && $2==k {print $3}'; }
ok() { echo "$F" | grep -q "^M $1 yes"; }
for k in venv src build check flash base transformer adapters; do ok $k || { echo "ready1730: DONE-$k is missing on $BOX: not ready"; exit 3; }; done
TXT=$(cat <<EOT
READY yyz2-d26u08 (host bh-glx-803-d26u08): FastH3 dev device lane, usable again since $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d') (FastH3 task #1730,
  after Quad's release of 12-12; first set up by task #1594)
lane folder: $T (home folder, root disk; $(echo "$F" | awk '$1=="A"{print $2}') free). Nothing of ours is under /mnt/raid, and nothing goes there.
marker files: $T/READY and $T/USABLE (the same text)
tree: ltx-rt $(echo "$F" | awk '$1=="C"{print $2}'), build key f1d42f712847, at $T/tt-metal ($(s tt-metal)); Python at $T/venv.
  Both are from task #1594 (12-09): the tree was built on the box, the venv made there with uv. Task #1730 installed and
  downloaded nothing on the box. Only commits of build key f1d42f712847 run here so far (no build for a later key yet).
weights on the box, checked by sha256 against blx04's lists:
  HyperFlow Flash, first+last (fl2va)       $T/models/flash ($(s models/flash)): $(m flash)
  base H3: text encoder, VAE, small parts   $T/models/minimax-h3: $(m base)
  base H3 transformer                       $T/models/minimax-h3/transformer ($(s models/minimax-h3/transformer)): $(m transformer)
  LightX2V 4-step (text, first+last) and HyperFlow 8-step   $T/models/lightx2v-h3-turbo ($(s models/lightx2v-h3-turbo)): $(m adapters)
weights NOT on the box (a job that needs one cannot run here yet):
  the reference path: base H3 transformer_ref (about 62 G), LightX2V ref2v turbo (1.4 G), Flash ref2va (27 G)
  ErosMax v1t (40 G) and its latent upscaler (0.36 G); Mystic
caches: kernels $T/cache/jit ($(s cache/jit)), traces and weights $T/cache/dit ($(s cache/dit)): the leaves of Flash 10 s 1344x768 are built.
  Other models' leaves are not: a job builds its own with the tasks file build.env (several sends, each at most 570 s);
  read the free space first and keep the lane under about 270 G.
a device job, from blx04 in the FastH3 project root (the job script takes no lock: the caller holds it):
  ttp occupancy $BOX --step test && ttp lock --timeout 600 $BOX -- ssh -o BatchMode=yes $BOX $T/bin/job1594.sh flash <tag> <budget 150..570 s> <label> <plan> [file under tasks/]
  exit 0 done; 7 stopped on time, send it again and it goes on; 9 fewer than 32 chips, no job ran; 75 busy; 6 failed (log $T/jobs/<tag>/flash.log)
  records: $T/out/<label>/<label>-<clip>.json (hashes of noise, latents, frames and sound), lossless frames in frames/<label>-<clip>.yuv
  read-only chip count: ttp lock $BOX -- ssh -o BatchMode=yes $BOX $T/bin/job1594.sh chips
  a job's own settings (KEY=VALUE lines): tt-project/t1594/stage1594.sh task <file>; another ltx-rt commit's Python on this build:
  tt-project/t1594/stage1594.sh tree <commit>, then the line T1594_TREE=tree-<first 12 hex> in that file (refused when ttnn or tt_metal differ)
rules on this box (a borrowed box; the owner's word of 12-12, message id 5096, and Quad's):
  - every device command under ttp lock $BOX (Quad takes the same lock); a device run lasts at most 600 s; never kill a job that is not yours
  - never reset, power-cycle or write to a chip; no sudo; no change to TDP, clock, PCIe caps (Quad's Gen4 cap on c6:00.0 stays), Vmin or
    the power bricks; a chip that does not read, a failed open or a hang goes to Quad by a note, with the evidence
  - no outside package or binary is brought onto the box: no apt, pip, conda, ffmpeg, static tool or other download run on the box;
    a tree and its Python come as FastH3's own built copy
  - no credential, key, token or login on the box
  - tree, env, caches, weights and results only under $T; nothing under /mnt/raid; Quad's folders (/mnt/raid/smarton/t15765, its tray-test
    files) and the bench folders /mnt/raid/smarton/ttp-bench-* are not touched
  - nothing is done to the data centre's telemetry pod (no stop, restart, exec or config change of any pod or container)
  - no encode on the box: compare clips by the hashes in the record; for an mp4 bring the frames off the box and encode on blx04 at nice 19
  - builds, copies and checksums at nice 19, never while a device job of ours holds the lock; write the box's 1-minute load beside every seconds row
proof:
$(sed 's/^/  /' $D/PROOF.txt 2>/dev/null || echo "  (not written yet)")
EOT
)
echo "$TXT"
[ "${1:-show}" = put ] || exit 0
tail -n 3 $D/PROOF.txt 2>/dev/null | grep -q '^BYTES_EQUAL' || { echo "ready1730: $D/PROOF.txt has no BYTES_EQUAL line: nothing written"; exit 4; }
echo "$TXT" > $D/READY.txt.new && mv $D/READY.txt.new $D/READY.txt
cp $D/READY.txt $P/t1730/USABLE.new && mv $P/t1730/USABLE.new $P/t1730/USABLE
nice -n 19 rsync -a -e "$SSH" $D/READY.txt $BOX:$T/USABLE && nice -n 19 rsync -a -e "$SSH" $D/READY.txt $BOX:$T/READY \
  && echo "READY_PUT $BOX:$T/READY and USABLE $(sha256sum < $D/READY.txt | cut -c1-12)"
