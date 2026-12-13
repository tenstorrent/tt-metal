#!/bin/bash
# FastH3 task 1731, blx04 side: the USABLE and READY markers of the yyz2-d35u02 device lane (after ready1730.sh).
# Usage: ready1731.sh show|put   (show: print the text; put: also write it to the box's lane folder as USABLE and READY,
# and beside this script as USABLE). Refuses put unless $D/PROOF.txt has both BYTES_EQUAL_TIP and REPEAT_EQUAL.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1731; BOX=yyz2-d35u02; T=/mnt/raid/smarton/fasth3-d35u02
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
MK="venv build check flash base transformer lightx2v hyperflow8 v1t upscaler mystic"
F=$($SSH $BOX "cd $T && for m in $MK; do [ -e DONE-\$m ] && echo \"M \$m yes\" || echo \"M \$m no\"; done
  for d in models/flash models/minimax-h3 models/minimax-h3/transformer models/lightx2v-h3-turbo models/v1 models/upscaler models/mystic-h3 cache/dit cache/jit build-7521c0d87053 venv; do [ -e \$d ] && echo \"S \$d \$(timeout 60 nice -n 19 du -sh \$d 2>/dev/null | cut -f1)\"; done
  echo \"A \$(df -h --output=avail $T | tail -1 | tr -d ' ')\"; echo \"C \$(cat tree-a03c58046a92/COMMIT 2>/dev/null)\"; echo \"L \$(cut -d' ' -f1 /proc/loadavg)\"") || { echo "ready1731: no answer from $BOX"; exit 1; }
m() { echo "$F" | awk -v k="$1" '$1=="M" && $2==k {print ($3=="yes") ? "on the box, sha256 equal to blx04" : "NOT on the box"}'; }
s() { echo "$F" | awk -v k="$1" '$1=="S" && $2==k {print $3}'; }
ok() { echo "$F" | grep -q "^M $1 yes"; }
for k in venv build check flash base; do ok $k || { echo "ready1731: DONE-$k is missing on $BOX: not ready"; exit 3; }; done
TXT=$(cat <<EOT
USABLE yyz2-d35u02 (host bh-glx-803-d35u02): FastH3 dev device lane since $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d') (FastH3 task #1731, order o674;
  the owner's word of 20:45 PST 12-12, message id 5098)
lane folder: $T ($(echo "$F" | awk '$1=="A"{print $2}') free on /mnt/raid; host load $(echo "$F" | awk '$1=="L"{print $2}')). Nothing of ours is elsewhere on the box.
marker files: $T/USABLE and $T/READY (the same text)
tree: ltx-rt $(echo "$F" | awk '$1=="C"{print $2}') (Python at $T/tree-a03c58046a92), build key 7521c0d87053 at
  $T/build-7521c0d87053 ($(s build-7521c0d87053)), copied built from blx04; Python env $T/venv (uv, python 3.10). Nothing is built on the box.
weights, each fetched on the box from its public Hugging Face repo with no token and checked by sha256 against blx04's copy:
  HyperFlow Flash, first+last (fl2va)        models/flash ($(s models/flash)): $(m flash)
  base H3: text encoder, VAE, small parts    models/minimax-h3: $(m base)
  base H3 transformer                        models/minimax-h3/transformer ($(s models/minimax-h3/transformer)): $(m transformer)
  LightX2V 4-step (first+last, v1.3)         models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors: $(m lightx2v)
  HyperFlow 8-step adapter                   models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors: $(m hyperflow8)
  ErosMax v1t                                models/v1/v1t.safetensors ($(s models/v1)): $(m v1t)
  its latent upscaler (our re-made copy)     models/upscaler/upscaler.safetensors: $(m upscaler)
  Mystic adapter                             models/mystic-h3/MysticXXX_MMH3-V5.safetensors: $(m mystic)
  NOT on the box: the merged ErosMax + Mystic file (v1tm, a built file), the reference path (transformer_ref, the ref2v
  turbo adapter, Flash ref2va). A missing file is fetched with tt-project/t1731/setup1731.sh (it resumes by its DONE markers).
caches: kernels $T/cache/jit ($(s cache/jit)), traces and weights $T/cache/dit ($(s cache/dit)): the leaves of Flash 10 s 1344x768 are built.
  Other models' leaves are not: a job builds its own with the tasks file build.env (several sends, each at most 570 s).
a device job, from blx04 in the FastH3 project root (the job script takes no lock: the caller holds it):
  tt-project/t1731/gate1731.sh && ttp lock --timeout 600 $BOX -- ssh -o BatchMode=yes $BOX $T/bin/job1731.sh flash <tag> <budget 150..570 s> <label> <plan> [file under tasks/]
  gate1731.sh is read-only (exit 0: free; 1: not now). The lock is shared by all projects: a job waits on it, and job1731.sh looks on the box that no process of anyone holds a chip before it opens a device (75 and nothing opened if one does).
  exit 0 done; 7 stopped on time or by "job1731.sh stop <tag>", send it again and it goes on; 4 fewer than 32 chips, nothing ran;
  75 busy; 6 failed (log $T/jobs/<tag>/flash.log); 3 an input is missing
  records: $T/out/<label>/<label>-<clip>.json (hashes of noise, latents, frames and sound)
  who has a chip open, read-only: ssh -o BatchMode=yes $BOX $T/bin/job1731.sh holders
  another ltx-rt commit's Python on this build: tt-project/t1731/stage1731.sh tree <commit>, then the line T1588_TREE=tree-<first 12 hex>
  in the job's tasks file (refused when ttnn or tt_metal differ: such a commit needs its build sent with stage1731.sh build <key>)
rules on this box (a borrowed box; the owner's word of 20:45 PST 12-12, message id 5098, and the spec of task #1731):
  1. folder: $T for tree, env, caches, weights and results; nothing of ours elsewhere on the box; other projects' folders
     (Quad's test files, bench folders) are not touched or read
  2. one FastH3 device job at a time, each under ttp lock $BOX; body at most 570 s, never 1200. Before each job read whether a Quad
     test holds or wants the box (gate1731.sh); if one starts, end our job (job1731.sh stop <tag>), release the lock and wait for Quad's word
  3. no credential, key, token or login copied to the box; no sudo; no reset, power cycle or chip write; no change to TDP, clock,
     PCIe caps, Vmin or bricks; no stop, restart, exec or config change of the telemetry pod
  4. no tree build and no render on the box's host: the tree comes built from blx04 (built there at nice 19). CPU steps (copies,
     fetches, checksums; nice 19) never run on the host while a device job holds its lock
  5. a failed device open, a hang or an unreadable chip: stop, tell Quad in one line (ttp note --to Quad), hand back; no reset by us
  6. nothing over about 200 MB goes into blx04's shared copy queue; trees with --link-dest; weights from their public source on the box
  7. the set-up is machine change 9791 of yyz2-d35u02 (its undo removes the folder)
  8. each job's device seconds: tt-project/harness/bin/fasth3-box-hours add $BOX <task> <seconds> <what>; chainlib: CHAIN_BOX=$BOX CHAIN_TASK=<id>
  9. write the box's 1-minute load beside every seconds row
proof (the box's renders are of tree a03c58046a92 and equal each other. They differ from blx04 job 343 of task 1526: its tree
14036f3c9c2f is from before ltx-rt commit a3bcb6465a02, which changed this clip's matmul pins, and blx04 has no record of the clip
at a later tree. They equal by bytes the same clip from the same noise on the lanes yyz2-d30u08 and yyz2-c21u08 at trees with that
commit: the BYTES_EQUAL_TIP rows, written by tiptwin1731.sh):
$(sed 's/^/  /' $D/PROOF.txt 2>/dev/null | cut -c1-900 || echo "  (not written yet)")
EOT
)
echo "$TXT"
[ "${1:-show}" = put ] || exit 0
grep -q '^BYTES_EQUAL_TIP' $D/PROOF.txt 2>/dev/null && grep -q '^REPEAT_EQUAL' $D/PROOF.txt || { echo "ready1731: $D/PROOF.txt lacks BYTES_EQUAL_TIP or REPEAT_EQUAL: nothing written"; exit 4; }
echo "$TXT" > $D/READY.txt.new && mv $D/READY.txt.new $D/READY.txt
cp $D/READY.txt $P/t1731/USABLE.new && mv $P/t1731/USABLE.new $P/t1731/USABLE
nice -n 19 rsync -a -e "$SSH" $D/READY.txt $BOX:$T/USABLE && nice -n 19 rsync -a -e "$SSH" $D/READY.txt $BOX:$T/READY \
  && echo "READY_PUT $BOX:$T/USABLE and READY $(sha256sum < $D/READY.txt | cut -c1-12)"
