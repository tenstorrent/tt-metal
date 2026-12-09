#!/bin/bash
# FastH3 task 1597, blx04 side: the READY marker of the f201 device lane (TYO2, host om-f2-gbh01).
# Usage: ready1597.sh show|put   (show: print the text; put: also write it to the box's lane folder and beside this script)
# The proof lines come from $D/PROOF.txt (written by the task after it judged ROWS.txt); without that file: refuses put.
# Read-only on the box but for the one file $T/READY.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1597; BOX=f201; T=/home/smarton/fasth3-f201
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
F=$($SSH $BOX "cd $T && for m in small tree build venv check flash base transformer adapters upscaler tip; do [ -e DONE-\$m ] && echo \"M \$m yes\" || echo \"M \$m no\"; done
  for d in models/flash models/minimax-h3 models/minimax-h3/transformer models/lightx2v-h3-turbo models/upscaler cache/dit cache/jit; do [ -e \$d ] && echo \"S \$d \$(timeout 60 du -sh \$d 2>/dev/null | cut -f1)\"; done
  echo \"A \$(df -h --output=avail $T | tail -1 | tr -d ' ')\"; echo \"C \$(cat tree-ba296b215de6/COMMIT 2>/dev/null)\"") || { echo "ready1597: no answer from $BOX"; exit 1; }
m() { echo "$F" | awk -v k="$1" '$1=="M" && $2==k {print ($3=="yes") ? "sha256 equal to blx04" : "NOT YET on the box"}'; }
s() { echo "$F" | awk -v k="$1" '$1=="S" && $2==k {print $3}'; }
ok() { echo "$F" | grep -q "^M $1 yes"; }
for k in small tree build venv check flash base transformer; do ok $k || { echo "ready1597: DONE-$k is missing on $BOX: not ready"; exit 3; }; done
G=$($P/t1597/gate1597.sh check 2>&1 | head -n 1 | cut -c1-200)
R=$(head -n 1 $P/t1597/ROUTE 2> /dev/null || echo "none yet")
TXT=$(cat <<EOT
READY f201 (host om-f2-gbh01, TYO2, 32-chip Blackhole galaxy): FastH3 device lane, written $(TZ=America/Toronto date '+%H:%M EST %m-%d') by FastH3 task 1597
this is not a FastH3 dev box: it is a serving box FastH3 may use "as long as it's not actively serving" (message id 4386).
  now: out of LTX service. It failed Quad's full tray test (job 447 ended 03:42 EST 12-09) and Quad runs nothing more there
  until the data centre repairs it; free to share under ttp lock f201 (Quad's notes f77e18f509bd220f and 0c6b9d4c9b94fa3c).
lane folder: $T ($(echo "$F" | awk '$1=="A"{print $2}') free on its disk; nothing of ours goes on /)   marker file: $T/READY
tree: ltx-rt $(echo "$F" | awk '$1=="C"{print $2}') at $T/tree-ba296b215de6 (Python only); build $T/build-f1d42f712847, copied from blx04
  (its ttnn and tt_metal equal that commit's, and every ltx-rt head's before a29b7b89691c); Python at $T/venv
  a Flash 15 s first + last job on this older build sets MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES=0.
tip: ltx-rt 2b2e9aef9905 at $T/tree-2b2e9aef9905 with its own build $T/build-a29b7b89691c (ltx-rt a29b7b89691c changed
  C++ in ttnn; copied from blx04): $(ok tip && echo "on the box, import check passed 04:17 EST 12-09" || echo "NOT YET on the box").
  $(cat $D/TIP.txt 2>/dev/null || echo "No device job has run on the tip build here yet: its first job compiles that build's kernels (STOPPED = send it again).")
  A job at the tip names the tasks file tip.env (tree and build), or tipbuild.env (the same with the leaf writer on) for a
  model or shape whose leaves are not built yet.
weights, checked by sha256 against blx04's lists:
  HyperFlow Flash          $T/models/flash ($(s models/flash)): $(m flash)
  base H3: text encoder, VAE, small parts   $T/models/minimax-h3 ($(s models/minimax-h3)): $(m base)
  base H3 transformer      $T/models/minimax-h3/transformer ($(s models/minimax-h3/transformer)): $(m transformer)
  adapters LightX2V 4-step and HyperFlow 8-step   $T/models/lightx2v-h3-turbo ($(s models/lightx2v-h3-turbo)): $(m adapters)
  learned latent upscaler  $T/models/upscaler ($(s models/upscaler)): $(m upscaler)
caches: kernels $T/cache/jit ($(s cache/jit)), traces and weights $T/cache/dit ($(s cache/dit)): the leaves of Flash 10 s 1344x768
  first + last are built. Another model or shape builds its leaves in its first jobs with the tasks file build.env.
the box's state, read when this was written: $G
  state 1, out of service (now): a job goes in while nothing runs or waits in the box's broker and no hold is on it.
  state 2, serving (sulphur's worker holds the broker): only while no user job or stream is on the box, a preemptable job of at
    most 600 s, by the route sulphur named (tt-project/t1597/ROUTE: $R), sulphur told before the first one, and the box
    given back at once for a user job. No ROUTE file: no job beside the worker.
  tt-project/t1597/gate1597.sh check tells the state and says GO (exit 0) or BUSY with the reason (exit 75): it reads Quad's hold,
    the broker's queue and sulphur's own idle check. Never send a job past a BUSY.
a device job, from blx04 in the FastH3 project root (a job of the box's broker; nothing else may open a chip there):
  ttp occupancy $BOX --step test && ttp lock --timeout 1500 $BOX -- tt-project/t1597/submit1597.sh <tag> <budget 150..570 s> <label> <plan> [file under tasks/]
  (it asks the gate, then sends tt-device-mcp run-bg -w $T -t 600 --preemptable '$T/bin/job1597.sh flash ...' and prints the job id;
  exit 75 = BUSY, nothing sent. A chain of jobs: copy tt-project/t1597/chain1597.sh, which uses chainlib's chain_job and holds on BUSY.)
  verdict in $T/jobs/<tag>/result: DONE; STOPPED = stopped on time, send it again and it goes on; REFUSED <why>; FAILED (log
  $T/jobs/<tag>/flash.log). Records: $T/out/<label>/<label>-<clip>.json and .mp4, lossless frames in frames/.
  read-only chip count: ttp lock $BOX -- ssh -o BatchMode=yes $BOX $T/bin/job1597.sh chips   (under 32: no job, a note to Quad)
first job on this lane once READY: task 1591's HyperFlow and LightX2V arms.
rows from this box count only from jobs whose own first clip matches its twin: f201 failed Quad's full tray test (a chip
  dropped in each of two runs; Quad's note 0c6b9d4c9b94fa3c) and stays out of LTX service until the data centre repairs it.
  A job that fails by a chip that does not read is a result: one line to Quad (ttp note --reply 0c6b9d4c9b94fa3c, with the
  chip address and the time), never a reset, reboot or chip write of ours.
rules on this box: never a job over 600 s; never kill a job that is not yours; never reset, power-cycle, write to a chip or change
  TDP or clocks (a reboot is asked of Quad and sulphur, never done by us); no sudo; no login, key or token on the box; touch only
  FastH3's processes and $T; leave Quad's folders (quad-traytest*, quad-triage, quad-fleet*) and the serving tree, units and boot
  settings alone; copies and CPU work at nice 19; write the box's 1-minute load beside every seconds row.
proof:
$(sed 's/^/  /' $D/PROOF.txt 2>/dev/null || echo "  (not written yet)")
EOT
)
echo "$TXT"
[ "${1:-show}" = put ] || exit 0
[ -s $D/PROOF.txt ] || { echo "ready1597: no $D/PROOF.txt: the proof clip is not judged yet, nothing written"; exit 4; }
echo "$TXT" > $D/READY.txt.new && mv $D/READY.txt.new $D/READY.txt
cp $D/READY.txt $P/t1597/READY.new && mv $P/t1597/READY.new $P/t1597/READY
nice -n 19 rsync -a -e "$SSH" $D/READY.txt $BOX:$T/READY && echo "READY_PUT $BOX:$T/READY $(sha256sum < $D/READY.txt | cut -c1-12)"
