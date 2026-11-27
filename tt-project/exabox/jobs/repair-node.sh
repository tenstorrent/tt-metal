#!/bin/bash
# repair-node.sh: exabox device job script for tt-project/exabox/submit.sh (runs on the node inside fh-job.sbatch).
# One board reset attempt on a Galaxy whose chips no longer start ("failed to initialize FW! Try resetting the
# board"), only inside our own sbatch job that holds the whole node:
#   submit.sh <worktree> tt-project/exabox/jobs/repair-node.sh --node <node> --name repair --time 8
# Steps: chips, BDFs and clocks as found; `tt-smi -glx_reset` when it can run here (tt-smi and ipmitool on the
# node, sudo without a password); chips, BDFs and clocks read back; one 4x8 mesh open and close. No reset where
# it cannot run: REPAIR_RESET then says why. Never `tt-smi -r`, no raw IPMI bytes of our own.
# Result lines (repair-<job id>.log in the run folder):
#   REPAIR_RESET=ran|not-run:<why>|failed:<rc>   REPAIR_CHIPS=<before>/<after>   REPAIR_AICLK=<clocks>
#   REPAIR_OPEN=ok|failed:<rc>
# Exit 0 only when the mesh opened with 32 chips.
set -o pipefail
. $FH_BIN/fh-lib.sh
cd $FH_OUT || exit 3
JOB=${SLURM_JOB_ID:-$$}; LOG=repair-$JOB.log
say() { echo "[repair $(date -u +%T)] $*" | tee -a $LOG; }
count() { ls /dev/tenstorrent 2>/dev/null | grep -cE '^[0-9]+$'; }
bdfs() { ls /sys/bus/pci/drivers/tenstorrent 2>/dev/null | grep -E '^[0-9a-f]{4}:' | sort; }
n0=$(count); bdfs > bdf-before-$JOB.txt
say "host=$(hostname -s) chips=$n0 bdfs=$(grep -c . bdf-before-$JOB.txt) aiclk=$(fh_aiclk)"
TS=$(command -v tt-smi); IP=$(command -v ipmitool); why=
[ -n "$TS" ] || why="no tt-smi on the node"
[ -n "$why" ] || [ -n "$IP" ] || why="no ipmitool on the node"
[ -n "$why" ] || sudo -n true 2> /dev/null || sudo -n -l "$IP" > /dev/null 2>&1 || why="no sudo without a password for $USER on the node (tt-smi -glx_reset calls sudo ipmitool)"
if [ -n "$why" ]; then
  RESET="not-run:$why"; say "no reset: $why"
else
  say "tt-smi -glx_reset ($TS)"
  env -u PYTHONPATH -u LD_LIBRARY_PATH timeout -k 10 240 $TS -glx_reset < /dev/null > reset-$JOB.out 2>&1; rrc=$?
  tail -25 reset-$JOB.out | cut -c1-300 | tee -a $LOG
  [ $rrc = 0 ] && RESET=ran || RESET="failed:$rrc"
  sleep 5
  if [ "$(count)" -lt 32 ] && sudo -n true 2> /dev/null; then  # chips missing after the reset: rescan the PCI bus once
    say "$(count) chips after the reset: PCI rescan"; sudo -n sh -c 'echo 1 > /sys/bus/pci/rescan'; sleep 15
  fi
fi
n1=$(count); bdfs > bdf-after-$JOB.txt
gone=$(comm -23 bdf-before-$JOB.txt bdf-after-$JOB.txt | paste -sd' ')
say "after: chips=$n1 bdfs=$(grep -c . bdf-after-$JOB.txt) aiclk=$(fh_aiclk)${gone:+ missing BDFs: $gone}"
# one 4x8 mesh open and close: the step that failed in job 239960 (firmware init of every chip)
orc=3
if [ "$n1" -ge 32 ]; then
  . $FH_BIN/fh-h3-env.sh
  if fh_h3_env $FH_TREE_DIR; then
    TMPDIR=/tmp/fh-$USER-$JOB; mkdir -p $FH_OUT/home $TMPDIR $TT_METAL_CACHE; export TMPDIR HOME=$FH_OUT/home; trap 'rm -rf $TMPDIR' EXIT
    left=$((FH_DEADLINE - $(date +%s) - 20)); [ $left -le 150 ] || left=150
    timeout --foreground -k 10 $left python -u - > open-$JOB.out 2>&1 <<'EOF'
import ttnn
d = ttnn.open_mesh_device(ttnn.MeshShape(4, 8))
n = d.get_num_devices()
print("REPAIR_MESH_DEVICES=%d" % n, flush=True)
ttnn.close_mesh_device(d)
raise SystemExit(0 if n == 32 else 4)
EOF
    orc=$?
    say "mesh open rc=$orc ($(grep -c 'Timeout' open-$JOB.out) timeout lines; $(grep -m1 REPAIR_MESH_DEVICES open-$JOB.out))"
    if [ $orc != 0 ]; then
      say "first error line: $(grep -m1 -nE 'error|Error|FAILED|Traceback' open-$JOB.out | cut -c1-300)"
      tail -20 open-$JOB.out | cut -c1-300 | tee -a $LOG
    fi
  else say "tree $FH_TREE_DIR not ready: mesh open not tried"; fi
else say "under 32 chips: mesh open not tried"; fi
say "REPAIR_RESET=$RESET"; say "REPAIR_CHIPS=$n0/$n1"; say "REPAIR_AICLK=$(fh_aiclk)"
if [ $orc = 0 ]; then say "REPAIR_OPEN=ok"; exit 0; fi
say "REPAIR_OPEN=failed:$orc"; exit 1
