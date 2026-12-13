#!/bin/bash
# FastH3 task 1731, blx04 side: the set-up of the lane folder on yyz2-d35u02 with no device: small files, venv, the
# build of the tip (rsync from blx04, rate-limited, beside the Flash and base fetches from public Hugging Face on the
# box), the import check, then PROOF_READY; after it the other weights, each on its own (a failure does not stop the
# next). A box step is refused (75) while a device job runs there and is held back while the lane wants the device
# ($D/chain/device-wants): CPU steps never run on the host beside a device job.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-d35u02; T=/mnt/raid/smarton/fasth3-d35u02
D=/home/smarton/fasth3/data/t1731; HF=https://huggingface.co
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"; X="$SSH -o ServerAliveInterval=30 $BOX $T/bin/box1731.sh"
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
mkdir -p $D/chain
cpu() {
  local i rc
  for i in $(seq 160); do
    if [ -e $D/chain/device-wants ]; then sleep 30; continue; fi
    $X "$@"; rc=$?; [ $rc = 75 ] || return $rc; sleep 30
  done
  return 75
}
step() {
  local rc
  say "step: $(echo "$*" | cut -c1-120)"
  cpu "$@" > $D/chain/step.out 2>&1; rc=$?
  grep -av Pseudo $D/chain/step.out | tail -n 3 | cut -c1-240
  say "rc $rc: $1 ${2:-}"
  return $rc
}
say "small files"
$P/t1731/stage1731.sh small > $D/setup-small.log 2>&1 || { say "SETUP_NO: small rc $?"; tail -n 8 $D/setup-small.log | cut -c1-240; exit 3; }
step venv || { say "SETUP_NO: venv"; exit 3; }
say "build rsync in the background (log $D/setup-build.log)"
$P/t1731/stage1731.sh build > $D/setup-build.log 2>&1 &
bpid=$!
$P/t1731/stage1731.sh weights > $D/setup-weights.log 2>&1; wrc=$?
grep -aE 'FETCH_END|SHA_OK|SHA_BAD' $D/setup-weights.log | cut -c1-200
say "weights (flash, base parts) rc $wrc"
wait $bpid; brc=$?
if [ $brc != 0 ]; then
  say "build rsync rc $brc: once more (it resumes)"
  $P/t1731/stage1731.sh build >> $D/setup-build.log 2>&1; brc=$?
fi
[ $brc = 0 ] || { say "SETUP_NO: build rsync rc $brc"; tail -n 6 $D/setup-build.log | cut -c1-240; exit 4; }
if [ $wrc != 0 ]; then
  say "weights once more"
  $P/t1731/stage1731.sh weights >> $D/setup-weights.log 2>&1 || { say "SETUP_NO: weights"; tail -n 8 $D/setup-weights.log | cut -c1-240; exit 5; }
fi
step check || { say "SETUP_NO: import check"; exit 6; }
touch $D/PROOF_READY; say "PROOF_READY: tree, env, build, Flash and base parts are on $BOX"
step fetch transformer; step sha SHA256SUMS.minimax-h3 models/minimax-h3 transformer transformer
step get lightx2v $HF/lightx2v/Minimax-h3-Turbo/resolve/ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
  97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
step get v1t $HF/TenStrip/10Eros-Max/resolve/e2411fbe43e7a4629e271aba9aad68fe3a5c0137/10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors \
  204b9a5de0284e15f9c539a67bb82cf8cd39a8050041d0c859aae7cfbbdb476b models/v1/v1t.safetensors
step ups
step get hyperflow8 $HF/VideoRebirthAI/hyperflow/resolve/5bde94d7de3e78dafa2abc43ee2f280a1cb244e8/minimax_h3_hyperflow_8step_v1.0.safetensors \
  9297f4505bfdef59c3014d11274411809c19b0abfe26161cab2b425a696df447 models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
step get mystic $HF/yufusoft/MysticXXX_MMH3-V5/resolve/045ba85eb065c9592c10605e1870aacf370a62e5/MysticXXX_MMH3-V5.safetensors \
  4168917daeb6e570a004bc6994f73d091b9f3e887f7e946bd00c0f2f7573e5f3 models/mystic-h3/MysticXXX_MMH3-V5.safetensors
say "SETUP_END markers: $($SSH $BOX "cd $T && ls -d DONE-* | tr '\n' ' '; df -h --output=avail /mnt/raid | tail -n 1" 2>&1 | grep -av Pseudo | tr '\n' ' ' | cut -c1-400)"
