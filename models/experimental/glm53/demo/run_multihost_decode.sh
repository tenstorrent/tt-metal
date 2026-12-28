#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
#
# GLM-5.3 pipeline-parallel decode over two Wormhole Galaxies, one per host: the two hosts are the ranks of ONE tt-run
# job, each its own 8x4 mesh of a two-mesh fabric (as deepseek_v41_flash's run_d_p_servers.sh joins its prefill and
# decode Galaxies). The control plane of a two-mesh fabric all-gathers over every rank when it starts, so both come up
# together, and one exiting ends the job. Every rank runs test_full_model_decode_demo.py; rank 0 (this host) drives
# the first stages, rank 1 the rest, and the stage links across the hosts are rank-scoped D2D sockets.
#
# Run on the first host from the repo root, venv active. The second host has the same checkout, built, at the same
# path (tt-run starts its rank there), the GLM-5.3 checkpoint, and an expert cache of ITS layers
# (tools/fill_expert_cache.py --layers ...); it takes passwordless ssh at PEER_IP. The MPI interface is the one each
# host routes to the other through; MPI_IFACE overrides it.
#
#   PEER_IP=... models/experimental/glm53/demo/run_multihost_decode.sh            # 78 layers + MTP, TP8, 8 stages
#   GLM53_MTP=0 PEER_IP=... models/experimental/glm53/demo/run_multihost_decode.sh   # no MTP: 16 layers a stage
#
# The default is 8 TP8 stages: the 78 layers balanced over stages 0-6 (GLM53_MODEL_STAGES=7), the MTP head alone on
# stage 7 (GLM53_MTP_STAGE=1, the speculative verify step GLM53_MTP=1; GLM53_MTP=score drafts without verifying). The
# pipeline wraps around this host: stage 0 and stages 5-7 (the model's last stage with the LM head, and the MTP stage)
# on rank 0, stages 1-4 on rank 1 -- the prompt, the tokens read back and the token loop stay on this host, and the
# hidden stream crosses the hosts at 0 -> 1 and 4 -> 5. GLM53_STAGE_RANKS overrides the placement.
#
# --pmoe: the MoE layers on a persistent TP16 MoE server on each Galaxy (mesh columns 1-2; tt/decode/persistent_moe.py),
# the attention on the two TP8 columns beside it. So 4 stages (starts 0, 22, 42, 62; ranks 0,1,1,0), the MTP head on the
# last one, and again the prompt, the tokens and the token loop on this host. A server holds 37 layers' experts: rank 0's
# serves layers 3-21, 62-77 and the MTP's 78, rank 1's 22-58, and 59-61 stay in their stage. Each host needs its server's
# layers in the server cache (tools/fill_pmoe_cache.py). With --serve too; GLM53_MTP=0 leaves the MTP head out:
#
#   PEER_IP=... models/experimental/glm53/demo/run_multihost_decode.sh --pmoe
#
# GLM53_DRAFTER=dflash2: speculative decode with the DFlash 2 drafter in place of the MTP head, GLM53_BLOCK tokens a
# verify step (the drafter makes 7 drafts; a smaller block verifies the first ones). With --pmoe the drafter runs on the
# model's last stage, else on a stage of its own (the 8th):
#
#   GLM53_DRAFTER=dflash2 PEER_IP=... models/experimental/glm53/demo/run_multihost_decode.sh --pmoe
#
# --split: no second host; this Galaxy split into two 8x2 meshes, one per rank (wh_galaxy_split_two_8x2 descriptor,
# rank bindings discovered by tt-run's new mode), so the same
# cross-rank sockets run on one host -- a check of the multi-host path that needs one machine:
#
#   models/experimental/glm53/demo/run_multihost_decode.sh --split               # 64 layers: 2 stages a rank
#
# --link-check: instead of the model, demo/multihost_link_check.py passes rows over the boundary sockets both ways and
# checks them byte for byte (run it first on a new pair of hosts, and after re-cabling or a reset):
#
#   PEER_IP=... models/experimental/glm53/demo/run_multihost_decode.sh --link-check
#
# --serve: instead of the demo, demo/server.py's OpenAI-compatible HTTP server on the same model; rank 0 (this host)
# serves, the other rank takes the same steps (GLM53_SERVE_PORT, default 8000, and the rest of its GLM53_SERVE_*):
#
#   PEER_IP=... models/experimental/glm53/demo/run_multihost_decode.sh --serve
#
# --prefill: instead of the decode, tests/prefill/test_prefill_pipeline.py: the prefill of all 78 layers, the first half
# of them on this host, timed against prompt length (GLM53_LENGTHS, GLM53_LENGTHS_REPEATS). GLM53_PREFILL_STAGES=8 (the
# default) is a pipeline of 8 stages, each one 8-chip column (TP8); 2 is a stage a Galaxy (SP8 x TP4). A host that lacks
# its layers in that layout's weight cache converts them from the checkpoint first, about half a minute a layer:
#
#   PEER_IP=... models/experimental/glm53/demo/run_multihost_decode.sh --prefill
#
# GLM53_FABRIC=ring: the 8-chip columns as rings (the torus-Y descriptor) instead of lines; not with --split.
#
# The demo's settings pass through the environment (GLM53_TP, GLM53_DECODE_LAYERS, GLM53_LAYERS_PER_STAGE,
# GLM53_STAGES_PER_RANK, GLM53_MAX_NEW_TOKENS, ...): tt-run forwards only TT_* variables to a remote rank (and an
# -x in --mpi-args reaches only rank 0's app context), so every GLM53_* / GLM_* one set here goes on the ranks'
# command line (env K=V ...). Logs are tagged [1,0] / [1,1] by rank.
set -euo pipefail

SCRIPT=models/experimental/glm53/demo/run_multihost_decode.sh
TEST=models/experimental/glm53/tests/decode/test_full_model_decode_demo.py
CFG=tests/tt_metal/distributed/config

if [ -z "${OMPI_COMM_WORLD_RANK:-}" ]; then
  [ -f "$SCRIPT" ] || { echo "run from the repo root" >&2; exit 2; }
  export TT_METAL_HOME=$PWD
  export GLM53_TP=${GLM53_TP:-8}
  split=0 pmoe=0
  for arg in "$@"; do
    case "$arg" in
      --split) split=1 ;;
      --pmoe) pmoe=1 ;;
      --link-check) export GLM53_MULTIHOST_RUN=link ;;
      --serve) export GLM53_MULTIHOST_RUN=serve ;;
      --prefill)
        export GLM53_MULTIHOST_RUN=prefill GLM53_FABRIC=ring
        # A virtual channel of its own for the traffic between the Galaxies takes router buffers from the collectives
        # (a chunk: 1.12 s against 0.78 s). Without it that traffic must not meet the collectives: it does not here, an
        # activation moves only while both ends wait for it, one hop along the axis the collectives do not use.
        export TT_METAL_FABRIC_DISABLE_INTERMESH_VC=${TT_METAL_FABRIC_DISABLE_INTERMESH_VC:-1} ;;
      *) echo "unknown argument $arg" >&2; exit 2 ;;
    esac
  done
  rank_cmd() {  # the ranks' command: every GLM53_* / GLM_* variable set here, then this script
    local v cmd=(env)
    for v in $(compgen -e | grep -E '^GLM(53)?_'); do cmd+=("$v=${!v}"); done
    cmd+=(bash "$PWD/$SCRIPT")
    local a
    for a in "${cmd[@]}"; do  # plain words as they are: %q escapes commas ("0\,14"), and the backslash reaches the ranks
      if [[ $a =~ ^[A-Za-z0-9_.,:/=+-]*$ ]]; then printf '%s ' "$a"; else printf '%q ' "$a"; fi
    done
  }
  [ $split = 0 ] || [ $pmoe = 0 ] || { echo "--pmoe needs whole Galaxies (not --split)" >&2; exit 2; }
  case "${GLM53_FABRIC:-line}" in
    line) bindings=dual_wh_galaxy_8x4_two_mesh_rank_bindings.yaml ;;
    ring)
      bindings=dual_wh_galaxy_8x4_two_mesh_torus_y_rank_bindings.yaml
      # at O3 the ring + inter-mesh router is 60 bytes too big for the ethernet cores' 16 KB of code
      export TT_METAL_FABRIC_OPT_LEVEL=${TT_METAL_FABRIC_OPT_LEVEL:-O2} ;;
    *) echo "GLM53_FABRIC must be line or ring" >&2; exit 2 ;;
  esac
  [ $split = 0 ] || [ "${GLM53_FABRIC:-line}" = line ] || { echo "GLM53_FABRIC=ring needs whole Galaxies (not --split)" >&2; exit 2; }
  if [ $split = 1 ]; then
    export GLM53_MESH_SHAPE=8x2 GLM53_DECODE_LAYERS=${GLM53_DECODE_LAYERS:-64}
    export GLM53_LAYERS_PER_STAGE=${GLM53_LAYERS_PER_STAGE:-16}
    echo "one host, the Galaxy as two 8x2 meshes: ${GLM53_DECODE_LAYERS} layers, ${GLM53_LAYERS_PER_STAGE} a stage"
    exec tt-run -m tests/tt_metal/tt_fabric/custom_mesh_descriptors/wh_galaxy_split_two_8x2.textproto \
      --hosts "$(hostname)" --mpi-args "--bind-to none --tag-output" $(rank_cmd)
  fi
  export GLM53_MESH_SHAPE=8x4 GLM53_DECODE_LAYERS=${GLM53_DECODE_LAYERS:-78}
  export GLM53_LAYERS_PER_STAGE=${GLM53_LAYERS_PER_STAGE:-16}
  if [ -n "${GLM53_DRAFTER:-}" ]; then
    export GLM53_MTP=${GLM53_MTP:-0} GLM53_BLOCK=${GLM53_BLOCK:-8}
    if [ $pmoe = 0 ]; then
      export GLM53_MODEL_STAGES=${GLM53_MODEL_STAGES:-7} GLM53_STAGE_RANKS=${GLM53_STAGE_RANKS:-0,1,1,1,1,0,0,0}
    fi
  fi
  if [ $pmoe = 1 ]; then
    export GLM53_PMOE_LAYERS=${GLM53_PMOE_LAYERS:-3-58,62-78} GLM53_PMOE_RANKS=${GLM53_PMOE_RANKS:-0,1}
    export GLM53_STAGE_STARTS=${GLM53_STAGE_STARTS:-0,22,42,62} GLM53_STAGE_RANKS=${GLM53_STAGE_RANKS:-0,1,1,0}
    export GLM53_MTP_STAGE=${GLM53_MTP_STAGE:-0}
  fi
  # 8 stages: the model over 7 (balanced), the MTP head alone on the 8th; stage 0 and stages 5-7 on this host
  export GLM53_MTP=${GLM53_MTP:-1}
  [ "$GLM53_MTP" = 0 ] || export GLM53_MTP_STAGE=${GLM53_MTP_STAGE:-1}
  [ "${GLM53_MTP_STAGE:-0}" != 1 ] || export GLM53_MODEL_STAGES=${GLM53_MODEL_STAGES:-7}
  [ -n "${PEER_IP:-}" ] || { echo "set PEER_IP to the second host's IP (or pass --split)" >&2; exit 2; }
  route=$(ip -o route get "$PEER_IP") || { echo "no route to PEER_IP=$PEER_IP" >&2; exit 2; }
  iface=$(sed -n 's/.* dev \([^ ]*\).*/\1/p' <<<"$route")
  src=$(sed -n 's/.* src \([^ ]*\).*/\1/p' <<<"$route")
  remote=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$PEER_IP" bash -s -- "$src" <<'REMOTE'
hostname
ip -o route get "$1" | sed -n 's/.* dev \([^ ]*\).*/\1/p'
REMOTE
  ) || { echo "ssh to PEER_IP=$PEER_IP failed (the launch needs passwordless ssh there)" >&2; exit 2; }
  HOST0=$(hostname)
  HOST1=$(sed -n 1p <<<"$remote")
  # MPI ssh-es to rank 1 by the name --host gives it: the peer's hostname only when this host resolves it (DNS,
  # /etc/hosts), else PEER_IP. The rankfile always names the hostname: the peer's daemon registers under it.
  SSH1=$HOST1
  getent hosts "$HOST1" >/dev/null || SSH1=$PEER_IP
  peer_iface=$(sed -n 2p <<<"$remote")
  if [ -z "${MPI_IFACE:-}" ]; then
    [ -n "$iface" ] && [ -n "$peer_iface" ] || { echo "no interface between the hosts; set MPI_IFACE" >&2; exit 2; }
    if [ "$peer_iface" = "$iface" ]; then
      MPI_IFACE=$iface
    else  # each host rejects the other's interface name: name the subnet they share instead
      MPI_IFACE=$(python3 -c "import ipaddress, sys; print(ipaddress.ip_interface(sys.argv[1]).network)" \
        "$(ip -o -4 addr show dev "$iface" | awk '{print $4}' | head -1)")
    fi
  fi
  if [ "${GLM53_MTP_STAGE:-0}" = 1 ]; then
    layout="${GLM53_DECODE_LAYERS} layers over ${GLM53_MODEL_STAGES} stages + an MTP stage (GLM53_MTP=$GLM53_MTP)"
  elif [ -n "${GLM53_PMOE_LAYERS:-}" ]; then
    layout="${GLM53_DECODE_LAYERS} layers, stages from ${GLM53_STAGE_STARTS:-every $GLM53_LAYERS_PER_STAGE}, MoE servers"
    layout+=" on ranks ${GLM53_PMOE_RANKS:-0} (layers $GLM53_PMOE_LAYERS), GLM53_MTP=$GLM53_MTP"
  else
    layout="${GLM53_DECODE_LAYERS} layers, ${GLM53_LAYERS_PER_STAGE} a stage"
  fi
  echo "rank 0: $HOST0, rank 1: $HOST1 (ssh $SSH1), MPI interface: $MPI_IFACE; $layout"
  rankfile=$(mktemp /tmp/glm53_multihost.XXXXXX.rankfile)
  printf 'rank 0=%s slot=0\nrank 1=%s slot=0\n' "$HOST0" "$HOST1" > "$rankfile"
  exec tt-run --rank-binding $CFG/$bindings \
    --mpi-args "--host $HOST0,$SSH1 --map-by rankfile:file=$rankfile \
      --mca btl self,tcp --mca btl_tcp_if_include $MPI_IFACE \
      --bind-to none --tag-output" \
    $(rank_cmd)
fi

cd "$TT_METAL_HOME"
export PYTHONPATH=$TT_METAL_HOME LD_LIBRARY_PATH=$TT_METAL_HOME/build/lib VIRTUAL_ENV=$TT_METAL_HOME/python_env
echo "rank $OMPI_COMM_WORLD_RANK on $(hostname): $(env | grep -E '^GLM(53)?_' | sort | tr '\n' ' ')"
if [ "${GLM53_MULTIHOST_RUN:-}" = link ]; then
  exec "$TT_METAL_HOME/python_env/bin/python" models/experimental/glm53/demo/multihost_link_check.py
fi
if [ "${GLM53_MULTIHOST_RUN:-}" = serve ]; then
  exec "$TT_METAL_HOME/python_env/bin/python" -m models.experimental.glm53.demo.server
fi
if [ "${GLM53_MULTIHOST_RUN:-}" = prefill ]; then
  TEST=models/experimental/glm53/tests/prefill/test_prefill_pipeline.py
fi
exec "$TT_METAL_HOME/python_env/bin/python" -m pytest -s -p no:cacheprovider "$TEST"
