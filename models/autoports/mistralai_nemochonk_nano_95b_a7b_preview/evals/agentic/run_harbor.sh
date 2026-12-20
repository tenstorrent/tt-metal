#!/bin/bash
# Harbor agentic evals from the card, in AA's Intelligence Index setup: mini-swe-agent 2.4.6 (default interactive config
# mini.yaml, tool-calling bash, no compaction), run on the HOST (mswea_host_agent.py), commands executed in the task container.
#   BASE_URL=http://127.0.0.1:<proxy port>/v1 MODEL=mistralai/NemoChonk-Nano-95B-A7B-Preview OUT=<run dir> \
#     run_harbor.sh tb41-poc|tb41|tbsci-poc|tbsci|tb41-stub|tbsci-stub [extra harbor run args]
# Env: TB_N (concurrent trials), TB_K (samples per task; AA: 3), TB_TASKS (space-separated names, overrides the phase list),
#      TB_TIMEOUT_MULT (agent timeout multiplier; full runs 1 = the tasks' own 8 h, PoC 0.25 = 2 h), EFFORT (max).
# Why not Vibe / in-container agents: the host firewall (iptables, tk-evals-block) drops NEW connections from docker bridges to
# the host, so an agent inside the task container cannot reach the server (AGENTIC_EVALS_PLAN.md).
set -euo pipefail
A="$(cd "$(dirname "$0")" && pwd)"
ROOT=/home/ttuser/bringup-nemochonk-claude
HV=$ROOT/evalenv-harbor
: "${BASE_URL:?}" "${MODEL:?}" "${OUT:?}"
w="${1:?which eval}"; shift
TB41=$ROOT/evaldata/agentic/tb41/terminal-bench                  # terminal-bench/terminal-bench@4.1.0 (66 tasks)
TBSCI=$ROOT/evaldata/agentic/tbsci/terminal-bench-science         # terminal-bench-science/terminal-bench-science@0.1.0 (70)
GPU_TASKS="fp8-rmsnorm-gemm jax-speedrun-gpu math-eval-grader"     # TB 4.1 tasks with gpus = 1: cannot run on this host
TB41_POC="html-js-filter cargo-flight-dispatch pretrain-shard-corruption"
TBSCI_POC="symbolic-regression traffic-flux-inversion duan-thesis"
all_but_gpu() { ls $TB41 | grep -vxF -f <(tr ' ' '\n' <<< "$GPU_TASKS") | tr '\n' ' '; }
case "$w" in
  tb41-poc)   DS=$TB41;  tasks=${TB_TASKS:-$TB41_POC};      N=${TB_N:-3};  K=${TB_K:-1}; STEPS=500;  REF=32.8 ;;
  tb41)       DS=$TB41;  tasks=${TB_TASKS:-$(all_but_gpu)}; N=${TB_N:-8};  K=${TB_K:-1}; STEPS=500;  REF=32.8 ;;
  tbsci-poc)  DS=$TBSCI; tasks=${TB_TASKS:-$TBSCI_POC};     N=${TB_N:-3};  K=${TB_K:-1}; STEPS=1000; REF=18.1 ;;
  tbsci)      DS=$TBSCI; tasks=${TB_TASKS:-$(ls $TBSCI | tr '\n' ' ')}; N=${TB_N:-8}; K=${TB_K:-1}; STEPS=1000; REF=18.1 ;;
  tb41-stub)  DS=$TB41;  tasks=${TB_TASKS:-$TB41_POC};      N=${TB_N:-3};  K=1;          STEPS=500;  REF=100 ;;
  tbsci-stub) DS=$TBSCI; tasks=${TB_TASKS:-$TBSCI_POC};     N=${TB_N:-3};  K=1;          STEPS=1000; REF=100 ;;
  *) echo "unknown agentic eval $w"; exit 2 ;;
esac
# TB_SAMPLE=n [TB_SEED=s] [TB_EXCLUDE="a b"]: a seeded random subset of n tasks (after removing TB_EXCLUDE), for a run that
# cannot cover the whole set; TB_DEADLINE_UTC=<ISO time>: stop Harbor (SIGINT) at that time and score the trials finished by then.
if [ -n "${TB_SAMPLE:-}" ]; then
  tasks=$(python3 -c "import random,sys; t=[x for x in sys.argv[3].split() if x not in sys.argv[4].split()]; random.Random(int(sys.argv[2])).shuffle(t); print(' '.join(sorted(t[:int(sys.argv[1])])))" \
          "$TB_SAMPLE" "${TB_SEED:-0}" "$tasks" "${TB_EXCLUDE:-}")
fi
TLIM=(); if [ -n "${TB_DEADLINE_UTC:-}" ]; then
  left=$(( $(date -d "$TB_DEADLINE_UTC" +%s) - $(date +%s) )); [ $left -lt 600 ] && { echo "[harbor] deadline too close ($left s)"; exit 3; }
  TLIM=(timeout -s INT -k 900 $left); echo "[harbor] deadline $TB_DEADLINE_UTC ($left s from now)"
fi
# PoC: cap each trial at 2 h (0.25 x the tasks' 8 h) so one runaway trial cannot hold the device job; full runs: the tasks' own
case "$w" in *-poc) TMULT=${TB_TIMEOUT_MULT:-0.25} ;; *) TMULT=${TB_TIMEOUT_MULT:-1} ;; esac
inc=(); for t in $tasks; do inc+=(-i "$t"); done
mkdir -p "$OUT"
if [ "$DS" = "$TB41" ]; then   # prebuilt images: they should be local (Docker Hub anonymous limit, 100 pulls/h for the host)
  missing=$(bash $A/pull_images.sh --check "$DS" $tasks | grep -c '^MISSING' || true)
  [ "$missing" -gt 0 ] && echo "[harbor] WARNING: $missing images not pulled yet; Harbor will pull them (rate limit applies)"
fi
cat > "$OUT/config.json" <<EOF
{"eval": "$w", "dataset_dir": "$DS", "tasks": "$(echo $tasks)", "n_tasks": $(echo $tasks | wc -w),
 "samples_per_task": $K, "concurrent_trials": $N, "step_limit": $STEPS, "command_timeout_s": 30,
 "harness": "mini-swe-agent $($HV/bin/python -c 'import importlib.metadata as m;print(m.version("mini-swe-agent"))') (mini.yaml, InteractiveAgent yolo, litellm tool-calling bash) on the host via Harbor $($HV/bin/harbor --version 2>/dev/null | tail -1) custom agent mswea_host_agent:HostMiniSweAgent; commands via docker compose exec",
 "model": "$MODEL", "api_base": "$BASE_URL", "reasoning_effort": "${EFFORT:-max}",
 "sampling": "temperature 1.0, top_p 1.0, min_p 0.005 sent by the agent (card recipe; AA: 'lab-recommended' temperature)",
 "agent_timeout_multiplier": $TMULT, "network": "task default (public); agent model traffic from the host",
 "excluded_gpu_tasks": "$( [ "$DS" = "$TB41" ] && echo $GPU_TASKS)", "retries": "2, infrastructure errors only",
 "reference": "$REF (card, AA Intelligence Index v5.0.2, mini-swe-agent, 3 repeats)",
 "sample": "${TB_SAMPLE:-all} (seed ${TB_SEED:-0}, excluded: ${TB_EXCLUDE:-none})", "deadline_utc": "${TB_DEADLINE_UTC:-none}",
 "commit": "$(git -C $A rev-parse --short HEAD 2>/dev/null || echo "snapshot $A")", "started_utc": "$(date -u +%FT%TZ)"}
EOF
cat "$OUT/config.json"
# Harbor + the agent loops are host Python: bound their memory (systemd-oomd watches the user slice)
SCOPE=(); command -v systemd-run >/dev/null && SCOPE=(systemd-run --user --scope -q -p MemoryMax=16G)
set +e
PYTHONPATH=$A OPENAI_API_KEY=EMPTY MSWEA_CONFIGURED=true MSWEA_COST_TRACKING=ignore_errors \
MSWEA_GLOBAL_CONFIG_DIR=$OUT/mswea_global \
"${TLIM[@]}" "${SCOPE[@]}" $HV/bin/harbor run -p "$DS" "${inc[@]}" -k "$K" -n "$N" \
  -a mswea_host_agent:HostMiniSweAgent -m "openai/$MODEL" \
  --ak api_base="$BASE_URL" --ak step_limit=$STEPS --ak reasoning_effort="${EFFORT:-max}" \
  --agent-timeout-multiplier "$TMULT" \
  -r 2 --retry-include EnvironmentStartTimeoutError --retry-include AgentSetupTimeoutError \
  --retry-include ImageRegistryUnavailableError --retry-include HealthcheckError --retry-include NetworkConnectionError \
  -o "$OUT/jobs" --job-name "$w" -q -y "$@" > "$OUT/harbor.log" 2>&1
rc=$?
set -e
tail -15 "$OUT/harbor.log"
$HV/bin/python -I $A/summarize_harbor.py "$OUT/jobs/$w" --out "$OUT/summary.json" --ref $REF || true
exit $rc
