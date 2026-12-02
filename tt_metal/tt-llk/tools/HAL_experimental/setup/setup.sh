#!/usr/bin/env bash
# Build the isolated experiment arms under $EXP/{tt,hal} (ARMS overrides the list).
# Layout per arm: repo/tt_metal/tt-llk (the agent's git repo), plus the read-only headers the LLK test build pulls from
# outside tt-llk (tt_metal/hw, tt_metal/hostdevcommon, ttnn/.../experimental); identical in both arms.
set -euo pipefail
source "$(dirname "$0")/../env.sh"; need EXP MAIN_REPO HAL_REPO SHARED_DIR
VENV_TARGET=$(readlink -f $MAIN_REPO/tt_metal/tt-llk/tests/.venv)
SFPI_SRC=$(readlink -f $MAIN_REPO/tt_metal/tt-llk/tests/sfpi)
OUTSIDE="tt_metal/hw tt_metal/hostdevcommon tt_metal/sfpi-info.sh tt_metal/sfpi-version ttnn/cpp/ttnn/operations/experimental"

mkdir -p $SHARED_DIR
[[ -d $SHARED_DIR/sfpi ]] || cp -a "$SFPI_SRC" $SHARED_DIR/sfpi

for arm in ${ARMS:-tt hal}; do
  src=$MAIN_REPO; [[ $arm == hal ]] && src=$HAL_REPO
  A=$EXP/$arm
  [[ -e $A ]] && { echo "$A exists, refusing to overwrite"; exit 1; }
  mkdir -p $A/{queue,tmp,config,bin,repo}
  ( cd $MAIN_REPO && git archive --format=tar HEAD $OUTSIDE ) | tar -x -C $A/repo
  L=$A/repo/tt_metal/tt-llk
  mkdir -p $L
  ( cd $src/tt_metal/tt-llk && git archive --format=tar HEAD . ) | tar -x -C $L
  rm -rf $L/.claude $L/perf_data $L/tests/.venv $L/tests/sfpi
  # One .claude for both arms (the HAL tree's has chip_queue.py); the hal-port skill is port guidance, not LLK infra.
  mkdir -p $L/.claude && ( cd $HAL_REPO/tt_metal/tt-llk/.claude && git archive --format=tar HEAD . ) | tar -x -C $L/.claude
  rm -rf $L/.claude/skills/hal-port
  mkdir -p $L/perf_data
  ln -s "$VENV_TARGET" $L/tests/.venv
  ln -s $SHARED_DIR/sfpi $L/tests/sfpi
  ( cd $L && git init -q && git add -A && git -c user.name=exp -c user.email=exp@localhost commit -q -m "Baseline." )
  [[ -n ${CLAUDE_CREDENTIALS:-} ]] && cp "$CLAUDE_CREDENTIALS" $A/config/
  : > $A/log.jsonl
done
echo OK
