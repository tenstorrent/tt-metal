#!/usr/bin/env bash
# usage: run_eval.sh <gpqa10|gpqa198|swe-smoke|swe-short|swe10|swe100|tau2|tau2-pilot|mmlupro|mmlupro-smoke|aime26|aime26-smoke|mrcr|mrcr-smoke|bbeh|bbeh-smoke> <base_url (…/v1)> <model_name> [extra args passed to the runner]
# Results: /home/ttuser/bringup-gemma4-12b-p300/evals/results/<eval>_<ts>.json (+ .replies.jsonl / result.json), logs in evals/logs.
set -euo pipefail
EV=${1:?eval}; URL=${2:?base_url}; MODEL=${3:?model}; shift 3 || true
HERE=$(cd "$(dirname "$0")" && pwd); E=/home/ttuser/bringup-gemma4-12b-p300/evals
export HF_HOME=/home/ttuser/bringup-gemma4-12b-p300/hf
[ -z "${HF_TOKEN:-}" ] && [ -f ~/.cache/huggingface/token ] && export HF_TOKEN=$(cat ~/.cache/huggingface/token)
mkdir -p $E/logs $E/results; LOG=$E/logs/${EV}_$(date +%Y%m%dT%H%M%S).log
cd $HERE; PY=$E/venv/bin/python
case $EV in
  gpqa10|gpqa198) $PY gpqa.py --base-url "$URL" --model "$MODEL" --set $EV "$@" 2>&1 | tee $LOG ;;
  swe-smoke) $PY swe.py --base-url "$URL" --model "$MODEL" --only psf__requests-1142 --workers 1 "$@" 2>&1 | tee $LOG ;;
  swe-short) $PY swe.py --base-url "$URL" --model "$MODEL" --set short --workers 2 "$@" 2>&1 | tee $LOG ;;
  swe10|swe100) $PY swe.py --base-url "$URL" --model "$MODEL" --set $EV "$@" 2>&1 | tee $LOG ;;
  tau2) $PY tau2_run.py --base-url "$URL" --model "$MODEL" "$@" 2>&1 | tee $LOG ;;
  tau2-pilot) $PY tau2_run.py --base-url "$URL" --model "$MODEL" --num-tasks 3 --concurrency 3 "$@" 2>&1 | tee $LOG ;;
  mmlupro) $PY mmlupro.py --base-url "$URL" --model "$MODEL" "$@" 2>&1 | tee $LOG ;;
  mmlupro-smoke) $PY mmlupro.py --base-url "$URL" --model "$MODEL" --n 10 --eval-name mmlupro-smoke "$@" 2>&1 | tee $LOG ;;
  aime26) $PY aime26.py --base-url "$URL" --model "$MODEL" "$@" 2>&1 | tee $LOG ;;
  aime26-smoke) $PY aime26.py --base-url "$URL" --model "$MODEL" --limit 3 --samples 1 --eval-name aime26-smoke "$@" 2>&1 | tee $LOG ;;
  mrcr) $PY mrcr.py --base-url "$URL" --model "$MODEL" "$@" 2>&1 | tee $LOG ;;
  mrcr-smoke) $PY mrcr.py --base-url "$URL" --model "$MODEL" --n 2 --eval-name mrcr-smoke "$@" 2>&1 | tee $LOG ;;
  bbeh) $PY bbeh.py --base-url "$URL" --model "$MODEL" "$@" 2>&1 | tee $LOG ;;
  bbeh-smoke) $PY bbeh.py --base-url "$URL" --model "$MODEL" --limit-per-task 1 --eval-name bbeh-smoke "$@" 2>&1 | tee $LOG ;;
  *) echo "unknown eval $EV"; exit 2 ;;
esac
