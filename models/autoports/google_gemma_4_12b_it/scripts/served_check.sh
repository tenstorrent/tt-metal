#!/bin/bash
# One-command served check: start the server (unless --name names a running one), run the served probes
# (served_check.py) and tt-inference-server's API parameter suite, then stop the server it started.
#
#   scripts/served_check.sh [--standin] [--name TAG] [--long-tokens N] [--skip-probe] [--skip-api] [--keep]
#                           [--snapshot COMMIT] [--timeout S]   (server job limit, default 600 s: the shared device queue takes jobs of <= 10 min; API_TIMEOUT env bounds the API suite, default 1200 s; it took 697 s on the fused core)
#
# Results: $LOGDIR/served_check.json, $LOGDIR/api/parameter_report_vllm_chat_completions.json, $LOGDIR/api/pytest.log,
# $LOGDIR/summary.json ($LOGDIR is the server run's log directory, see serve.sh).
# The API suite reads message.content, so it runs against a server started with thinking off (--no-thinking).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
TT_METAL=$(cd "$HERE/../../../.." && pwd)
PY=$TT_METAL/python_env/bin/python
SUITE=/home/ttuser/bringup-gemma4-12b-p150/work/tt-inference-server
NAME=check; STANDIN=(); SNAP=(); LONG=10000; PROBE=1; API=1; KEEP=0; TIMEOUT=600; API_TIMEOUT=${API_TIMEOUT:-1200}
while [ $# -gt 0 ]; do
  case $1 in
    --standin) STANDIN=(--standin) ;;
    --name) NAME=$2; shift ;;
    --long-tokens) LONG=$2; shift ;;
    --skip-probe) PROBE=0 ;;
    --skip-api) API=0 ;;
    --keep) KEEP=1 ;;
    --timeout) TIMEOUT=$2; shift ;;
    --snapshot) SNAP=(--snapshot "$2"); shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
ENVF=/home/ttuser/bringup-gemma4-12b-p150/work/serve/$NAME/server.env
STARTED=0
if [ ! -f "$ENVF" ]; then
  "$HERE/serve.sh" start --name "$NAME" --no-thinking --timeout "$TIMEOUT" "${STANDIN[@]}" "${SNAP[@]}" || exit 1
  STARTED=1
fi
# shellcheck disable=SC1090
. "$ENVF"
RC=0
if [ $PROBE = 1 ]; then
  "$PY" "$HERE/served_check.py" --url "$URL" --model "$MODEL" --out "$LOGDIR" --long-tokens "$LONG" \
    --stats "$STATS" 2>&1 | tee "$LOGDIR/served_check.log" || RC=1
fi
if [ $API = 1 ]; then
  mkdir -p "$LOGDIR/api"
  git -C "$SUITE" rev-parse HEAD > "$LOGDIR/api/suite_commit.txt"
  (cd "$SUITE" && PYTHONPATH=$SUITE timeout "$API_TIMEOUT" .venv/bin/python -m pytest llm_module/test_vllm_chat_completions.py -q \
     -p no:cacheprovider --endpoint-url "$URL/v1/chat/completions" --model-name "$MODEL" \
     --output-path "$LOGDIR/api" --task-name vllm_chat_completions) > "$LOGDIR/api/pytest.log" 2>&1 || RC=1
  tail -30 "$LOGDIR/api/pytest.log"
fi
"$PY" - "$LOGDIR" <<'EOF'
import json, os, sys
d = sys.argv[1]
out = {}
for name, path in (("probe", "served_check.json"), ("api", "api/parameter_report_vllm_chat_completions.json")):
    try:
        out[name] = json.load(open(os.path.join(d, path)))
    except Exception as e:
        out[name] = {"missing": repr(e)}
try:
    out["adapter_stats"] = json.load(open(os.path.join(d, "stats.json")))
except Exception:
    pass
json.dump(out, open(os.path.join(d, "summary.json"), "w"), indent=1)
print("summary:", os.path.join(d, "summary.json"))
EOF
if [ $STARTED = 1 ] && [ $KEEP = 0 ]; then "$HERE/serve.sh" stop --name "$NAME"; fi
exit $RC
