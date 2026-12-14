#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# run_gpqa.py held against the harness the team runs (inspect-ai + openbench, the gpqa_diamond_shuffled task) on the
# same questions and the same endpoint: the request bodies the server received from each, and per question the
# prompt, the target, the extracted answer and the score.
#
#   crosscheck_inspect.sh <questions.jsonl> <work dir> [port]
#
# Starts its own decode server on the scripted chat model (CPU, no device) with --dump-bodies, runs both, compares,
# stops the server. inspect / openbench try to fetch files from the internet when they start (openbench's task
# registry); this script points HTTP(S)_PROXY at a closed local port so that nothing but the local endpoint is
# reached, and gives them an empty HOME and Hugging Face cache.
: "${HY4_HOST_ROOT:?set HY4_HOST_ROOT to the directory that holds the work area of this host}"
set -euo pipefail
[ $# -ge 2 ] || { sed -n '5,15p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
DATA=$(realpath "$1"); X=$(realpath -m "$2"); PORT=${3:-18760}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EVALENV=${EVALENV:-$HY4_HOST_ROOT/mm/evalenv}
[ -e "$X" ] && { echo "$X exists" >&2; exit 2; }
ss -ltn | grep -q ":$PORT " && { echo "port $PORT is in use" >&2; exit 2; }
mkdir -p "$X/bodies" "$X/home" "$X/hf"
SERVE_ARGS=(--dump-bodies "$X/bodies" --model-arg max_positions=8192)
[ -n "${MODEL:-}" ] && SERVE_ARGS+=(--served-name "$MODEL")
"$HERE/../serve_decode.sh" scripted "$PORT" "${SERVE_ARGS[@]}" > "$X/server.log" 2>&1 &
SERVER=$!
trap 'kill -INT $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 60); do curl -sf "localhost:$PORT/health" > /dev/null && break; sleep 0.5; done
URL=http://127.0.0.1:$PORT/v1
MODEL=${MODEL:-$(curl -sf "$URL/models" | "$EVALENV/bin/python" -c 'import json, sys; print(json.load(sys.stdin)["data"][0]["id"])')}

HF_HOME=$X/hf "$HERE/run_gpqa.sh" --base-url "$URL" --data "$DATA" --out "$X/ours" > "$X/ours.log" 2>&1
mkdir "$X/bodies_ours" && mv "$X"/bodies/*.json "$X/bodies_ours/"

(cd "$HERE" && env -i PATH=/usr/bin:/bin HOME="$X/home" TT_BASE_URL="$URL" TT_API_KEY=none HF_HOME="$X/hf" \
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 \
    HTTPS_PROXY=http://127.0.0.1:9 HTTP_PROXY=http://127.0.0.1:9 NO_PROXY=127.0.0.1,localhost \
    "$EVALENV/bin/inspect" eval inspect_local_task.py@gpqa_local -T path="$DATA" --model "openai-api/tt/$MODEL" \
    --max-connections 8 --log-dir "$X/inspect_logs" --log-format json --display plain > "$X/inspect.log" 2>&1)
mkdir "$X/bodies_inspect" && mv "$X"/bodies/*.json "$X/bodies_inspect/"

"$EVALENV/bin/python" -I - "$X" <<'PY'
import glob, json, sys
x = sys.argv[1]
ours = [json.load(open(f)) for f in sorted(glob.glob(f"{x}/bodies_ours/*.json"))]
insp = [json.load(open(f)) for f in sorted(glob.glob(f"{x}/bodies_inspect/*.json"))]
canon = lambda bodies: sorted(json.dumps(b, sort_keys=True, ensure_ascii=False) for b in bodies)
log = json.load(open(glob.glob(f"{x}/inspect_logs/*.json")[0]))
recs = {r["id"]: r for r in map(json.loads, open(f"{x}/ours/records.jsonl"))}
agree = 0
for s in log["samples"]:
    r, score = recs[s["id"]], list(s["scores"].values())[0]
    user = [m for m in s["messages"] if m["role"] == "user"][0]["content"]
    agree += (user, s["target"], score["answer"], score["value"] == "C") == (r["prompt"], r["target"], r["answer"], r["correct"])
metrics = {m: v["value"] for sc in log["results"]["scores"] for m, v in sc["metrics"].items()}
summary = json.load(open(f"{x}/ours/summary.json"))
same_bodies = canon(ours) == canon(insp)
print(f"request bodies: ours {len(ours)}, inspect {len(insp)}, identical as sets: {same_bodies}; fields {sorted({k for b in insp for k in b})}")
print(f"samples: {len(log['samples'])}, agreeing on prompt, target, extracted answer and score: {agree}")
print(f"accuracy: ours {summary['accuracy']:.6f} +/- {summary['stderr']:.6f}, inspect {metrics['accuracy']:.6f} +/- {metrics['stderr']:.6f}")
ok = same_bodies and agree == len(log["samples"]) == len(recs) and abs(summary["accuracy"] - metrics["accuracy"]) < 1e-12
print("CROSSCHECK", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
PY
