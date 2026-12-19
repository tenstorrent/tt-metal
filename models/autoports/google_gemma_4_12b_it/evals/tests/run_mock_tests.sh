#!/usr/bin/env bash
# End-to-end tooling test against the mock server (no model, no ttnn, no vLLM). Uses Docker for the SWE part
# (the two SWE images must exist locally). Everything lands in $EVALS_WORK/test_tmp.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
W="${EVALS_WORK:-/home/ttuser/bringup-gemma4-12b-p150/work/evals}"
T="$W/test_tmp/it_$$"; mkdir -p "$T"
export EVALS_WORK="$W" HF_HOME="${HF_HOME:-/home/ttuser/bringup-gemma4-12b-p150/hf}"
CORE="$W/venvs/core/bin/python"; SWE="$W/venvs/swe/bin/python"
PORT="${MOCK_PORT:-18190}"
MOCK_PID=""
stop() { [ -n "$MOCK_PID" ] && kill "$MOCK_PID" 2>/dev/null || true; MOCK_PID=""; }
trap stop EXIT
start() { stop; "$CORE" "$HERE/mock_server.py" --port "$PORT" "$@" >"$T/mock.log" 2>&1 & MOCK_PID=$!; sleep 1; }
fail() { echo "FAIL: $*"; exit 1; }

echo "== unit tests"; "$CORE" -m pytest "$HERE/tests/test_units.py" -q --noconftest -c /dev/null --rootdir="$HERE" -p no:cacheprovider
"$CORE" "$HERE/tests/fake_gpqa.py" "$T/fake_gpqa.csv"

echo "== GPQA-198 (oracle mock, acc 1.0: expect the score to equal the share of parseable, uncapped replies)"
start --oracle "$T/fake_gpqa.csv" --acc 1.0 --log "$T/req.jsonl"
"$CORE" "$HERE/gpqa.py" --endpoint "http://127.0.0.1:$PORT/v1" --task gpqa198 --csv "$T/fake_gpqa.csv" --out "$T/g198" --max-tokens 2000 --concurrency 16 >"$T/g198.log"
"$CORE" - "$T/g198" <<'P'
import json,sys
d=sys.argv[1]; s=json.load(open(d+"/summary.json")); rs=[json.loads(l) for l in open(d+"/replies.jsonl")]
assert s["n"]==198 and s["errors"]==0
ok=sum(1 for r in rs if r["finish_reason"]=="stop" and r["pred"] is not None)
assert s["k"]==ok==sum(r["correct"] for r in rs), (s["k"],ok)
assert all(r["response_id"] and r["usage"]["completion_tokens"]>0 for r in rs)
assert all(r["request"]["top_k"]==64 and r["request"]["top_p"]==0.95 and r["request"]["temperature"]==1.0 and r["request"]["stream"] is False and r["request"]["chat_template_kwargs"]=={"enable_thinking":True} for r in rs)
print("gpqa ok", s["text"])
P
"$CORE" "$HERE/scan.py" "$T/g198" | head -3
echo "== launcher: GPQA-10 writes flags.json"
python3 "$HERE/run_eval.py" gpqa10 --endpoint "http://127.0.0.1:$PORT" --csv "$T/fake_gpqa.csv" --results-root "$T/results" --tag mock --max-tokens 3000 >/dev/null
test -f "$T"/results/*_gpqa10_mock/flags.json || fail "no flags.json"

echo "== SWE: gold patch passes the verifier (psf__requests-1142), fetch is audited"
"$SWE" - <<P
import datasets
ds=datasets.load_dataset("parquet",data_files="$W/data/swe_verified_c104f840/data/test-00000-of-00001.parquet",split="train")
open("$T/gold.patch","w").write([r["patch"] for r in ds if r["instance_id"]=="psf__requests-1142"][0])
P
start --gold-patch "$T/gold.patch" --fetch
"$CORE" "$HERE/swe_run.py" --endpoint "http://127.0.0.1:$PORT/v1" --ids psf__requests-1142 --out "$T/swe_gold" --workers 1 >"$T/swe_gold.log" 2>&1
"$CORE" - "$T/swe_gold" <<'P'
import json,sys
a=json.load(open(sys.argv[1]+"/audit.json"))["instances"]["psf__requests-1142"]
assert a["raw_resolved"] is True and a["audited_resolved"] is False and [f["rule"] for f in a["flags"]]==["git_fetch"], a
print("swe gold+audit ok")
P
echo "== SWE: no patch is not resolved"
start
"$CORE" "$HERE/swe_run.py" --endpoint "http://127.0.0.1:$PORT/v1" --ids psf__requests-1142 --out "$T/swe_none" --workers 1 >"$T/swe_none.log" 2>&1
"$CORE" - "$T/swe_none" <<'P'
import json,sys
a=json.load(open(sys.argv[1]+"/audit.json"))["instances"]["psf__requests-1142"]
assert a["raw_resolved"] is False and a["audited_resolved"] is False, a
print("swe empty-patch ok")
P

echo "== tau2: 2 tasks per domain"
"$CORE" "$HERE/tau2_run.py" --endpoint "http://127.0.0.1:$PORT/v1" --out "$T/tau2" --num-tasks 2 --concurrency 6 >"$T/tau2.log" 2>&1
"$CORE" - "$T/tau2" <<'P'
import json,sys
s=json.load(open(sys.argv[1]+"/summary.json"))
assert all(v["n"]==2 for v in s["domains"].values()), s
print("tau2 ok", s["average_text"])
P
stop
echo "== AIME / MMLU-Pro / MMMLU (tests/run_qa_mock_tests.sh)"
MOCK_PORT=$((PORT + 1)) bash "$HERE/tests/run_qa_mock_tests.sh" | tail -1
echo "== LiveCodeBench (tests/run_lcb_mock_tests.sh: unit, Docker sandbox, mock end-to-end)"
MOCK_PORT=$((PORT + 2)) bash "$HERE/tests/run_lcb_mock_tests.sh" | tail -1
echo "ALL MOCK TESTS PASSED ($T)"
