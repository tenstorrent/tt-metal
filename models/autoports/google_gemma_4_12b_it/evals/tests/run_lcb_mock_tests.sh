#!/usr/bin/env bash
# End-to-end test of lcb.py (generation, Docker-sandbox grading, resume, --grade-only), scan.py --kind lcb and the
# run_eval.py lcb entry against the mock server (no model, no ttnn, no vLLM). Needs Docker with the pinned
# python:3.11-slim image and the prepared data (prep_data.py --only lcb). Everything lands in $EVALS_WORK/test_tmp.
# The mock knows good code for the 6 problems of tests/lcb_solutions.py and marks each reply MOCKKIND=...; a reply
# must pass the sandbox exactly when it is MOCKKIND=correct.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
W="${EVALS_WORK:-/home/ttuser/bringup-gemma4-12b-p150/work/evals}"
T="$W/test_tmp/lcb_$$"; mkdir -p "$T"
export EVALS_WORK="$W"
CORE="$W/venvs/core/bin/python"
PORT="${MOCK_PORT:-18192}"
MOCK_PID=""
stop() { [ -n "$MOCK_PID" ] && kill "$MOCK_PID" 2>/dev/null || true; MOCK_PID=""; }
trap stop EXIT
fail() { echo "FAIL: $*"; exit 1; }

echo "== unit tests (prompt, extraction, decoding, subset, statistics, comparison helpers)"
"$CORE" -m pytest "$HERE/tests/test_lcb.py" -q --noconftest -c /dev/null --rootdir="$HERE" -p no:cacheprovider
if [ "${SKIP_SANDBOX_TESTS:-0}" != 1 ]; then echo "== sandbox tests (Docker)"
"$CORE" -m pytest "$HERE/tests/test_lcb_sandbox.py" -q --noconftest -c /dev/null --rootdir="$HERE" -p no:cacheprovider; fi

"$CORE" - "$T/solutions.json" "$HERE" <<'P'
import json, sys
sys.path.insert(0, sys.argv[2]); sys.path.insert(0, sys.argv[2] + "/tests")
import lcb, lcb_solutions
idx = {p["question_id"]: p for p in lcb.load_index()}
json.dump({idx[q]["question_content"]: c for q, c in lcb_solutions.SOLUTIONS.items()}, open(sys.argv[1], "w"))
P
"$CORE" "$HERE/mock_server.py" --port "$PORT" --lcb-solutions "$T/solutions.json" --log "$T/req.jsonl" >"$T/mock.log" 2>&1 &
MOCK_PID=$!; sleep 1
EP="http://127.0.0.1:$PORT/v1"
IDS="abc391_a,abc394_a,abc392_a,3736,3768,3811,abc396_f,3759"   # 6 with known code + 2 without

echo "== lcb.py: 8 problems x K=3, generation then grading"
"$CORE" "$HERE/lcb.py" --endpoint "$EP" --out "$T/lcb" --ids "$IDS" --k 3 --concurrency 8 --workers 4 >"$T/lcb.log"
check() {
"$CORE" - "$1" <<'P'
import json, sys
d = sys.argv[1]
s = json.load(open(d + "/result.json"))
rs = [json.loads(l) for l in open(d + "/replies.jsonl")]
gs = {(g["task_id"], g["repeat"]): g for g in map(json.loads, open(d + "/grades.jsonl"))}
assert s["graded"] and s["n"] == 24 == len(rs) and s["n_problems"] == 8 and s["errors_this_run"] == 0, s["n"]
kinds = {}
for r in rs:
    g = gs[(r["task_id"], r["repeat"])]
    kind = r["content"].split("\n", 1)[0].split("=", 1)[1] if r["content"].startswith("MOCKKIND=") else "capped"
    kinds[kind] = kinds.get(kind, 0) + 1
    assert g["passed"] == (kind == "correct"), (r["task_id"], kind, g["outcome"], g["metadata"])
    if kind in ("no_code", "capped"):
        assert r["pred"] is None and g["outcome"] == "no_code"
    if kind == "loop":  # stdin: per-test TLE; functional: the loop runs at class-definition (compile) time,
        # where the official harness reports the alarm as a -4 "Error during testing"
        assert g["outcome"] == ("time_limit" if r["testtype"] == "stdin" else "runtime_error"), g
    assert r["request"]["top_k"] == 64 and r["request"]["top_p"] == 0.95 and r["request"]["temperature"] == 1.0
    assert r["request"]["max_tokens"] == 65536 and r["request"]["chat_template_kwargs"] == {"enable_thinking": True}
    assert r["correct"] is None  # graded later, in grades.jsonl
assert {"correct", "wrong"} <= set(kinds), kinds
k = sum(g["passed"] for g in gs.values())
assert s["k_correct"] == k and abs(s["score"] - k / 24) < 1e-12 and s["ci95"][0] <= s["score"] <= s["ci95"][1]
assert s["outcomes"].get("passed", 0) == k and s["grading"]["host_timeouts"] == 0
assert set(s["by_difficulty"]) == {"easy", "medium", "hard"} and s["window"]["n_problems"] == 131
assert s["card"]["score"] == 0.72 and s["selection"]["k"] == 3 and len(s["selection"]["ids"]) == 8
print(f"ok: {s['text']}; kinds {kinds}; outcomes {s['outcomes']}")
P
}
check "$T/lcb"
"$CORE" - "$T/req.jsonl" <<'P'
import json, sys
rs = [json.loads(l) for l in open(sys.argv[1])]
assert all(r["_n_messages"] == 2 for r in rs) and "stop" not in rs[0], rs[0]
P

echo "== resume: nothing new to generate or grade"
"$CORE" "$HERE/lcb.py" --endpoint "$EP" --out "$T/lcb" --ids "$IDS" --k 3 >"$T/lcb_resume.log"
grep -q "24 done, 0 to run" "$T/lcb_resume.log" || fail "generation resume"
grep -q "24 already graded, 0 to grade" "$T/lcb_resume.log" || fail "grading resume"
check "$T/lcb"

echo "== --grade-only from replies.jsonl (fresh grades)"
mv "$T/lcb/grades.jsonl" "$T/lcb/grades.old.jsonl"
"$CORE" "$HERE/lcb.py" --grade-only --out "$T/lcb" --workers 2 >"$T/lcb_grade.log"
grep -q "0 already graded, 24 to grade" "$T/lcb_grade.log" || fail "grade-only"
check "$T/lcb"

echo "== --no-grade, then --grade-only"
"$CORE" "$HERE/lcb.py" --endpoint "$EP" --out "$T/lcb2" --ids "abc391_a,3811" --no-grade >"$T/lcb2.log"
"$CORE" -c "import json,sys; s=json.load(open('$T/lcb2/result.json')); assert s['graded'] is False and s['n_replies']==2"
"$CORE" "$HERE/lcb.py" --grade-only --out "$T/lcb2" >"$T/lcb2_grade.log"
"$CORE" -c "import json,sys; s=json.load(open('$T/lcb2/result.json')); assert s['graded'] is True and s['n']==2 and s['eval']=='lcb_v6'"

echo "== scan.py --kind lcb"
"$CORE" "$HERE/scan.py" "$T/lcb" --kind lcb --json "$T/lcb/scan.json" | head -1
"$CORE" - "$T/lcb/scan.json" <<'P'
import json, sys
j = json.load(open(sys.argv[1]))
assert len(j["rows"]) == 24 and all("outcome" in r for r in j["rows"]), j["counts"]
P

echo "== launcher: run_eval.py lcb (default subset, --limit 3)"
python3 "$HERE/run_eval.py" lcb --endpoint "http://127.0.0.1:$PORT" --results-root "$T/results" --tag mock --limit 3 >"$T/run_lcb.log"
R=$(ls -d "$T"/results/*_lcb_mock | tail -1)
test -f "$R/flags.json" && test -f "$R/scan.json" && test -f "$R/grades.jsonl" || fail "launcher files missing"
"$CORE" - "$R" <<'P'
import json, sys
r = json.load(open(sys.argv[1] + "/result.json")); f = json.load(open(sys.argv[1] + "/flags.json"))
assert r["launcher"]["returncode"] == 0 and r["n"] == 3 and r["graded"], r.get("launcher")
assert f["max_tokens"] == 65536 and f["concurrency"] == 16 and f["sampling"]["top_k"] == 64
print("launcher ok", f["eval"], r["text"])
P
test -z "$(docker ps -aq --filter label=lcb.grade.run)" || fail "grading containers left behind"
echo "ALL LCB MOCK TESTS PASSED ($T)"
