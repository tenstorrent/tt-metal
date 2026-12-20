#!/usr/bin/env bash
# End-to-end test of aime.py, mmlupro.py, mmmlu.py, bbeh.py and their run_eval.py entries against the mock server (no model,
# no ttnn, no vLLM, no Docker). Needs the prepared data (prep_data.py). Everything lands in $EVALS_WORK/test_tmp.
# The mock answers from an oracle with --acc 1.0, so every parseable, uncapped reply must be graded correct.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
W="${EVALS_WORK:-/home/ttuser/bringup-gemma4-12b-p150/work/evals}"
T="$W/test_tmp/qa_$$"; mkdir -p "$T"
export EVALS_WORK="$W"
CORE="$W/venvs/core/bin/python"
PORT="${MOCK_PORT:-18191}"
MOCK_PID=""
stop() { [ -n "$MOCK_PID" ] && kill "$MOCK_PID" 2>/dev/null || true; MOCK_PID=""; }
trap stop EXIT
fail() { echo "FAIL: $*"; exit 1; }

echo "== unit tests (extractors, subsets, statistics)"
"$CORE" -m pytest "$HERE/tests/test_qa_evals.py" "$HERE/tests/test_bbeh.py" -q --noconftest -c /dev/null --rootdir="$HERE" -p no:cacheprovider
"$CORE" "$HERE/tests/make_oracle.py" "$T/oracle.json" --mmlupro-n 56 --mmmlu-n 28
"$CORE" "$HERE/mock_server.py" --port "$PORT" --oracle-json "$T/oracle.json" --acc 1.0 --log "$T/req.jsonl" >"$T/mock.log" 2>&1 &
MOCK_PID=$!; sleep 1
EP="http://127.0.0.1:$PORT/v1"

check() {  # check DIR EXPECTED_N
"$CORE" - "$1" "$2" <<'P'
import json, sys
d, n = sys.argv[1], int(sys.argv[2])
s = json.load(open(d + "/result.json"))
rs = [json.loads(l) for l in open(d + "/replies.jsonl")]
assert s["n"] == n == len(rs) and s["errors_this_run"] == 0, (s["n"], n, len(rs))
ok = sum(1 for r in rs if r["finish_reason"] == "stop" and r["pred"] is not None)
k = s.get("k", s.get("k_correct"))
assert k == ok == sum(r["correct"] for r in rs), (k, ok)
assert 0 < ok < n, "mock should mix parseable, unparsed and capped replies"
assert s["capped"] == sum(r["finish_reason"] == "length" for r in rs) > 0
assert s["unparsed"] == sum(r["pred"] is None for r in rs)
for key in ("score", "ci95", "wall_s", "completion_tokens", "finish_reasons", "text", "card"):
    assert key in s, key
assert s["ci95"][0] <= s["score"] <= s["ci95"][1]
assert all(r["response_id"] and r["usage"]["completion_tokens"] > 0 and r["content"] is not None for r in rs)
assert all(r["reasoning"] for r in rs if r["finish_reason"] == "stop"), "thinking text kept"
assert all(r["request"]["top_k"] == 64 and r["request"]["top_p"] == 0.95 and r["request"]["temperature"] == 1.0
           and r["request"]["stream"] is False and r["request"]["max_tokens"] == 65536
           and r["request"]["chat_template_kwargs"] == {"enable_thinking": True} for r in rs)
print(f"ok {d.rsplit('/', 1)[1]}: {s['text']}; capped {s['capped']}, unparsed {s['unparsed']}")
P
}

echo "== AIME: 30 problems x K=2"
"$CORE" "$HERE/aime.py" --endpoint "$EP" --out "$T/aime" --k 2 >"$T/aime.log"
check "$T/aime" 60
"$CORE" - "$T/aime" <<'P'
import json, sys
s = json.load(open(sys.argv[1] + "/result.json"))
assert s["n_problems"] == 30 and len(s["per_problem"]) == 30 and set(s["per_run"]) == {"0", "1"}
assert s["by_contest"]["AIME I"]["n_problems"] == 15 and s["pass_at_k"] >= s["score"] - 1e-9
print("aime stats ok", s["pass_at_k"], s["maj_at_k"])
P
echo "== AIME: resume runs nothing new"
"$CORE" "$HERE/aime.py" --endpoint "$EP" --out "$T/aime" --k 2 >"$T/aime_resume.log"
grep -q "60 done, 0 to run" "$T/aime_resume.log" || fail "aime resume"
check "$T/aime" 60

echo "== MMLU-Pro: 56 items (4 per category)"
"$CORE" "$HERE/mmlupro.py" --endpoint "$EP" --out "$T/mmlupro" --n 56 >"$T/mmlupro.log"
check "$T/mmlupro" 56
"$CORE" - "$T/mmlupro" <<'P'
import json, sys
s = json.load(open(sys.argv[1] + "/result.json"))
assert len(s["by_category"]) == 14 and all(v["n"] == 4 for v in s["by_category"].values())
assert s["weighted_to_full_test_set"]["score"] is not None
print("mmlupro categories ok")
P

echo "== MMMLU: 28 items (2 per language)"
"$CORE" "$HERE/mmmlu.py" --endpoint "$EP" --out "$T/mmmlu" --n 28 >"$T/mmmlu.log"
check "$T/mmmlu" 28
"$CORE" - "$T/mmmlu" <<'P'
import json, sys
s = json.load(open(sys.argv[1] + "/result.json"))
assert len(s["by_language"]) == 14 and all(v["n"] == 2 for v in s["by_language"].values())
print("mmmlu languages ok")
P

echo "== BBEH: 92 items (4 per task)"
"$CORE" "$HERE/bbeh.py" --endpoint "$EP" --out "$T/bbeh" --per-task 4 --bootstrap 500 >"$T/bbeh.log"
check_bbeh() {  # the official grader decides; the mock's reply kind (MOCKKIND in reasoning) says what to expect
"$CORE" - "$1" "$2" "$HERE" <<'P'
import json, re, sys
d, n = sys.argv[1], int(sys.argv[2]); sys.path.insert(0, sys.argv[3])
import bbeh
s = json.load(open(d + "/result.json"))
rs = [json.loads(l) for l in open(d + "/replies.jsonl")]
assert s["n"] == n == len(rs) and s["errors_this_run"] == 0, (s["n"], n, len(rs))
assert s["k"] == sum(r["correct"] for r in rs) and s["capped"] == sum(r["finish_reason"] == "length" for r in rs) > 0
kinds = {}
for r in rs:
    kind = re.search(r"MOCKKIND=(\w+)", r["reasoning"]).group(1)
    kinds[kind] = kinds.get(kind, 0) + 1
    good = kind in ("plain", "letter", "commas", "final_boxed", "trailing", "rawthought")
    if good and not bbeh.official_unmatchable(r["gold"]):
        assert r["correct"], (kind, r["gold"], r["content"], r["pred"])
    if kind in ("capped", "unterminated", "noprefix", "unknown"):
        assert not r["correct"], (kind, r["content"])
    if kind in ("capped", "unterminated"):
        assert r["pred"] is None
    if kind == "bold":
        assert bbeh.lenient_correct(r["content"], r["gold"]), r["content"]
assert {"plain", "capped", "noprefix", "bold"} <= set(kinds), kinds
assert all(r["request"]["top_k"] == 64 and r["request"]["top_p"] == 0.95 and r["request"]["temperature"] == 1.0
           and r["request"]["stream"] is False and r["request"]["max_tokens"] == 65536
           and r["request"]["chat_template_kwargs"] == {"enable_thinking": True} for r in rs)
assert all(r["prompt"].endswith('"The answer is: (a)".') for r in rs)
assert s["ci95"][0] <= s["score"] <= s["ci95"][1] and s["lenient_diagnostic"]["k"] >= s["k"]
assert s["complete_23_tasks"] and len(s["per_task"]) == 23 and all(v["n"] == n // 23 for v in s["per_task"].values())
hm = s["harmonic_mean"]
assert hm["ci95_pct"][0] <= hm["score_pct"] <= hm["ci95_pct"][1]
assert s["card"]["score"] == 0.53 and "micro" in s["card"]["metric"]
print(f"ok {d.rsplit('/', 1)[1]}: {s['text']}; HM {hm['score_pct']:.1f} {[round(x, 1) for x in hm['ci95_pct']]}; "
      f"kinds {dict(sorted(kinds.items()))}")
P
}
check_bbeh "$T/bbeh" 92
"$CORE" "$HERE/bbeh.py" --endpoint "$EP" --out "$T/bbeh" --per-task 4 --bootstrap 500 >"$T/bbeh_resume.log"
grep -q "92 done, 0 to run" "$T/bbeh_resume.log" || fail "bbeh resume"
check_bbeh "$T/bbeh" 92
echo "== BBEH Mini: 46 items (--limit)"
"$CORE" "$HERE/bbeh.py" --endpoint "$EP" --out "$T/bbeh_mini" --mini --limit 46 --bootstrap 100 >"$T/bbeh_mini.log"
"$CORE" - "$T/bbeh_mini" <<'P'
import json, sys
s = json.load(open(sys.argv[1] + "/result.json"))
assert s["eval"] == "bbeh-mini" and s["n"] == 46 and s["subset"]["mini"] and not s["complete_23_tasks"]
print("bbeh mini ok", s["text"])
P

echo "== scan.py on each"
for e in aime mmlupro mmmlu bbeh; do
  "$CORE" "$HERE/scan.py" "$T/$e" --kind "$e" --json "$T/$e/scan.json" | head -1
  "$CORE" - "$T/$e/scan.json" "$e" <<'P'
import json, sys
j = json.load(open(sys.argv[1]))
assert j["counts"].get("capped", 0) > 0 and len(j["rows"]) > 0
assert "foreign_text" not in j["counts"] or sys.argv[2] != "mmmlu"
P
done

echo "== launcher: flags.json, scan.json and the merged result.json"
for e in aime30 mmlupro mmmlu bbeh bbeh-mini; do
  python3 "$HERE/run_eval.py" "$e" --endpoint "http://127.0.0.1:$PORT" --results-root "$T/results" --tag mock --limit 3 >"$T/run_$e.log"
  R=$(ls -d "$T"/results/*_"$e"_mock | tail -1)
  test -f "$R/flags.json" && test -f "$R/scan.json" || fail "$e: flags.json/scan.json missing"
  "$CORE" - "$R" <<'P'
import json, sys
r = json.load(open(sys.argv[1] + "/result.json")); f = json.load(open(sys.argv[1] + "/flags.json"))
assert r["launcher"]["returncode"] == 0 and r["n"] > 0 and "score" in r, r.get("launcher")
assert f["max_tokens"] == 65536 and f["concurrency"] == 16 and f["sampling"]["top_k"] == 64
print("launcher ok", f["eval"], r["text"])
P
done
python3 "$HERE/run_eval.py" mmlupro-full --endpoint "http://127.0.0.1:$PORT" --results-root "$T/results" --tag mock --dry-run >"$T/full_dry.log"
grep -q -- "--n 0" "$T/full_dry.log" || fail "mmlupro-full passes --n 0"
python3 "$HERE/run_eval.py" bbeh-full --endpoint "http://127.0.0.1:$PORT" --results-root "$T/results" --tag mock --dry-run >"$T/bbeh_full_dry.log"
grep -q -- "--per-task 0" "$T/bbeh_full_dry.log" || fail "bbeh-full passes --per-task 0"
python3 "$HERE/run_eval.py" bbeh --endpoint "http://127.0.0.1:$PORT" --results-root "$T/results" --tag mock --dry-run --per-task 10 >"$T/bbeh_pt_dry.log"
grep -q -- "--per-task 10" "$T/bbeh_pt_dry.log" || fail "bbeh passes --per-task through"
echo "ALL QA MOCK TESTS PASSED ($T)"
