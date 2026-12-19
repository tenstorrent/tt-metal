"""Unit tests for lcb.py (prompt, extraction, data decoding, subset, statistics) and the pure comparison helpers of
lcb_sandbox.py. No server, no Docker, no model code is run (tests/test_lcb_sandbox.py runs programs, in Docker).

Run: python -m pytest tests/test_lcb.py -q --noconftest -c /dev/null --rootdir=. -p no:cacheprovider
Data tests read $EVALS_WORK/data/lcb_code_generation_lite_0fe84c39 and are skipped when it is absent.
"""

import base64
import json
import pickle
import sys
import zlib
from collections import Counter
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lcb  # noqa: E402
import lcb_grade  # noqa: E402
import lcb_sandbox  # noqa: E402  (definitions only: importing runs no program)
import pytest  # noqa: E402
import scan  # noqa: E402

HAVE_DATA = (lcb.DATA_DIR / "index.jsonl").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="LCB data not prepared (prep_data.py --only lcb)")
CH, END = "<|channel>thought\n", "<channel|>"


# --------------------------------------------------------------------------------------------- prompt
def test_prompt_stdin_official():
    p = lcb.question_prompt("Add two numbers.", "")
    assert p == (
        "### Question:\nAdd two numbers.\n\n"
        "### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not directly "
        "test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python "
        "program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n"
        "```python\n# YOUR CODE HERE\n```\n\n"
        "### Answer: (use the provided format with backticks)\n\n"
    )


def test_prompt_starter_official():
    st = "class Solution:\n    def f(self, x: int) -> int:\n        "
    p = lcb.question_prompt("Q", st)
    assert p == (
        "### Question:\nQ\n\n### Format: You will use the following starter code to write the solution to the "
        "problem and enclose your code within delimiters.\n```python\n" + st + "\n```\n\n"
        "### Answer: (use the provided format with backticks)\n\n"
    )


def test_messages_system_generic():
    m = lcb.messages_for({"question_content": "Q", "starter_code": ""})
    assert [x["role"] for x in m] == ["system", "user"]
    assert m[0]["content"] == (
        "You are an expert Python programmer. You will be given a question (problem specification) and will "
        "generate a correct Python program that matches the specification and passes all tests."
    )


# --------------------------------------------------------------------------------------------- extraction
@pytest.mark.parametrize(
    "text,exp",
    [
        ("```python\nprint(1)\n```", "print(1)"),
        ("Plan.\n```python\na=1\n```\nThen:\n```python\nprint(2)\n```\nDone.", "print(2)"),  # last block
        ("```\nx = 1\n```", "x = 1"),  # no language tag: still a block (official)
        ("```py\nx\ny\n```", "x\ny"),
        ("no code here", None),
        ("```python\nprint(1)", None),  # one fence only
        ("", None),
        ("```python\n```", ""),  # empty block: extracted empty, fails at grading
        ("text ```inline``` text\n```python\nz\n```", "z"),
        ("```python\na\n```\nUse `x` ```like``` this", ""),  # official: any line containing ``` counts
        (CH + "```python\nprint(1)\n```", None),  # thought channel never closed
        (CH + "draft\n```python\nbad\n```\n" + END + "Final:\n```python\ngood\n```", "good"),
        (CH + "```python\nthought only\n```" + END + "No code in the answer.", None),
    ],
)
def test_extract_code(text, exp):
    assert lcb.extract_code(text) == exp


# --------------------------------------------------------------------------------------------- data decoding
def _enc(obj, protocol=4):
    return base64.b64encode(zlib.compress(pickle.dumps(json.dumps(obj), protocol=protocol))).decode()


@pytest.mark.parametrize("proto", [0, 1, 2, 3, 4, 5])
def test_decode_private_all_protocols(proto):
    tests = [{"input": "1\n", "output": "2\n", "testtype": "stdin"}]
    assert lcb.decode_private(_enc(tests, proto)) == tests


def test_decode_private_plain_json():
    assert lcb.decode_private('[{"input": "a", "output": "b", "testtype": "stdin"}]')[0]["output"] == "b"


class _Evil:
    def __reduce__(self):
        return (print, ("PWNED",))


def test_safe_unpickle_refuses_code(capsys):
    raw = pickle.dumps(_Evil())
    with pytest.raises(ValueError, match="allowlist"):  # allow-pytest.raises: runs with --noconftest (no root fixtures)
        lcb.safe_unpickle_str(raw)
    assert "PWNED" not in capsys.readouterr().out
    with pytest.raises(ValueError):  # allow-pytest.raises: runs with --noconftest (no root fixtures)
        lcb.safe_unpickle_str(pickle.dumps([1, 2]))  # not a str
    with pytest.raises(ValueError):  # allow-pytest.raises: runs with --noconftest (no root fixtures)
        lcb.decode_private(base64.b64encode(zlib.compress(raw)).decode())


def test_decode_tests_row():
    row = {
        "question_id": "x",
        "public_test_cases": json.dumps([{"input": "[1]\n2", "output": "3", "testtype": "functional"}]),
        "private_test_cases": _enc([{"input": "[2]\n2", "output": "4", "testtype": "functional"}]),
        "metadata": json.dumps({"func_name": "f"}),
    }
    t = lcb.decode_tests(row)
    assert t["fn_name"] == "f" and t["inputs"] == ["[1]\n2", "[2]\n2"] and t["n_public"] == 1


@needs_data
def test_window_counts_and_tests():
    ps = lcb.window_problems()
    assert len(ps) == 131
    assert Counter(p["difficulty"] for p in ps) == {"easy": 31, "medium": 39, "hard": 61}
    assert all("2025-02-01" <= p["contest_date"] <= "2025-05-01" for p in ps)
    for p in ps[:5] + ps[-5:]:
        t = lcb.load_tests(p["question_id"])
        assert len(t["inputs"]) == len(t["outputs"]) == p["n_tests"] > p["n_public"] >= 1
        assert (t["fn_name"] is not None) == bool(p["starter_code"]) == (p["platform"] == "leetcode")


@needs_data
def test_release_v6_count():
    idx = lcb.load_index()
    assert len(idx) == 1055 and len({p["question_id"] for p in idx}) == 1055


# --------------------------------------------------------------------------------------------- subset
def test_allocation_proportional():
    assert lcb.allocation({"easy": 31, "medium": 39, "hard": 61}, 100) == {"easy": 24, "medium": 30, "hard": 46}
    assert sum(lcb.allocation({"easy": 31, "medium": 39, "hard": 61}, 7).values()) == 7


@needs_data
def test_select_seeded_stratified():
    ps = lcb.window_problems()
    a, b = lcb.select(ps, 100, 20261219), lcb.select(ps, 100, 20261219)
    assert [p["question_id"] for p in a] == [p["question_id"] for p in b]
    assert Counter(p["difficulty"] for p in a) == {"easy": 24, "medium": 30, "hard": 46}
    assert len({p["question_id"] for p in a}) == 100
    c = lcb.select(ps, 100, 1)
    assert {p["question_id"] for p in a} != {p["question_id"] for p in c}
    assert len(lcb.select(ps, 0, 1)) == 131


# --------------------------------------------------------------------------------------------- comparison rules
def test_stripped_lines():
    f = lcb_sandbox.get_stripped_lines
    assert f("1 2 \n3\n\n") == ["1 2", "3"]
    assert f("  a\n  b  ") == ["a", "b"]
    assert f("") == [""]
    assert f("a\n\nb") == ["a", "", "b"]  # inner blank line kept


def test_decimal_lines():
    ok, v = lcb_sandbox.convert_line_to_decimals("1.0 2e3 -0")
    assert ok and v == [Decimal(1), Decimal(2000), Decimal(0)]
    assert lcb_sandbox.convert_line_to_decimals("Yes")[0] is False
    # exact decimal equality: no tolerance
    assert lcb_sandbox.convert_line_to_decimals("0.3000000001")[1] != lcb_sandbox.convert_line_to_decimals("0.3")[1]


def test_is_pass_and_outcome():
    assert lcb_grade.is_pass({"results": [True, True]}, 2)
    assert not lcb_grade.is_pass({"results": [True]}, 2)  # early exit / short list
    assert not lcb_grade.is_pass({"results": [True, -2]}, 2)
    assert lcb_grade.outcome_of({"results": [True, False], "metadata": {}}) == "wrong_answer"
    assert lcb_grade.outcome_of({"results": [-3], "metadata": {}}) == "time_limit"
    assert lcb_grade.outcome_of({"results": [-1, -1], "metadata": {}}) == "global_timeout"
    assert lcb_grade.outcome_of({"results": [-4], "metadata": {"error_code": -5}}) == "runner_error"


def test_docker_cmd_restrictions():
    import argparse

    ap = argparse.ArgumentParser()
    lcb_grade.add_grade_args(ap)
    c = lcb_grade.docker_cmd("n", "lbl", ap.parse_args([]))
    s = " ".join(c)
    for frag in (
        "--network none",
        "--read-only",
        "--tmpfs /work:",
        "--memory 4g",
        "--memory-swap 4g",
        "--cpus 1",
        "--pids-limit 64",
        "--user 65534:65534",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--rm",
    ):
        assert frag in s, frag
    assert c[-4:] == [lcb_grade.IMAGE, "python", "-I", "/opt/lcb/lcb_sandbox.py"]
    assert all(":ro" in c[i + 1] for i, x in enumerate(c) if x == "-v")


# --------------------------------------------------------------------------------------------- statistics
def _g(tid, rep, ok, diff="easy"):
    return {
        "task_id": tid,
        "repeat": rep,
        "passed": ok,
        "difficulty": diff,
        "platform": "atcoder",
        "testtype": "stdin",
        "grade": {"outcome": "passed" if ok else "wrong_answer"},
    }


def test_summarize():
    recs = [_g("a", 0, True), _g("a", 1, True), _g("b", 0, False, "hard"), _g("b", 1, True, "hard")]
    s = lcb.summarize(recs, {"easy": 1, "medium": 0, "hard": 1})
    assert s["score"] == 0.75 and s["n"] == 4 and s["n_problems"] == 2 and s["pass_at_k"] == 1.0
    assert s["by_difficulty"]["easy"]["mean"] == 1.0 and s["by_difficulty"]["hard"]["mean"] == 0.5
    assert s["by_difficulty"]["medium"]["mean"] is None
    assert s["ci95"][0] <= 0.75 <= s["ci95"][1]
    assert s["outcomes"] == {"passed": 3, "wrong_answer": 1}


def test_scan_lcb_kind(tmp_path):
    rows = [
        {
            "task_id": "lcb_1",
            "repeat": 0,
            "response_id": "r1",
            "finish_reason": "stop",
            "content": "x",
            "pred": None,
            "reasoning": "t",
        },
        {
            "task_id": "lcb_2",
            "repeat": 0,
            "response_id": "r2",
            "finish_reason": "stop",
            "content": "```\n```",
            "pred": "",
            "reasoning": "t",
        },
    ]
    (tmp_path / "replies.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (tmp_path / "grades.jsonl").write_text(
        json.dumps({"task_id": "lcb_2", "repeat": 0, "response_id": "r2", "passed": False, "outcome": "wrong_answer"})
        + "\n"
    )
    out = scan.scan_gpqa(tmp_path, "lcb")
    assert "unparsed_answer" in out[0]["flags"] and "empty_code_block" in out[1]["flags"]
    assert out[1]["outcome"] == "wrong_answer" and out[1]["correct"] is False
