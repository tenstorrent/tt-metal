"""Unit tests for bbeh.py: the official grader port, the harness glue, the subset and the statistics (no server).

The data-dependent tests skip when $EVALS_WORK/data/bbeh_80d12ca9 is missing (run prep_data.py --only bbeh).
"""

import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bbeh  # noqa: E402
import pytest  # noqa: E402
import scan  # noqa: E402

HAVE_DATA = (bbeh.DATA_DIR / "bbeh.jsonl").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="BBEH data not prepared")
OFFICIAL = bbeh.DATA_DIR / "bbeh" / "evaluate.py"


# The 8 examples at the end of the official bbeh/evaluate.py, with the values they print (True/False alternating).
OFFICIAL_EXAMPLES = [
    ("Ok The final answer is: \\boxed{4}.", "4", True),
    ("[Reasoning] The final answer is: \\boxed{4}.", "3", False),
    ("Alright! The final answer is: 2, 3, 4", "2,3,4", True),
    ("blah blah The final answer is: 2, 3, 4", "2,3,5", False),
    ("Ok The answer is: (A)", "a", True),
    ("Ok The answer is: (A)", "b", False),
    ("Ok The answer is: **25**\nHere's why.", "25.0", True),
    ("Ok The answer is: **25**\nHere's why.", "26.0", False),
]


@pytest.mark.parametrize("sample,ref,exp", OFFICIAL_EXAMPLES)
def test_official_examples(sample, ref, exp):
    assert bbeh.evaluate_correctness(sample, ref) is exp


@pytest.mark.skipif(not OFFICIAL.exists(), reason="official evaluate.py not fetched")
def test_port_syntax_tree_equals_official():
    """Each official function, parsed (never executed), has the same syntax tree as the port."""
    off = {n.name: n for n in ast.parse(OFFICIAL.read_text()).body if isinstance(n, ast.FunctionDef)}
    ours = {n.name: n for n in ast.parse(Path(bbeh.__file__).read_text()).body if isinstance(n, ast.FunctionDef)}
    names = ["strip_latex", "extract_answer", "fuzzy_match", "preprocess_sample", "preprocess_reference",
             "evaluate_correctness"]  # fmt: skip
    assert sorted(off) == sorted(names)
    for n in names:
        assert ast.dump(off[n]) == ast.dump(ours[n]), n
    lists = [n for n in ast.walk(off["extract_answer"]) if isinstance(n, ast.List)]
    assert [ast.literal_eval(lists[0])] == [bbeh.ANSWER_PREFIXES]


# Paper (arXiv 2502.19187 Appendix C) cleaning rules and the code's behaviour on them.
@pytest.mark.parametrize(
    "sample,ref,exp",
    [
        ("Long reasoning.\nThe answer is: proved", "proved", True),
        ("The answer is: Disproved.", "disproved", True),  # lower-cased, trailing period dropped
        ("The answer is: $\\boxed{17}$", "17", True),
        ("The answer is: \\text{Yes}", "Yes", True),
        ("The answer is: \\texttt{no, no, yes}", "no, no, yes", True),
        ("The answer is: (E)", "(E)", True),
        ("The answer is: E", "(E)", True),  # MC label '(X)', bare letter accepted
        ("The answer is: (e)", "E", True),
        ("The answer is: 404", "404.0", True),  # numbers compared as floats
        ("The answer is: 1, 1, 0", "1,1,0", True),  # ', ' -> ','
        ("The answer is: emma, lily", "[emma, lily]", True),  # bracket rule
        ("The answer is: 'unanswerable'", "unanswerable", True),  # quote rule
        ("The answer is: yes?", "yes", True),  # question-mark rule
        ("The answer is: 14\nbecause the stack ...", "14", True),  # first line only
        ("the answer is: 14", "14", False),  # prefixes are case-sensitive: no prefix -> whole text compared
        ("14", "14", True),  # no prefix: the whole answer's first line is the prediction
        ("The answer is 7. The final answer is 8", "8", True),  # each prefix in list order splits what is left
        ("The final answer is 8. The answer is 7", "7", True),
        ("The answer is 7 and the final answer is 8", "8", False),  # case-sensitive: 'the final' is no prefix
        ("The answer is: 7. The answer is: 8", "8", True),
        ("**The answer is:** (A)", "(A)", False),  # official quirk: leading space survives after '**' removal
        ("The answer is: He really cried.", "He really cried.", False),  # official quirk: '.' stripped from pred only
    ],
)
def test_official_rules(sample, ref, exp):
    assert bbeh.evaluate_correctness(sample, ref) is exp


def test_extract_pred_visible_answer_only():
    assert bbeh.extract_pred("The answer is: (B)") == "(b)"
    assert bbeh.extract_pred("<|channel>thought\nThe answer is: (A)<channel|>The answer is: (B)") == "(b)"
    assert bbeh.extract_pred("<|channel>thought\nThe answer is: (A) and still going") is None  # never closed
    assert bbeh.extract_pred("") is None and bbeh.extract_pred(None) is None and bbeh.extract_pred("  \n") is None
    assert bbeh.grade(None, "(A)") is False
    assert bbeh.grade(bbeh.extract_pred("Thus.\n\nThe answer is: a"), "(A)") is True
    assert bbeh.has_prefix("x\nThe final answer is 3") and not bbeh.has_prefix("Answer: 3")


def test_lenient_diagnostic():
    assert bbeh.lenient_correct("**The answer is:** (A)", "(A)")
    assert bbeh.lenient_correct("Final answer: **yes**", "Yes")
    assert bbeh.lenient_correct("The answer is: He really cried.", "He really cried.")
    assert not bbeh.lenient_correct("The answer is: (B)", "(A)")
    assert not bbeh.lenient_correct("<|channel>thought\nThe answer is: (A)", "(A)")
    assert bbeh.official_unmatchable("I danced.") and not bbeh.official_unmatchable("(A)")


def test_prompt_suffix_verbatim():
    p = bbeh.make_prompt("Question text?")
    assert p.startswith("Question text?\n\nThink step by step, and when you provide the final answer")
    assert p.endswith('For example, "The answer is: (a)".')
    assert '"The answer is: 42" or "The answer is: yes"' in p


def test_harmonic_mean_reproduces_paper_table2():
    o3 = [53.0, 67.0, 59.5, 54.0, 58.3, 55.0, 52.5, 32.0, 17.0, 84.0, 73.0, 16.0, 90.0, 56.5, 24.0, 49.5, 48.5,
          26.5, 68.5, 76.5, 43.0, 77.5, 67.5]  # fmt: skip
    r1 = [75.5, 55.5, 4.5, 54.5, 50.0, 56.0, 1.5, 6.0, 19.5, 59.5, 46.5, 20.0, 76.5, 0.0, 28.5, 6.0, 37.0, 29.0,
          0.0, 77.0, 29.5, 68.0, 8.0]  # fmt: skip
    rnd = [33.3, 20.0, 0.0, 38.0, 21.0, 1.4, 6.2, 0.0, 0.0, 10.0, 0.0, 10.0, 0.0, 1.6, 12.5, 14.3, 5.2, 0.0, 0.0,
           0.5, 5.5, 4.3, 15.4]  # fmt: skip
    for accs, hm, micro in ((o3, 44.8, 54.2), (r1, 6.8, 34.9), (rnd, 2.4, 8.4)):
        assert round(bbeh.harmonic_mean([a / 100 for a in accs]), 1) == hm
        # Table 4 micro average: per-task accuracy weighted by the task sizes (Table 2 column order = bbeh.TASKS)
        w = sum(a * bbeh.FULL_COUNTS[t] for a, t in zip(accs, bbeh.TASKS)) / 4520
        assert round(w, 1) == micro
    assert bbeh.harmonic_mean([0.0, 1.0]) == pytest.approx(2 / (1 + 1 / 101))


def _recs(per_task_correct: dict) -> list[dict]:
    out = []
    for t, v in per_task_correct.items():
        for i, c in enumerate(v):
            out.append({"task": t, "task_id": f"{t}_{i:03d}", "correct": bool(c), "gold": "(A)", "content": "The answer is: (A)" if c else "",
                        "finish_reason": "stop", "pred": "(a)" if c else None})  # fmt: skip
    return out


def test_summarize_statistics():
    v = {t: [1] * (i % 5) + [0] * (5 - i % 5) for i, t in enumerate(bbeh.TASKS)}
    s = bbeh.summarize(_recs(v), boot_reps=300, seed=1)
    k = sum(sum(x) for x in v.values())
    assert s["n"] == 115 and s["k"] == k and s["score"] == k / 115 and s["complete_23_tasks"]
    assert s["ci95"][0] < s["score"] < s["ci95"][1]
    hm = s["harmonic_mean"]
    assert hm["score_pct"] == pytest.approx(bbeh.harmonic_mean([sum(x) / 5 for x in v.values()]))
    assert hm["ci95_pct"][0] <= hm["score_pct"] <= hm["ci95_pct"][1]
    assert s == bbeh.summarize(_recs(v), boot_reps=300, seed=1)  # deterministic
    assert s == bbeh.summarize(_recs(v)[::-1], boot_reps=300, seed=1)  # whatever order the replies arrived in
    wm = s["micro_weighted_to_full_set"]["score"]
    assert wm == pytest.approx(sum(sum(x) / 5 * bbeh.FULL_COUNTS[t] for t, x in v.items()) / 4520)
    assert s["per_task"]["bbeh_hyperbaton"]["n"] == 5 and s["no_answer_prefix"] == 115 - k
    assert s["lenient_diagnostic"]["k"] == k


def test_bootstrap_degenerate():
    v = {t: [1, 1, 1, 1] for t in bbeh.TASKS}
    assert bbeh.bootstrap_hm(v, 50, 0) == [101.0, 101.0]  # all correct: (100 + 1) by construction


@needs_data
def test_data_counts_and_default_subset():
    rows = bbeh.load("bbeh")
    assert len(rows) == 4520 and {r["task"] for r in rows} == set(bbeh.TASKS)
    sel = bbeh.select(rows, 20, 20261219)
    assert len(sel) == 460 and len({(r["task"], r["idx"]) for r in sel}) == 460
    assert all(sum(r["task"] == t for r in sel) == 20 for t in bbeh.TASKS)
    assert [(r["task"], r["idx"]) for r in sel] == [(r["task"], r["idx"]) for r in bbeh.select(rows, 20, 20261219)]
    assert [(r["task"], r["idx"]) for r in sel] != [(r["task"], r["idx"]) for r in bbeh.select(rows, 20, 1)]
    assert len(bbeh.select(rows, 0, 0)) == 4520 and len(bbeh.select(rows, 500, 0)) == 4520
    mini = bbeh.load("mini")
    assert len(mini) == 460 and all(sum(r["task"] == t for r in mini) == 20 for t in bbeh.TASKS)
    src = json.loads((bbeh.DATA_DIR / "SOURCE.json").read_text())
    assert src["revision"] == bbeh.REVISION and src["rows"] == 4520
    # the gold written plainly is graded correct, except the 11 linguini golds ending in '.'
    bad = [r for r in rows if bbeh.official_unmatchable(r["target"])]
    assert len(bad) == 11 and {r["task"] for r in bad} == {"bbeh_linguini"}


def test_scan_bbeh_no_prefix(tmp_path):
    recs = [
        {"task_id": "a", "repeat": 0, "finish_reason": "stop", "content": "The answer is: 3", "pred": "3"},
        {"task_id": "b", "repeat": 0, "finish_reason": "stop", "content": "So 3.", "pred": "so 3"},
        {"task_id": "c", "repeat": 0, "finish_reason": "length", "content": "", "pred": None},
    ]
    (tmp_path / "replies.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    rows = {r["id"]: r["flags"] for r in scan.scan_gpqa(tmp_path, "bbeh")}
    assert rows["a#0"] == [] and rows["b#0"] == ["no_answer_prefix"] and "capped" in rows["c#0"]
    assert "no_answer_prefix" not in rows["c#0"]


def test_first_per_task_keeps_order_and_caps_each_task():
    rows = [{"task": t, "idx": i} for t in ("a", "b") for i in range(5)] + [{"task": "c", "idx": 0}]
    out = bbeh.first_per_task(rows, 2)
    assert [(r["task"], r["idx"]) for r in out] == [("a", 0), ("a", 1), ("b", 0), ("b", 1), ("c", 0)]
