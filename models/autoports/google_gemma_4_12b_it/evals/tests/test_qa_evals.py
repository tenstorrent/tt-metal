"""Unit tests for the AIME, MMLU-Pro and MMMLU extractors, subsets and statistics (stdlib + pytest; no server).

Run: python -m pytest tests/test_qa_evals.py -q --noconftest -c /dev/null --rootdir=. -p no:cacheprovider
Subset tests read the prepared data under $EVALS_WORK/data and are skipped when it is absent.
"""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aime  # noqa: E402
import mmlupro  # noqa: E402
import mmmlu  # noqa: E402
import pytest  # noqa: E402
import scan  # noqa: E402

CH = "<|channel>thought\n"
END = "<channel|>"


# --------------------------------------------------------------------------------------------- AIME
@pytest.mark.parametrize(
    "text,exp",
    [
        ("so the total is 277.\n\n\\boxed{277}", 277),
        ("$\\boxed{42}$", 42),
        ("\\boxed{042}", 42),
        ("\\boxed{ 7 }", 7),
        ("\\boxed{\\text{277}}", 277),
        ("\\boxed{\\textbf{396}}", 396),
        ("\\boxed{x = 25}", 25),
        ("\\boxed{m+n=161}", 161),
        ("\\boxed{65^\\circ}", 65),
        ("\\boxed{1{,}000}", 1000),
        ("\\boxed{1,000}", 1000),
        ("\\boxed{12.0}", 12),
        ("\\boxed{12.5}", None),  # not an integer: wrong
        ("\\boxed{\\frac{1}{2}}", None),
        ("\\boxed{\\sqrt{2}}", None),
        ("first \\boxed{100} then corrected \\boxed{101}", 101),  # last box wins
        ("\\boxed{{29}}", 29),  # nested braces
        ("\\fbox{50}", 50),
        ("\\boxed{50", 50),  # an unclosed box is no box: the last-line integer fallback finds 50
        ("The final answer is **156**.", 156),
        ("Answer: 39", 39),
        ("The answer is: $681$", 681),
        ("answer is\n\n**83**", 83),
        ("Compute 3 + 4 = 7 and so on.\nTherefore 503", 503),  # last integer on the last line
        ("I could not solve it.", None),
        ("", None),
        (CH + "thinking \\boxed{5}", None),  # thought channel never closed
        (CH + "think \\boxed{5}" + END + "Final: \\boxed{6}", 6),
        (CH + "the answer is 12" + END + "No idea.", None),  # only the visible answer counts
        ("\\boxed{-5}", -5),
    ],
)
def test_aime_extract(text, exp):
    assert aime.extract_answer(text) == exp


def test_aime_grade():
    assert aime.grade(42, 42) and not aime.grade(None, 42) and not aime.grade(43, 42)


def _recs(table):
    return [
        {"task_id": t, "repeat": j, "correct": bool(c), "pred": 1 if c else 2, "gold": 1, "contest": "AIME I"}
        for t, row in table.items()
        for j, c in enumerate(row)
    ]


def test_aime_clustered_ci():
    # 3 problems x 4 samples: always right, always wrong, half right -> mean 0.5
    recs = _recs({"a": [1, 1, 1, 1], "b": [0, 0, 0, 0], "c": [1, 0, 1, 0]})
    ci = aime.clustered_ci(recs)
    assert ci["mean"] == 0.5 and ci["n_problems"] == 3 and ci["n_samples"] == 12
    # cluster-robust SE: sqrt(n/(n-1) * sum((k_i - p n_i)^2)) / N = sqrt(1.5 * (4 + 4 + 0)) / 12
    assert abs(ci["se"] - (1.5 * 8) ** 0.5 / 12) < 1e-12
    # perfectly consistent problems give a wider interval than iid samples would
    iid = (0.25 / 12) ** 0.5
    assert ci["se"] > iid
    s = aime.summarize(recs, 4)
    # maj@k: a tie goes to the answer seen first (problem c: 1 vs 2, 1 first -> right)
    assert s["pass_at_k"] == 2 / 3 and s["maj_at_k"] == 2 / 3 and s["per_run"][0]["acc"] == 2 / 3


# --------------------------------------------------------------------------------------------- MMLU-Pro
@pytest.mark.parametrize(
    "text,n,exp",
    [
        ("... so the answer is (C).", 10, "C"),
        ("The answer is (J)", 10, "J"),
        ("The answer is J", 4, None),  # past the last option
        ("the answer is (B) at first, but the answer is (H).", 10, "H"),
        ("**The answer is (E)**", 10, "E"),
        ("The answer is: F", 10, "F"),
        ("Answer: D", 10, "D"),
        ("Answer: (G)", 10, "G"),
        ("$\\boxed{I}$", 10, "I"),
        ("\\boxed{\\text{A}}", 10, "A"),
        ("The correct option is clear.\n\n(B)", 10, "B"),
        ("I think the answer is Also unclear.", 10, None),  # 'A' starting a word is not an answer
        ("I am not sure. I would pick none.", 10, None),  # no extract_final 'I' pronoun match
        ("", 10, None),
        (CH + "the answer is (A)", 10, None),
        (CH + "the answer is (A)" + END + "The answer is (B).", 10, "B"),
    ],
)
def test_mmlupro_extract(text, n, exp):
    assert mmlupro.extract_answer(text, n) == exp


def test_mmlupro_prompt_official_format():
    row = {"category": "law", "question": "Q?", "options": ["x", "y", "z"]}
    p = mmlupro.make_prompt(row, [])
    assert p.startswith("The following are multiple choice questions (with answers) about law. Think step by step")
    assert p.endswith("Question: Q?\nOptions: A. x\nB. y\nC. z\nAnswer: Let's think step by step.\n\n")
    shot = {
        "question": "S?",
        "options": ["p", "q"],
        "cot_content": "A: Let's think step by step. Easy. The answer is (B).",
    }
    p5 = mmlupro.make_prompt(row, [shot])
    assert "Question: S?\nOptions: A. p\nB. q\nAnswer: Let's think step by step. Easy. The answer is (B).\n\n" in p5


def test_mmlupro_select_stratified():
    rows = [{"question_id": i, "category": c} for i, c in enumerate(["a"] * 50 + ["b"] * 40 + ["c"] * 5)]
    s = mmlupro.select(rows, 30, 1)
    assert Counter(r["category"] for r in s) == {"a": 10, "b": 10, "c": 5}
    assert [r["question_id"] for r in s] == [r["question_id"] for r in mmlupro.select(rows, 30, 1)]
    assert [r["question_id"] for r in s] != [r["question_id"] for r in mmlupro.select(rows, 30, 2)]
    assert len(mmlupro.select(rows, 0, 1)) == 95
    assert Counter(r["category"] for r in mmlupro.select(rows, 31, 1))["a"] == 11  # remainder to the first


def test_mmlupro_weighted_estimate():
    recs = [{"category": "a", "correct": True}] * 10 + [{"category": "b", "correct": False}] * 10
    s = mmlupro.summarize(recs, {"a": 300, "b": 100})
    assert s["score"] == 0.5 and abs(s["weighted_to_full_test_set"]["score"] - 0.75) < 1e-12


@pytest.mark.skipif(not (mmlupro.DATA_DIR / "test.jsonl").exists(), reason="prepared data absent")
def test_mmlupro_default_subset():
    s = mmlupro.select(mmlupro.load("test"), 420, 20261219)
    assert len(s) == 420 and set(Counter(r["category"] for r in s).values()) == {30}
    assert len({r["question_id"] for r in s}) == 420


# --------------------------------------------------------------------------------------------- MMMLU
@pytest.mark.parametrize(
    "text,exp",
    [
        ("Explanation.\n\nAnswer: B", "B"),
        ("Answer: b", "B"),
        ("**Answer: C**", "C"),
        ("Answer: (D)", "D"),
        ("Erklärung.\n\nAntwort: A", "A"),
        ("Respuesta: C", "C"),
        ("Réponse : D", "D"),
        ("解释。\n\n答案：B", "B"),
        ("答案: C", "C"),
        ("答え：Ｄ", "D"),  # full-width letter
        ("정답: A", "A"),
        ("শব্দ\n\nউত্তর: ব", "B"),  # Bengali letter for B
        ("الإجابة: ج", "C"),  # Arabic letter for C
        ("Jawaban: D", "D"),
        ("Jibu: A", "A"),
        ("Ìdáhùn: B", "B"),
        ("उत्तर: C", "C"),
        ("Antwort: Die richtige Antwort ist B\n\nAnswer: B", "B"),  # 'Die' is not D; last statement wins
        ("Answer: A\n\nWait, re-checking.\n\nAnswer: C", "C"),
        ("The answer is (B).", "B"),  # gpqa.py fallback
        ("$\\boxed{D}$", "D"),
        ("Keine der Optionen passt.", None),
        ("", None),
        (CH + "Answer: A", None),
        (CH + "Answer: A" + END + "Answer: D", "D"),
    ],
)
def test_mmmlu_extract(text, exp):
    assert mmmlu.extract_answer(text) == exp


@pytest.mark.skipif(not (mmmlu.DATA_DIR / "mmlu_DE-DE.csv").exists(), reason="prepared data absent")
def test_mmmlu_default_subset():
    by = {l: mmmlu.load_lang(l) for l in mmmlu.LANGS}
    s = mmmlu.select(by, 280, 20261219)
    assert len(s) == 280 and set(Counter(l for l, _ in s).values()) == {20}
    assert len({r["Subject"] for _, r in s}) == 57 and len({(l, r["idx"]) for l, r in s}) == 280
    for l in mmmlu.LANGS:  # 20 different subjects per language
        assert len({r["Subject"] for ll, r in s if ll == l}) == 20
    assert [r["idx"] for _, r in s] == [r["idx"] for _, r in mmmlu.select(by, 280, 20261219)]


def test_scan_mmmlu_skips_foreign(tmp_path):
    import json

    rec = {
        "task_id": "ZH-CN:1",
        "repeat": 0,
        "finish_reason": "stop",
        "content": "这是一个很长的中文回答完全不是英文 " * 20 + "\n答案：B",
        "reasoning": "",
        "pred": "B",
        "correct": True,
        "usage": {"completion_tokens": 10},
    }
    (tmp_path / "replies.jsonl").write_text(json.dumps(rec) + "\n")
    assert scan.scan_gpqa(tmp_path, "mmmlu")[0]["flags"] == []
    assert any("foreign" in f for f in scan.scan_gpqa(tmp_path, "mmlupro")[0]["flags"])
    assert scan.scan_gpqa(tmp_path, "mmmlu")[0]["id"] == "ZH-CN:1#0"


def test_scan_indic_text_not_garbled():
    # Devanagari / Bengali vowel signs and viramas are Unicode marks (Mn/Mc), part of words: fluent text is not garbled
    import scan as _scan

    hi = "हिस्टोन (Histones) वे बुनियादी प्रोटीन होते हैं जो यूकेरियोटिक कोशिकाओं के केंद्रक में पाए जाते हैं। " * 10
    bn = "হিস্টোন হল মৌলিক প্রোটিন যা ইউক্যারিওটিক কোষের নিউক্লিয়াসে পাওয়া যায়। " * 10
    for t in (hi, bn):
        assert not [f for f in _scan.scan_text(t, foreign=False) if f.startswith("garbled")]
    assert [f for f in _scan.scan_text("\u2591\u2592\u2593" * 300, foreign=False) if f.startswith("garbled")]
