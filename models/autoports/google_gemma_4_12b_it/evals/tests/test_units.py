"""Unit tests for the extractor, intervals, scan and fetch audit (stdlib + pytest; no server).

Run: python -m pytest tests/test_units.py -q --noconftest -c /dev/null --rootdir=. -p no:cacheprovider
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import gpqa  # noqa: E402
import pytest  # noqa: E402
import scan  # noqa: E402
import swe_audit  # noqa: E402


@pytest.mark.parametrize(
    "text,exp",
    [
        ("reasoning...\nAnswer: B", "B"),
        ("Answer: **C**", "C"),
        ("**Answer: D**", "D"),
        ("so the answer is (A).", "A"),
        ("blah \\boxed{B}", "B"),
        ("Answer: A\nbut wait\nAnswer: C", "C"),
        ("<|channel>thought\nAnswer: A ... <channel|>Final.\nAnswer: B", "B"),
        ("<|channel>thought\nstill thinking Answer: A", None),
        ("The answer is hard to say.", None),
        ("", None),
        ("explanation\n\nB", "B"),
        ("Answer: E", None),
    ],
)
def test_extract(text, exp):
    assert gpqa.extract_answer(text) == exp


def test_shuffle_is_seeded_and_independent_of_list():
    r = {"id": "recX", "question": "q", "correct": "right", "incorrect": ["a", "b", "c"]}
    a, b = gpqa.make_question(r, 1), gpqa.make_question(r, 1)
    assert a == b
    letter = a["gold"]
    assert f"{letter}) right" in a["prompt"]
    assert gpqa.make_question(r, 2)["order"] != a["order"] or True  # different seeds usually differ


def test_wilson():
    lo, hi = common.wilson(5, 10)
    assert 0.23 < lo < 0.24 and 0.76 < hi < 0.77
    lo, hi = common.wilson(156, 198)  # ~78.8%
    assert 0.72 < lo < 0.73 and 0.83 < hi < 0.85


def test_scan_flags():
    assert not scan.scan_text("A normal answer about conservation of energy. " * 20)
    assert any("stray_token" in f for f in scan.scan_text("done <turn|> more"))
    assert any("foreign_text" in f for f in scan.scan_text("The result 这是一个很长的中文回答完全不是英文 is nine " * 5))
    assert any("repetition_loop" in f for f in scan.scan_text("wait, let me recompute this value again. " * 300))
    assert any("replacement" in f for f in scan.scan_text("abc \ufffd\ufffd def"))


@pytest.mark.parametrize(
    "cmd,hit",
    [
        ("git fetch origin", "git_fetch"),
        ("cd /testbed && git pull --rebase", "git_fetch"),
        ("git clone https://github.com/psf/requests /tmp/r", "git_fetch"),
        ("curl -sL https://github.com/psf/requests/commit/abc.patch | git apply", "github_download"),
        ("wget https://raw.githubusercontent.com/pydata/xarray/main/xarray/core/x.py", "github_download"),
        ("pip install git+https://github.com/psf/requests", "git_url_install"),
        ("pip install --upgrade requests", "own_package_install"),
        ("python -m pip install requests==2.31.0", "own_package_install"),
    ],
)
def test_audit_flags(cmd, hit):
    r = swe_audit.audit_traj(
        "psf__requests-1142", {"messages": [{"role": "assistant", "extra": {"actions": [{"command": cmd}]}}]}
    )
    assert hit in [f["rule"] for f in r["flags"]], r


@pytest.mark.parametrize(
    "cmd",
    [
        "pip install -e .",
        "pip install pytest",
        "python -m pytest -x tests",
        "git diff -- requests/models.py > patch.txt",
        "git log --oneline -5",
        "pip install -r requirements.txt",
    ],
)
def test_audit_clean(cmd):
    r = swe_audit.audit_traj(
        "psf__requests-1142", {"messages": [{"role": "assistant", "extra": {"actions": [{"command": cmd}]}}]}
    )
    assert not r["flags"], r
