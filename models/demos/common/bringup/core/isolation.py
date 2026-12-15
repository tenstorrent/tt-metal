# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""F339 (OWNER 2026-12-05): "A gate's isolation / prompt-leakage tests must reach the code a change touches; a gate
whose isolation tests cannot exercise the changed path fails." (DeepSeek-V4.1 FIX.50: the gather engine leaked index
keys between requests for 4 days; the isolation tests never ran it, and three perf picks touching it passed.)

A task's change is what its gate commits: the files modified or untracked under its paths (core/gate._dirty_under).
Its model code: the model's tt/ and its fork folder ttnn/ttnn/bringup/<ns>/. Once the model has isolation tests (a test
file under its folder with a module-level ``ISOLATION_TEST = True`` or ``= ("test_a", ...)``), a gate whose task changes
model code:
  - traces the changed Python files in its isolation units (``env``: testing/isolation_trace.py): what ran on any
    thread while a marked item ran, plus what its process ran while loading the model (F341);
  - fails unless every changed function of every hunk is hit by an isolation unit: a hunk's executable lines in a
    function, at least one hit per function; a hunk with none (a deleted line, a signature, a `raise` only) its
    enclosing function, at least one line of it; module and class level lines (import time) are not judged;
  - fails when it runs no isolation unit at all;
  - for a non-Python change (C++ kernels, native ops) needs the task's ``isolation_reach: [<module>:<function>, ...]``
    (the Python entries that drive it; module dotted or a file path) and one of them hit; none named fails.
Owner waivers: spec ``tests.isolation_waivers: {<task id>: {why: <reason>, items: [<file:function glob>, ...]}}`` (no
items: every item of the task); reported, never silent. A task with no model-code change is not judged. Only the gate
run judges (a passed task has no uncommitted change)."""

from __future__ import annotations

import ast
import fnmatch
import os
import re
import subprocess
from pathlib import Path

from models.demos.common.bringup.testing.isolation_trace import MARK, METRIC, TRACE_ENV

PLUGIN = "models.demos.common.bringup.testing.isolation_trace"
NATIVE = (".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".hh", ".inl")
_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", re.M)


def roots(spec) -> list[str]:
    """The model code: its tt/ and its fork folder (repo-relative prefixes)."""
    try:
        own = str(Path(spec.model_dir).resolve().relative_to(Path(spec.repo).resolve()))
    except ValueError:
        own = f"models/demos/{Path(spec.model_dir).name}"
    out = [f"{own}/tt/" if own != "." else "tt/"]
    ns = spec.get("forks.namespace")
    if ns:
        out.append(f"ttnn/ttnn/bringup/{ns}/")
    return out


def is_marked(path: Path) -> bool:
    try:
        return bool(MARK.search(Path(path).read_text(errors="replace")))
    except OSError:
        return False


def model_tests(spec) -> list[str]:
    """The model's isolation test files (repo-relative)."""
    repo = Path(spec.repo)
    return sorted(
        str(p.relative_to(repo))
        for p in Path(spec.model_dir).rglob("test_*.py")
        if "__pycache__" not in p.parts and is_marked(p)
    )


def is_test_code(path: str) -> bool:
    """F346 (DeepSeek-V4.1 IL.1, 2026-12-07): a fork's own unit test (ttnn/ttnn/bringup/<ns>/<op>/tests/unit/test_*.py)
    sits under the model-code roots; F339 asked the isolation tests to reach it and failed a bit-identical pick's accept
    gate. Test files are not serving code."""
    parts = Path(path).parts
    name = parts[-1] if parts else ""
    return "tests" in parts or name.startswith("test_") or name == "conftest.py"


def plan(spec, task: dict) -> dict | None:
    """What this gate must reach, or None when the rule does not apply (no model-code change, or a model without
    isolation tests yet). {"py", "native", "reach", "trace", "tests"}."""
    from models.demos.common.bringup.core.gate import _dirty_under

    paths = list(task.get("paths") or [])
    if not paths:
        return None
    pre = tuple(roots(spec))
    # F346: test code (a fork's tests/ folder, a test_*.py, conftest.py) is not serving code: nothing to reach
    changed = [p for p in _dirty_under(Path(spec.repo), paths) if p.startswith(pre) and not is_test_code(p)]
    py = [p for p in changed if p.endswith(".py")]
    native = [p for p in changed if p.endswith(NATIVE)]
    if not py and not native:
        return None
    tests = model_tests(spec)
    if not tests:
        return None
    reach = [str(x) for x in task.get("isolation_reach") or []]
    entries = [entry_file(spec, x) for x in reach]
    trace = sorted(set(py) | {f for f, _ in entries if f})
    return {"py": py, "native": native, "reach": reach, "trace": trace, "tests": tests}


def env(spec, p: dict) -> dict:
    """The gate's environment for the tracer: the plugin and the files (absolute)."""
    files = [str(Path(spec.repo) / f) for f in p.get("trace") or []]
    if not files:
        return {}
    have = [x for x in (os.environ.get("PYTEST_PLUGINS") or "").split(",") if x]
    return {TRACE_ENV: os.pathsep.join(files), "PYTEST_PLUGINS": ",".join(dict.fromkeys(have + [PLUGIN]))}


def hunks(repo: Path, rel: str) -> list[tuple[int, int, list[str]]]:
    """The changed new-side line ranges of a file against HEAD: (start, end, the deleted lines' text); end < start:
    lines deleted after start. A new file: all of it."""
    tracked = subprocess.run(["git", "cat-file", "-e", f"HEAD:{rel}"], cwd=repo, capture_output=True).returncode == 0
    if not tracked:
        n = len((Path(repo) / rel).read_text(errors="replace").splitlines())
        return [(1, n, [])] if n else []
    out = subprocess.run(
        ["git", "diff", "HEAD", "-U0", "--no-color", "--no-ext-diff", "--", rel],
        cwd=repo, capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    res = []
    for line in out.splitlines():
        m = _HUNK.match(line)
        if m:
            a = int(m.group(1))
            res.append((a, a + int(m.group(2) or 1) - 1, []))
        elif res and line.startswith("-") and not line.startswith("---"):
            res[-1][2].append(line[1:])
    return res


def _text_only(lines: list[str], docs: set, first: int | None = None) -> bool:
    """Blank, comment or docstring lines only (``first``: the lines' first line number, for ``docs``)."""
    return all(
        not s.strip() or s.strip().startswith("#") or (first is not None and first + i in docs)
        for i, s in enumerate(lines)
    )


def _old_docstring_texts(repo: Path, rel: str) -> set:
    """F357: the stripped text of every docstring line of HEAD's version of ``rel`` (a removed docstring line is not
    a code change; the removed lines carry no line numbers, so they are matched by text)."""
    r = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=repo, capture_output=True, text=True)
    if r.returncode != 0:
        return set()
    try:
        tree = ast.parse(r.stdout)
    except SyntaxError:
        return set()
    old = r.stdout.splitlines()
    return {old[i - 1].strip() for i in _docstring_lines(tree) if 0 < i <= len(old)}


def _gone_text_only(gone: list[str], old_docs: set) -> bool:
    """F357: removed lines that are blank, comments or lines of HEAD's docstrings."""
    return all(not s.strip() or s.strip().startswith("#") or s.strip() in old_docs for s in gone)


def _docstring_lines(tree) -> set:
    out = set()
    for node in ast.walk(tree):
        b = getattr(node, "body", None)
        if isinstance(b, list) and b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant):
            if isinstance(b[0].value.value, str):
                out.update(range(b[0].lineno, b[0].end_lineno + 1))
    return out


def code_map(text: str, name: str = "<file>") -> tuple[dict, list, set]:
    """({line: function} of the lines a function executes (no `raise` lines), [(first, last, function)] of every
    function, decorators included, the docstring lines). Function names are qualified (Class.method, outer.inner)."""
    tree = ast.parse(text)
    docs = _docstring_lines(tree)
    spans, raises = [], set()

    def walk(node, prefix):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = prefix + ch.name
                first = min([ch.lineno] + [d.lineno for d in ch.decorator_list])
                spans.append((first, ch.end_lineno, q))
                walk(ch, q + ".")
            elif isinstance(ch, ast.ClassDef):
                walk(ch, prefix + ch.name + ".")
            else:
                if isinstance(ch, ast.Raise):
                    raises.update(range(ch.lineno, ch.end_lineno + 1))
                walk(ch, prefix)

    walk(tree, "")
    lines = set()

    def code_lines(co):
        for c in co.co_consts:
            if hasattr(c, "co_code"):
                if c.co_flags & 0x1:  # CO_OPTIMIZED: a function (not a class body)
                    lines.update(ln for _, _, ln in c.co_lines() if ln)
                code_lines(c)

    code_lines(compile(text, name, "exec"))
    out = {}
    for ln in sorted(lines - raises):
        inner = [s for s in spans if s[0] <= ln <= s[1]]
        if inner:
            out[ln] = max(inner, key=lambda s: s[0])[2]
    return out, spans, docs


def entry_file(spec, name: str) -> tuple[str | None, str]:
    """(repo-relative file, function) of an isolation_reach entry: ``a.b.mod:Cls.fn`` or ``a/b/mod.py:Cls.fn``."""
    mod, _, fn = name.partition(":")
    repo = Path(spec.repo)
    cands = [mod] if mod.endswith(".py") else [mod.replace(".", "/") + ".py", mod.replace(".", "/") + "/__init__.py"]
    return next((c for c in cands if (repo / c).is_file()), None), fn


def units_of(spec, units: list[tuple[str, str]]) -> list[str]:
    """The gate's isolation units: those whose command names a marked test file."""
    from models.demos.common.bringup.core import stamps

    return [u for u, c in units if any(is_marked(f) for f in stamps.knob_files(c.split(), Path(spec.repo)))]


def rerun(spec, p: dict, units: list[tuple[str, str]], delta) -> set:
    """The isolation units to run even if a pass could be reused: all but those this task's gate kept with hits of
    every file to trace (a pass from before the rule, another task's run or a narrower trace has none)."""
    want = {os.path.realpath(Path(spec.repo) / f) for f in p.get("trace") or []}
    out = set()
    for u in units_of(spec, units):
        d = delta.get(u) if delta is not None else None
        recs = [v for k, v in ((d or {}).get("metrics") or {}).items() if k.startswith(METRIC) and isinstance(v, dict)]
        if not any(want <= {os.path.realpath(x) for x in v.get("traced") or []} for v in recs):
            out.add(u)
    return out


def _hits(spec, got: dict) -> tuple[dict, set, list]:
    """({file: lines hit}, files traced, [test node ids]) from the gate's isolation_reach_* metrics."""
    repo = Path(spec.repo).resolve()

    def rel(p):
        try:
            return str(Path(os.path.realpath(p)).relative_to(repo))
        except ValueError:
            return p

    hits, traced, tests = {}, set(), []
    for k, v in got.items():
        if not k.startswith(METRIC) or not isinstance(v, dict):
            continue
        traced |= {rel(p) for p in v.get("traced") or []}
        tests += list(v.get("tests") or [])
        for p, lines in (v.get("hits") or {}).items():
            hits.setdefault(rel(p), set()).update(lines)
    return hits, traced, tests


def judge(spec, task: dict, p: dict, got: dict, units: list[tuple[str, str]]) -> tuple[bool, list[str]]:
    """(ok, report lines) of the gate's isolation reach. ``got``: the gate's metrics; ``units``: (unit, command)."""
    tid, repo = task.get("id"), Path(spec.repo)
    head = "  isolation reach (F339, owner 2026-12-05)"
    iso = units_of(spec, units)
    changed = ", ".join(p["py"] + p["native"])
    if not iso:
        return False, [
            f"{head}: FAIL: the task changes model code ({changed}) and the gate runs no isolation test. The model's "
            f"isolation tests: {', '.join(p['tests'])}; add the one(s) that reach the change to the gate"
        ]
    hits, traced, tests = _hits(spec, got)
    missed, notes = [], []
    untraced = [f for f in p["trace"] if f not in traced]
    if untraced:
        return False, [
            f"{head}: FAIL: no hits recorded for {', '.join(untraced)} by the isolation units {', '.join(iso)} (a unit "
            f"kept or reused from a run without the tracer, or the run recorded nothing): `gate {tid} --rerun "
            f"{','.join(iso)}`"
        ]
    n = 0
    for f in p["py"]:
        text = (repo / f).read_text(errors="replace")
        try:
            lines, spans, docs = code_map(text, f)
        except SyntaxError as e:
            missed.append(f"{f}: does not parse ({e})")
            continue
        got_f, src = hits.get(f) or set(), text.splitlines()
        old_docs = _old_docstring_texts(repo, f)  # F357
        for a, b, gone in hunks(repo, f):
            lo, hi = (a, b) if b >= a else (a, a + 1)
            if _text_only(src[a - 1 : b], docs, a) and _gone_text_only(gone, old_docs):
                continue  # comments, blank lines, docstrings
            by_fn = {}
            for ln in range(lo, hi + 1) if b >= a else ():
                if ln in lines:
                    by_fn.setdefault(lines[ln], []).append(ln)
            if not by_fn:  # no executable line of its own: its enclosing function
                inner = [s for s in spans if s[0] <= lo and hi <= s[1]]
                if not inner:
                    continue  # module / class level: import time
                s = max(inner, key=lambda x: x[0])
                by_fn = {s[2]: [ln for ln in range(s[0], s[1] + 1) if ln in lines]}
            for fn, lns in by_fn.items():
                n += 1
                if not got_f & set(lns):
                    # F344 (owner 2026-12-06, IQ.1: 1.5 h of gate re-run for a branch only a non-default setting takes):
                    # a changed branch of a function the isolation tests DID enter is reported, not failed; a changed
                    # function they never enter still fails
                    body = {ln for ln, q in lines.items() if q == fn}
                    if got_f & body:
                        notes.append(f"{f}:{fn} (lines {a}-{max(a, b)}): branch not run by the isolation tests")
                    else:
                        missed.append(f"{f}:{fn} (lines {a}-{max(a, b)})")
    if p["native"]:
        if not p["reach"]:
            missed.append(
                f"native change(s) {', '.join(p['native'])}: name the Python entry that drives them, task {tid}'s "
                "`isolation_reach: [<module>:<function>, ...]` in tasks.yaml (the overseer adds it); one must be hit"
            )
        else:
            ok_any = False
            for name in p["reach"]:
                f, fn = entry_file(spec, name)
                if f is None:
                    notes.append(f"isolation_reach {name}: no such module")
                    continue
                lines, _, _ = code_map((repo / f).read_text(errors="replace"), f)
                body = {ln for ln, q in lines.items() if q == fn or q.startswith(fn + ".")}
                if not body:
                    notes.append(f"isolation_reach {name}: no function {fn} in {f}")
                ok_any = ok_any or bool(body & (hits.get(f) or set()))
            n += 1
            if not ok_any:
                missed.append(
                    f"native change(s) {', '.join(p['native'])}: none of their entries {p['reach']} reached"
                    + (f" ({'; '.join(notes)})" if notes else "")
                )
    w = (spec.get("tests.isolation_waivers") or {}).get(tid) if spec is not None else None
    waived = []
    if w and missed:
        pats = list(w.get("items") or ["*"])
        waived = [m for m in missed if any(fnmatch.fnmatch(m.split(" (")[0], x) for x in pats)]
        missed = [m for m in missed if m not in waived]
    verdict = "FAIL: " if missed else ""
    out = [f"{head}: {verdict}{n} changed function(s); isolation units {', '.join(iso)} ({len(set(tests))} test(s))"]
    out += [f"    WAIVED (owner, tests.isolation_waivers: {w.get('why', '')}): {m}" for m in waived]
    out += [f"    note: {m}" for m in notes]
    if missed:
        out += [f"    not reached: {m}" for m in missed]
        out.append(
            "    every measured unit stays kept: never change or revert code to get around this check (F348: that"
            " re-runs the whole gate); add one isolation test that reaches it (ISOLATION_TEST = True in its file),"
            " or the overseer asks the owner for a waiver (tests.isolation_waivers) of load-time code"
        )
    return not missed, out
