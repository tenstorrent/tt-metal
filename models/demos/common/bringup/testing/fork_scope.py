# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Model-scoped forks (F327, owner 2026-12-03). A model whose spec declares ``forks: {namespace: <ns>}`` keeps its
forks in ``ttnn/ttnn/bringup/<ns>/<op>/``, registered as ``ttnn.bringup.<ns>.<op>``, and uses no other model's forks.
An op enters that folder only as a copy (``ttnn/ttnn/bringup/fork_op.py --model <ns>``): from stock TTNN, from another
model's folder, or from a legacy flat fork ``ttnn/ttnn/bringup/<op>/``.

The lint, for an agent step of a scoped model (orchestrator; unscoped models are never checked):
  calls  a line the step adds to the model's code (tt/**.py, bringup/hooks.py, tests/**.py) may name
         ``ttnn.bringup.<ns>.*`` and stock ttnn, never another ``ttnn.bringup.*`` (another model's namespace, a legacy
         flat fork, a bare ``ttnn.bringup`` that hides which op)
  edits  the step may not change files in another model's namespace folder or in a legacy flat fork folder

``python -m models.demos.common.bringup.testing.fork_scope --spec <spec>`` checks every line of the model's code (not
only added lines): zero refusals there means the model is fully on its own namespace."""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

from models.demos.common.bringup.testing.settings_lint import _base_lines

FORKS = "ttnn/ttnn/bringup/"
MARKER = "namespace_nanobind.cpp"  # a model namespace folder has it (fork_op.py writes it); a fork folder never does
NOT_OPS = {"__pycache__", "_testing"}


def _other_users(repo: Path, top: str, skip: str | None) -> list[str]:
    """F328: the models (other than ``skip``) whose code names the legacy fork ``top`` (ttnn.bringup.<top> or its
    folder); empty when the scoped model was its only user."""
    pat = re.compile(r"bringup[./]" + re.escape(top) + r"\b")
    out = []
    for d in sorted((repo / "models" / "demos").iterdir()):
        if not d.is_dir() or (skip and str(d.relative_to(repo)) == skip.rstrip("/")):
            continue
        for p in d.rglob("*.py"):
            try:
                if pat.search(p.read_text(errors="replace")):
                    out.append(d.name)
                    break
            except OSError:
                pass
    return out


RULE_CALL = (
    "a scoped model calls only its own forks (ttnn.bringup.{ns}.*) and stock ttnn; copy the op into "
    "ttnn/ttnn/bringup/{ns}/ with `fork_op.py --model {ns} --from <its folder>` (skill bringup-fork-op)"
)
RULE_EDIT = (
    "a scoped model changes only its own fork folder ttnn/ttnn/bringup/{ns}/; another model's copy and the legacy flat "
    "forks are sources to copy from, never to edit"
)


def is_namespace(root: Path, name: str) -> bool:
    return (root / name / MARKER).is_file()


def namespaces(root: Path) -> list[str]:
    """The model namespace folders under ``root`` (ttnn/ttnn/bringup)."""
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and (p / MARKER).is_file())


def model_code(model_dir: str, rel: str) -> bool:
    model_dir = model_dir.rstrip("/") + "/"
    return rel.endswith(".py") and (
        rel.startswith(model_dir + "tt/")
        or rel.startswith(model_dir + "tests/")
        or rel == model_dir + "bringup/hooks.py"
    )


def _parents(tree) -> dict:
    return {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}


def _is_ttnn_bringup(node) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "bringup"
        and isinstance(node.value, ast.Name)
        and node.value.id == "ttnn"
    )


def foreign_refs(text: str, ns: str) -> list[tuple[int, str]]:
    """(line, name) of every ttnn.bringup reference in ``text`` that is not ``ttnn.bringup.<ns>...``: attribute chains
    and imports in the parsed code, never a name inside a string or comment."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    up, out = _parents(tree), []
    for node in ast.walk(tree):
        if _is_ttnn_bringup(node):
            parent = up.get(node)
            if isinstance(parent, ast.Attribute) and parent.value is node:
                if parent.attr != ns:
                    out.append((node.lineno, f"ttnn.bringup.{parent.attr}"))
            else:
                out.append((node.lineno, "ttnn.bringup"))
        elif isinstance(node, ast.Import):
            for a in node.names:
                parts = a.name.split(".")
                if parts[:2] == ["ttnn", "bringup"] and (len(parts) < 3 or parts[2] != ns):
                    out.append((node.lineno, a.name))
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            parts = node.module.split(".")
            if parts[:2] == ["ttnn", "bringup"]:
                if len(parts) >= 3:
                    if parts[2] != ns:
                        out.append((node.lineno, node.module))
                else:
                    out += [(node.lineno, f"ttnn.bringup.{a.name}") for a in node.names if a.name != ns]
            elif parts == ["ttnn"]:
                out += [(node.lineno, "ttnn.bringup") for a in node.names if a.name == "bringup"]
    return sorted(set(out))


def call_problems(repo: Path, model_dir: str, ns: str, files: list[str], base: str | None = "HEAD") -> list[str]:
    out = []
    for rel in sorted(set(files)):
        p = repo / rel
        if not model_code(model_dir, rel) or not p.is_file():
            continue
        had = _base_lines(repo, rel, base)
        text = p.read_text(errors="replace")
        lines = text.splitlines()
        for n, name in foreign_refs(text, ns):
            line = lines[n - 1] if 0 < n <= len(lines) else ""
            if line.strip() in had:  # an existing line; only what the step adds is its problem
                continue
            out.append(f"{rel}:{n}: refused: uses {name}: " + RULE_CALL.format(ns=ns))
    return out


def _first_changed_line(repo: Path, rel: str, base: str | None) -> int:
    p = repo / rel
    if not p.is_file():
        return 1  # deleted
    had = _base_lines(repo, rel, base)
    for n, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
        if line.strip() and line.strip() not in had:
            return n
    return 1


def edit_problems(
    repo: Path,
    ns: str,
    changed: list[str],
    base: str | None = "HEAD",
    model_dir: str | None = None,
    legacy_edits: bool = False,
) -> list[str]:
    """F353: ``legacy_edits`` (a task's ``legacy_fork_edits: true``) lets that task change legacy flat forks, e.g. a
    merge of main whose API changes break them in the same build; another model's namespace folder stays refused."""
    root = repo / FORKS
    out = []
    retired = {}  # F328: a legacy fork deleted whole, no other model calls it: the move into <ns>/ retires it
    for rel in sorted(set(changed)):
        if not rel.startswith(FORKS):
            continue
        rest = rel[len(FORKS) :]
        if (
            "/" not in rest
        ):  # INDEX.md, bringup_nanobind.cpp, CMakeLists.txt, ...: shared files, the task's paths decide
            continue
        top = rest.split("/", 1)[0]
        if top == ns or top in NOT_OPS:
            continue
        if not is_namespace(root, top) and not (root / top).exists():
            if top not in retired:
                retired[top] = not _other_users(repo, top, model_dir)
            if retired[top]:
                continue
        if legacy_edits and not is_namespace(root, top) and (root / top).is_dir():
            continue
        what = (
            f"another model's fork folder ({top}/)"
            if is_namespace(root, top)
            else (
                f"a legacy flat fork ({top}/)"
                if (root / top).is_dir()
                else f"a flat fork folder ({top}/; new forks go in {ns}/)"
            )
        )
        out.append(f"{rel}:{_first_changed_line(repo, rel, base)}: refused: changes {what}: " + RULE_EDIT.format(ns=ns))
    return out


def violations(
    repo: Path,
    model_dir: str,
    ns: str | None,
    changed: list[str],
    base: str | None = "HEAD",
    legacy_edits: bool = False,
) -> list[str]:
    """The refusals for one agent step of a model; none for a model without forks.namespace (opt-in)."""
    if not ns:
        return []
    return call_problems(repo, model_dir, ns, changed, base) + edit_problems(
        repo, ns, changed, base, model_dir, legacy_edits=legacy_edits
    )


def full_scan(repo: Path, model_dir: str, ns: str) -> list[str]:
    """Every line of the model's code (not only added lines)."""
    d = repo / model_dir
    files = [str(p.relative_to(repo)) for p in sorted(d.rglob("*.py"))] if d.is_dir() else []
    return call_problems(repo, model_dir, ns, files, base=None)


def main(argv=None) -> int:
    from models.demos.common.bringup.core.spec import Spec

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    a = ap.parse_args(argv)
    spec = Spec.load(a.spec)
    ns = spec.get("forks.namespace")
    if not ns:
        print(f"{spec.model}: no forks.namespace in the spec (unscoped model): nothing to check")
        return 0
    model_dir = str(spec.model_dir.relative_to(spec.repo))
    bad = full_scan(spec.repo, model_dir, ns)
    for v in bad:
        print(f"FAIL {v}")
    print(f"fork scope ({spec.model}, ttnn.bringup.{ns}): {len(bad)} refusals")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
