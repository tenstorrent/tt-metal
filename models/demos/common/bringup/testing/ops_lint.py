# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Bring-up ops before stock TTNN (F113, owner). ``ttnn/ttnn/bringup/INDEX.md`` has one entry per op folder:

    - `ttnn.bringup.<op>` (<folder>): <what it does>.
      Consider instead of: <stock op>, <stock op>; <composition>. -> <folder>/README.md

and every op folder a README.md with SECTIONS. An op folder is a legacy flat fork ``<op>`` or a model's fork
``<ns>/<op>`` (F327: inside a model namespace folder, testing/fork_scope.py), listed as ``ttnn.bringup.<ns>.<op>``
(<ns>/<op>). Checks:
  docs    an op folder has a README.md with every section and an INDEX.md entry; for an agent step, the folders it
          changed or created; ``python -m models.demos.common.bringup.testing.ops_lint`` checks all of them
  stock   a line a step adds to the model's code (tt/**.py, bringup/hooks.py) that calls a stock op an INDEX entry lists
          as a standalone "Consider instead of" item (``ttnn.all_gather``, not a composition ``ttnn.all_gather +
          ttnn.add`` or ``a per-expert ttnn.linear loop``) needs one line in the model's BREADCRUMBS.md:
          ``stock <ttnn.op> instead of <ttnn.bringup.op>: <reason>``. Soft: justified, never banned. The entries
          offered: the legacy flat forks and, for a model with forks.namespace, every model's (another model's op is
          a source to copy into the model's own folder); never another model's op to an unscoped model."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

from models.demos.common.bringup.testing.fork_scope import is_namespace
from models.demos.common.bringup.testing.settings_lint import _base_lines

FORKS = "ttnn/ttnn/bringup/"
SECTIONS = (
    "## What it does",
    "## Consider it instead of",
    "## Options",
    "## Measured",
    "## Limits",
    "## How to call",
    "## Used by",
)
NOT_OPS = {"__pycache__", "_testing", "common", "host"}  # F328: a namespace's shared kernels / host helpers, not ops
STOCK_ITEM = re.compile(r"`?(ttnn(?:\.\w+)+)`?")


def _dirs(d: Path) -> list[str]:
    return sorted(p.name for p in d.iterdir() if p.is_dir() and p.name not in NOT_OPS and not p.name.startswith("."))


def op_folders(root: Path) -> list[str]:
    """The legacy flat forks <op> and every model namespace's forks <ns>/<op>."""
    out = []
    for name in _dirs(root):
        out += [f"{name}/{op}" for op in _dirs(root / name)] if is_namespace(root, name) else [name]
    return out


def changed_folders(root: Path, changed: list[str]) -> list[str]:
    """The op folders (<op> or <ns>/<op>) that changed files sit in."""
    out = set()
    for c in changed:
        if not c.startswith(FORKS):
            continue
        parts = c[len(FORKS) :].split("/")
        if len(parts) < 2:
            continue
        if is_namespace(root, parts[0]):
            if len(parts) >= 3 and parts[1] not in NOT_OPS:
                out.add(f"{parts[0]}/{parts[1]}")
        else:
            out.add(parts[0])
    return sorted(out)


def parse_index(text: str) -> dict[str, dict]:
    """folder -> {"op": its first listed callable, "consider": [standalone stock ops]}."""
    out, entry = {}, None
    for line in text.splitlines():
        if line.startswith("- `"):
            entry = {"op": line[3:].split("`", 1)[0], "consider": []}
        elif entry is not None and "Consider instead of:" in line:
            body, _, tail = line.split("Consider instead of:", 1)[1].partition("->")
            m = re.search(r"([\w.-]+(?:/[\w.-]+)?)/README\.md", tail)
            if m:
                for item in re.split(r"[,;]", body.strip().rstrip(".")):
                    prefix = ""
                    for part in item.split(" / "):  # `ttnn.experimental.a / b`: b shares a's module path
                        part = part.strip().rstrip(".").strip("`")
                        if prefix and not part.startswith("ttnn."):
                            part = prefix + part
                        s = STOCK_ITEM.fullmatch(part)
                        if not s:
                            break
                        entry["consider"].append(s.group(1))
                        prefix = s.group(1).rsplit(".", 1)[0] + "."
                out[m.group(1)] = entry
            entry = None
    return out


def doc_problems(root: Path, folders: list[str] | None = None) -> list[str]:
    index = parse_index((root / "INDEX.md").read_text()) if (root / "INDEX.md").exists() else {}
    out = []
    for f in op_folders(root) if folders is None else folders:
        if not (root / f).is_dir() or f in NOT_OPS:
            continue
        readme = root / f / "README.md"
        if not readme.exists():
            out.append(f"{FORKS}{f}: no README.md (sections: {', '.join(SECTIONS)})")
        else:
            text = readme.read_text()
            missing = [s for s in SECTIONS if s not in text]
            if missing:
                out.append(f"{FORKS}{f}/README.md: missing sections {missing}")
        if f not in index:
            out.append(
                f"{FORKS}{f}: no INDEX.md entry (`- \\`ttnn.bringup.<op>\\` ({f}): ...` + `Consider instead of:`)"
            )
    return out


def _dotted(node) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def _calls(text: str, names: set, pats: dict) -> list[tuple[int, str]]:
    """F174: (line, op) of real calls to the listed stock ops: the parsed code, never a name inside a string or comment
    (DeepSeek-V4.1 P.22: a Setting's help text naming the stock op cost a whole agent attempt). A file that does not
    parse falls back to the line pattern outside comments."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return [
            (n, s)
            for n, ln in enumerate(text.splitlines(), 1)
            if not ln.lstrip().startswith("#")
            for s, pat in pats.items()
            if pat.search(ln)
        ]
    return sorted(
        (c.lineno, _dotted(c.func)) for c in ast.walk(tree) if isinstance(c, ast.Call) and _dotted(c.func) in names
    )


def stock_problems(
    repo: Path, model_dir: str, files: list[str], breadcrumbs: Path, base: str | None = "HEAD", ns: str | None = None
):
    index = parse_index((repo / FORKS / "INDEX.md").read_text()) if (repo / FORKS / "INDEX.md").exists() else {}
    alt: dict[str, list[str]] = {}
    for folder, e in index.items():
        if "/" in folder and not ns:  # another model's op: a copy source for a scoped model only (F327)
            continue
        for s in e["consider"]:
            alt.setdefault(s, []).append(e["op"])
    if not alt:
        return []
    pats = {s: re.compile(r"(?<![\w.])" + re.escape(s) + r"\s*\(") for s in alt}
    from models.demos.common.bringup.core.chunked import read_log

    notes = read_log(breadcrumbs).lower()  # F265: the rolled chunks too
    model_dir = model_dir.rstrip("/") + "/"
    out = []
    for rel in files:
        p = repo / rel
        if not (rel.startswith(model_dir + "tt/") or rel == model_dir + "bringup/hooks.py") or not rel.endswith(".py"):
            continue
        if not p.is_file():
            continue
        had = _base_lines(repo, rel, base)
        text = p.read_text(errors="replace")
        lines = text.splitlines()
        for n, s in _calls(text, set(alt), pats):
            line = lines[n - 1] if 0 < n <= len(lines) else ""
            if line.strip() in had:
                continue
            if True:
                if f"stock {s} instead of".lower() not in notes:
                    out.append(
                        f"{rel}:{n}: calls {s}; INDEX.md lists {' / '.join(alt[s])} to consider instead: use it, or "
                        f"justify in BREADCRUMBS.md with one line `stock {s} instead of {alt[s][0]}: <reason>`"
                        + (
                            f" (an op outside ttnn.bringup.{ns} is copied into ttnn/ttnn/bringup/{ns}/ first: "
                            "fork_op.py --from)"
                            if ns and any(not o.startswith(f"ttnn.bringup.{ns}.") for o in alt[s])
                            else ""
                        )
                    )
    return out


def violations(repo: Path, model_dir: str, changed: list[str], breadcrumbs: Path, ns: str | None = None) -> list[str]:
    folders = changed_folders(repo / FORKS, changed)
    return doc_problems(repo / FORKS, folders) + stock_problems(repo, model_dir, changed, breadcrumbs, ns=ns)


def main(argv=None) -> int:
    root = Path(__file__).resolve().parents[5] / FORKS
    bad = doc_problems(root)
    for v in bad:
        print(f"FAIL {v}")
    print(f"ops lint: {len(op_folders(root))} op folders, {len(bad)} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
