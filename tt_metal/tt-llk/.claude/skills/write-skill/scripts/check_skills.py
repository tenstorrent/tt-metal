#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Find dead references and missing wiring in the tt-llk skills.

usage: python3 .claude/skills/write-skill/scripts/check_skills.py

Checks .claude and .cursor: relative links and repo paths exist, each
skill's `name` matches its directory, and each skill is named in CLAUDE.md or
race-audit-all. Skips bug-audit/packs and placeholders such as test_op.py. It cannot
tell whether a statement is true. Exits 1 on a problem.
"""

import re
import subprocess
import sys
from pathlib import Path

LLK = Path(__file__).resolve().parents[4]
REPO = LLK.parents[1]
# Mined records of past fixes: their paths may be gone on purpose.
SKIP = "bug-audit/packs/"
LINK = re.compile(r"\]\(([^)#\s]+)")
CODE = re.compile(r"`([^`\n]+)`")
ROOTS = (".claude/", ".cursor/", ".github/", "tests/", "docs/", "perf/", "common/")
ROOTS += ("tt_llk_", "tt_metal/", "ttnn/", "tech_reports/", "tools/")
PATH = re.compile(r"[\w./-]+/[\w.-]+\.(?:md|mdc|py|sh|h|hpp|cpp|cc|js|yaml|yml|json)")
PLACEHOLDER = re.compile(r"\.\.\.|(?:^|[/_])op[_.]")  # test_op.py, new_op.h


def exists(code: str) -> bool:
    """A tracked or generated (gitignored) file, by full path or by its last parts."""
    if (LLK / code).exists() or (REPO / code).exists():
        return True
    tracked = ["git", "-C", REPO, "ls-files", "--", code, f"*/{code}"]
    ignored = ["git", "-C", LLK, "check-ignore", "-q", code]
    found = subprocess.run(tracked, capture_output=True, text=True, check=True).stdout
    # A deletion that is not staged yet is still listed.
    if any((REPO / name).exists() for name in found.splitlines()):
        return True
    return subprocess.run(ignored, check=False).returncode == 0


def dead_references(path: Path) -> list[str]:
    found = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        for target in LINK.findall(CODE.sub("", line)):  # `[a](b)` is an example
            if "://" not in target and not (path.parent / target).exists():
                found.append(f"{number}: dead link {target}")
        for code in CODE.findall(line):
            code = re.sub(r":\d[\d,-]*$", "", code)  # file.h:123
            if not PATH.fullmatch(code) or PLACEHOLDER.search(code):
                continue
            if code.startswith(ROOTS) and not exists(code):
                found.append(f"{number}: no such file {code}")
    return found


def main() -> int:
    problems = []
    docs = [
        path
        for folder in (".claude", ".cursor")
        for path in sorted((LLK / folder).rglob("*.md*"))
        if SKIP not in path.as_posix()
    ]
    for path in docs:
        name = path.relative_to(LLK)
        problems += [f"{name}:{problem}" for problem in dead_references(path)]

    skills = LLK / ".claude/skills"
    index = (LLK / ".claude/CLAUDE.md").read_text()
    index += (skills / "race-audit-all/SKILL.md").read_text()
    for path in sorted(skills.glob("*/SKILL.md")):
        skill = path.parent.name
        name = re.search(r"^name: *(\S+)", path.read_text(), re.M)
        if not name or name[1] != skill:
            problems.append(f"{path.relative_to(LLK)}: name is not {skill}")
        if f"`{skill}`" not in index:
            problems.append(
                f"{path.relative_to(LLK)}: not listed in CLAUDE.md or race-audit-all"
            )

    print("\n".join(problems) or f"{len(docs)} files: no problems found")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())
