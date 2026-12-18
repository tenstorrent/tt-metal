#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run both tests/ttnn import rules, parsing each selected file once.

Files under tests/ttnn/unit_tests/ are checked for model packages and shared helpers.
Other files under tests/ttnn/ are checked for shared helpers only.
With filenames, only those files are checked. This is what pre-commit passes.
With no filenames, or when this script or the shared loader is among them, each rule
scans the whole tree it owns. Editing one checker script rescans only that checker's tree.
"""

import sys

import check_ttnn_tests_do_not_import_shared_helpers as helpers
import check_unit_tests_do_not_import_models as unit
from python_imports import parse_failure, parse_python, read_python_bytes


def _rel(path):
    return path.resolve().relative_to(unit._REPO_ROOT).as_posix()


def _remember(rules, paths, rule):
    for path in paths:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        rules.setdefault(resolved, set()).add(rule)


def _selected(argv):
    """Resolved path to the rules that apply, in report order."""
    rules = {}
    _remember(rules, unit.paths_to_check(argv), "model")
    _remember(rules, helpers.paths_to_check(argv), "helper")
    return sorted(rules, key=_rel), rules


def _format(rel, hits):
    return [f"{rel}:{lineno}: {statement}" for lineno, statement in hits]


def _report(header, violations, clean):
    if violations:
        print(header)
        for violation in violations:
            print(violation)
        return True
    if clean is not None:
        print(clean)
    return False


def _clean(active, blocked, whole_tree, tree_message, given_message):
    if not active or blocked:
        return None
    return tree_message if whole_tree else given_message


def main(argv):
    order, rules = _selected(argv)
    shared_parse = []
    model = []
    helper = []
    model_blocked = False
    helper_blocked = False
    for path in order:
        rel = _rel(path)
        applied = rules[path]
        try:
            tree = parse_python(read_python_bytes(path), path)
        except SyntaxError as exc:
            failure = parse_failure(rel, exc)
            if "model" in applied and "helper" in applied:
                shared_parse.append(failure)
                model_blocked = True
                helper_blocked = True
            elif "model" in applied:
                model.append(failure)
            else:
                helper.append(failure)
            continue
        if "model" in applied:
            model.extend(_format(rel, unit.violations_in_tree(tree)))
        if "helper" in applied:
            helper.extend(_format(rel, helpers.violations_in_tree(tree)))

    for line in shared_parse:
        print(line)
    model_active = unit.checks_whole_tree(argv) or any("model" in applied for applied in rules.values())
    helper_active = helpers.checks_whole_tree(argv) or any("helper" in applied for applied in rules.values())
    failed = bool(shared_parse)
    failed = (
        _report(
            unit.HEADER,
            model,
            _clean(model_active, model_blocked, unit.checks_whole_tree(argv), unit.CLEAN_TREE, unit.CLEAN_GIVEN),
        )
        or failed
    )
    failed = (
        _report(
            helpers.HEADER,
            helper,
            _clean(
                helper_active,
                helper_blocked,
                helpers.checks_whole_tree(argv),
                helpers.CLEAN_TREE,
                helpers.CLEAN_GIVEN,
            ),
        )
        or failed
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
