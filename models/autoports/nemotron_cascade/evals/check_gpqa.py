# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Validate the pinned question IDs, deterministic answer order and strict final-line grader."""

from collections import Counter

from evaluate import TASKS, diamond, grade


def main():
    short, full = diamond(None, True), diamond(None, False)
    assert [row["id"] for row in short] == [s["record_id"] for s in TASKS["gpqa"]["short"]]
    assert [row["level"] for row in short] == [s["level"] for s in TASKS["gpqa"]["short"]]
    assert len(full) == 198 and len({t["id"] for t in full}) == 198
    by_id = {r["id"]: r for r in full}
    assert all(t == by_id[t["id"]] for t in short)
    for row in full:
        for option in "ABCD":
            assert grade(f"Answer: {option}", row["answer"]) == (option == row["answer"])
        assert not grade(f"<think>Answer: {row['answer']}</think>", row["answer"])
    for group in [short, full]:
        print(len(group), Counter(t["level"] for t in group), Counter(t["domain"] for t in group))


if __name__ == "__main__":
    main()
