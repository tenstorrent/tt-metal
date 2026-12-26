# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Inspect repetitive reply endings of arbitrary period without printing model text."""

import argparse
import json
from collections import Counter
from pathlib import Path


def suffix_period(sequence, minimum, repetitions=5):
    """Return start and shortest exact period of the longest qualifying suffix.

    An ending may stop partway through its next repeat. Reverse the sequence.
    For every prefix of length n, the longest matching proper border b gives
    the shortest (possibly incomplete) period n-b. A failed match reuses
    the previous border's prefix function, so total work is linear.
    """
    if len(sequence) < max(minimum, repetitions):
        return None
    reverse = sequence[::-1]
    border = [0] * len(reverse)
    longest = None
    for i in range(1, len(reverse)):
        j = border[i - 1]
        while j and reverse[i] != reverse[j]:
            j = border[j - 1]
        j += int(reverse[i] == reverse[j])
        border[i] = j
        n = i + 1
        if n >= minimum and n >= repetitions * (n - j):
            longest = (len(sequence) - n, n - j)
    return longest


def inspect(folder):
    counts = Counter()
    matches = []
    with (folder / "replies.jsonl").open() as records:
        for line, reply in enumerate(map(json.loads, records)):
            if reply["task"] == "probe":
                continue
            counts["replies"] += 1
            fields = {}
            if "token_ids" in reply:
                assert len(reply["token_ids"]) == reply["usage"]["completion_tokens"]
                fields["ids"] = reply["token_ids"]
            for key in ("content", "reasoning", "reasoning_content"):
                value = (reply.get("message") or {}).get(key)
                if value:
                    fields[key] = value
            for key, value in fields.items():
                counts[key] += 1
                result = suffix_period(value, 128 if key == "ids" else 256)
                if result is not None:
                    start, period = result
                    assert value[start : len(value) - period] == value[start + period :]
                    matches.append(
                        dict(
                            line=line,
                            task=reply["task"],
                            finish=reply.get("finish_reason"),
                            field=key,
                            start=start,
                            length=len(value) - start,
                            period=period,
                        )
                    )
    return dict(counts=counts, matches=matches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    options = parser.parse_args()
    print(json.dumps(inspect(options.out), indent=2))
