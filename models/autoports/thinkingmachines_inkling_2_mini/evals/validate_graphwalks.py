#!/usr/bin/env -S python3 -B
# SPDX-License-Identifier: Apache-2.0

"""Validate the staged GraphWalks tasks against an independent BFS solution."""

import argparse
import re
from collections import defaultdict
from pathlib import Path

from graphwalks import prepare, score

GRAPH_MARKER = "Here is the graph to operate on:\nThe graph has the following edges:\n"
OPERATION = re.compile(r"from node ([0-9a-f]{10}).*exactly depth (\d+)")


def validate(dataset: Path) -> None:
    items = prepare(dataset)
    if len({item["id"] for item in items}) != 12:
        raise ValueError("Expected 12 distinct tasks")
    if sum(not item["answer_nodes"] for item in items) != 1:
        raise ValueError("Expected one empty answer")
    if {item["depth"] for item in items} != set(range(1, 11)):
        raise ValueError("Expected tasks at every depth from 1 through 10")

    for item in items:
        [message] = item["messages"]
        if message["role"] != "user":
            raise ValueError(f"Unexpected message role for {item['id']}")
        graph_and_operation = message["content"].split(GRAPH_MARKER, 1)[1]
        graph, operation = graph_and_operation.split("\n\n\nOperation:\n", 1)
        match = OPERATION.search(operation)
        if match is None or int(match.group(2)) != item["depth"]:
            raise ValueError(f"Unexpected BFS operation for {item['id']}")

        neighbors = defaultdict(set)
        for edge in graph.splitlines():
            src, dst = edge.split(" -> ")
            neighbors[src].add(dst)
        frontier = {match.group(1)}
        visited = frontier.copy()
        for _ in range(item["depth"]):
            frontier = {dst for src in frontier for dst in neighbors[src]} - visited
            visited.update(frontier)

        if frontier != set(item["answer_nodes"]):
            raise ValueError(f"Incorrect gold answer for {item['id']}")
        answer = "Final Answer: [" + ", ".join(sorted(frontier)) + "]"
        if score(item, answer) != 1.0:
            raise ValueError(f"Scorer did not accept the gold answer for {item['id']}")
    print(f"Validated {len(items)} GraphWalks tasks")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to the staged data directory")
    validate(parser.parse_args().dataset)


if __name__ == "__main__":
    main()
