# SPDX-License-Identifier: Apache-2.0

"""Build the offline subset from the pinned publisher Parquet file."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import pyarrow.parquet as pq
from graphwalks import DATASET_FILE, DATASET_REVISION, DATASET_SHA256

DEPTH_BANDS = ((1, 3), (4, 5), (6, 8), (9, 10))
OPERATION = re.compile(
    r"^Perform a BFS from node ([0-9a-f]{10}) and return only the nodes "
    r"at exactly depth (\d+) \(not nodes at intermediate depths\)\.$",
    re.MULTILINE,
)
SEED = "inkling-2-mini/graphwalks/bfs-256k/v1"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def candidates(source: Path) -> list[dict]:
    items = []
    parquet = pq.ParquetFile(source)
    row_index = 0
    for batch in parquet.iter_batches(batch_size=16):
        for row in batch.to_pylist():
            # The official shard has two disjoint prompt-size clusters.
            if row["problem_type"] == "bfs" and row["prompt_chars"] < 500_000:
                prompt = row["prompt"]
                operation = OPERATION.search(prompt)
                if operation is None:
                    raise ValueError(f"Could not locate the BFS operation in row {row_index}")
                items.append(
                    {
                        "id": f"graphwalks-bfs-256k-{row_index:03d}",
                        "suite": "graphwalks",
                        "messages": [{"role": "user", "content": prompt}],
                        "answer_nodes": row["answer_nodes"],
                        "source_row": row_index,
                        "depth": int(operation.group(2)),
                    }
                )
            row_index += 1
    if len(items) != 100:
        raise ValueError(f"Expected 100 BFS 256K rows, found {len(items)}")
    return items


def sample_key(item: dict) -> bytes:
    return hashlib.sha256(f"{SEED}/{item['id']}".encode()).digest()


def select(items: list[dict]) -> tuple[list[dict], list[dict]]:
    selected = []
    strata = []
    for lo, hi in DEPTH_BANDS:
        band = [item for item in items if lo <= item["depth"] <= hi]
        empty = [item for item in band if not item["answer_nodes"]]
        nonempty = sorted(
            (item for item in band if item["answer_nodes"]),
            key=lambda item: (len(item["answer_nodes"]), item["source_row"]),
        )
        bins = 3 - bool(empty)
        picked = [min(empty, key=sample_key)] if empty else []
        for i in range(bins):
            start = i * len(nonempty) // bins
            end = (i + 1) * len(nonempty) // bins
            picked.append(min(nonempty[start:end], key=sample_key))
        selected.extend(picked)
        strata.append(
            {
                "depth_range": [lo, hi],
                "population": len(band),
                "population_empty_answers": len(empty),
                "selected": [
                    {
                        "id": item["id"],
                        "depth": item["depth"],
                        "answer_count": len(item["answer_nodes"]),
                        "prompt_chars": len(item["messages"][0]["content"]),
                    }
                    for item in picked
                ],
            }
        )
    return selected, strata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help=f"Path to {DATASET_FILE}")
    parser.add_argument("destination", type=Path, help="Output data directory")
    args = parser.parse_args()
    source = args.source
    if file_sha256(source) != DATASET_SHA256:
        raise ValueError(f"Publisher checksum mismatch for {source}")
    items, strata = select(candidates(source))
    lines = [json.dumps(item, ensure_ascii=False, separators=(",", ":")) for item in items]
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    manifest = {
        "dataset": "openai/graphwalks",
        "dataset_file": DATASET_FILE,
        "dataset_revision": DATASET_REVISION,
        "dataset_sha256": DATASET_SHA256,
        "subset_sha256": hashlib.sha256(payload).hexdigest(),
        "sample_seed": SEED,
        "strata": strata,
        "item_ids": [item["id"] for item in items],
    }
    args.destination.mkdir(parents=True, exist_ok=True)
    (args.destination / "bfs_256k_12.jsonl").write_bytes(payload)
    (args.destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
