# SPDX-License-Identifier: Apache-2.0
"""Deterministic public ARC evaluation samples. Fetch once, then prepare and score offline.

Only item["messages"] goes to the model. Other fields include grading data.
The two attempts belong to each test input, all in one text response.
"""

import hashlib
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

_ARC_MANIFEST = Path(__file__).with_name("arc_manifest.json")
_ARC_SUITES = {"arc_agi_1": ("fchollet/ARC-AGI", 400), "arc_agi_2": ("arcprize/ARC-AGI-2", 120)}
_ARC_KEYS = ("attempt_1", "attempt_2")


def _arc_sha(data):
    return hashlib.sha256(data).hexdigest()


def _arc_rank(stem):
    return _arc_sha(stem.encode("ascii")), stem


def _arc_unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Repeated JSON key")
    return result


def _arc_manifest():
    manifest = json.loads(_ARC_MANIFEST.read_text(encoding="utf-8"), object_pairs_hook=_arc_unique_keys)
    if manifest.keys() != _ARC_SUITES.keys():
        raise ValueError("Expected both ARC suites")
    for suite, (repository, count) in _ARC_SUITES.items():
        source = manifest[suite]
        tasks = source["tasks"]
        if (
            source["repository"] != repository
            or source["n_evaluation"] != count
            or not re.fullmatch("[a-f0-9]{40}", source["commit"])
            or len(tasks) != 24
            or any(not re.fullmatch("[a-f0-9]{8}", stem) for stem in tasks)
            or any(not re.fullmatch("[a-f0-9]{64}", digest) for digest in tasks.values())
        ):
            raise ValueError(f"Invalid manifest for {suite}")
    return manifest


def _arc_verify(data, source, stem):
    if _arc_sha(data) != source["tasks"][stem]:
        raise ValueError(f"ARC task digest mismatch for {stem}")


def _arc_selected(archive, source):
    """Recompute the sample from the complete set of evaluation stems in a pinned archive."""
    commit = source["commit"]
    if archive.comment != commit.encode("ascii"):
        raise ValueError("ARC archive revision mismatch")
    prefix = f"{source['repository'].split('/')[1]}-{commit}/data/evaluation/"
    ids = sorted(
        name[len(prefix) : -5] for name in archive.namelist() if name.startswith(prefix) and name.endswith(".json")
    )
    fingerprint = _arc_sha(("\n".join(ids) + "\n").encode("ascii"))
    if len(ids) != source["n_evaluation"] or fingerprint != source["evaluation_ids_sha256"]:
        raise ValueError("ARC evaluation population mismatch")
    selected = sorted(ids, key=_arc_rank)[:24]
    if set(selected) != source["tasks"].keys():
        raise ValueError("ARC sample differs from the pinned hash ranking")
    for stem in selected:
        data = archive.read(f"{prefix}{stem}.json")
        _arc_verify(data, source, stem)
        yield stem, data


def arc_fetch(root: Path) -> None:
    """Optional explicit download. Write only verified JSON from pinned public GitHub revisions."""
    manifest = _arc_manifest()
    for suite in _ARC_SUITES:
        source = manifest[suite]
        url = f"https://codeload.github.com/{source['repository']}/zip/{source['commit']}"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            tasks = list(_arc_selected(archive, source))
        directory = root / suite
        directory.mkdir(parents=True, exist_ok=True)
        for stem, data in tasks:
            path = directory / f"{stem}.json"
            if path.exists():
                _arc_verify(path.read_bytes(), source, stem)
            else:
                with path.open("xb") as out:
                    out.write(data)


def _arc_grid(rows):
    return (
        isinstance(rows, list)
        and 1 <= len(rows) <= 30
        and all(isinstance(row, str) and re.fullmatch("[0-9]{1,30}", row) for row in rows)
        and len({len(row) for row in rows}) == 1
    )


def _arc_rows(grid):
    if any(type(cell) is not int or not 0 <= cell <= 9 for row in grid for cell in row):
        raise ValueError("Invalid ARC color")
    rows = ["".join(map(str, row)) for row in grid]
    if not _arc_grid(rows):
        raise ValueError("Invalid ARC dimensions")
    return rows


def _arc_prompt(train, inputs):
    parts = [
        "Infer the single transformation that maps each example input grid to its output. "
        "Apply it to every test input. Each character 0–9 is a color and each line is a row. "
        "Infer the output size as well as its colors. Grids range from 1 by 1 to 30 by 30. "
        "Solve using the text alone, without tools.",
    ]
    for number, (x, y) in enumerate(train, 1):
        parts.append("\n".join([f"Example {number} input", *x, "Output", *y]))
    for number, rows in enumerate(inputs, 1):
        parts.append("\n".join([f"Test {number} input", *rows]))
    parts.append(
        f"Return only a JSON array of length {len(inputs)}. Include one object per test input in order. "
        'Each object must have exactly two keys, "attempt_1" and "attempt_2". '
        "Each attempt is a complete output grid as an array of equal-length digit strings, one per row. "
        "Preserve leading zeros. Give your two best guesses for each test. You may repeat a guess. "
        "For every test at least one guess must match exactly.\n"
        'For example, one object could be {"attempt_1":["01","23"],"attempt_2":["10","32"]}. '
        "Enclose the objects in a JSON array even for one test input."
    )
    return "\n\n".join(parts)


def _arc_item(suite, stem, data, source):
    _arc_verify(data, source, stem)
    task = json.loads(data, object_pairs_hook=_arc_unique_keys)
    train = [(_arc_rows(pair["input"]), _arc_rows(pair["output"])) for pair in task["train"]]
    inputs = [_arc_rows(pair["input"]) for pair in task["test"]]
    if not train or not inputs:
        raise ValueError(f"Empty ARC task {stem}")
    return {
        "id": stem,
        "suite": suite,
        "messages": [{"role": "user", "content": _arc_prompt(train, inputs)}],
        "answers": [_arc_rows(pair["output"]) for pair in task["test"]],
        "commit": source["commit"],
        "sha256": source["tasks"][stem],
    }


def prepare(root: Path) -> list[dict]:
    """Read a local data directory containing arc_agi_1 and arc_agi_2. No network access."""
    manifest = _arc_manifest()
    result = []
    for suite in _ARC_SUITES:
        source = manifest[suite]
        for stem in sorted(source["tasks"], key=_arc_rank):
            data = (root / suite / f"{stem}.json").read_bytes()
            result.append(_arc_item(suite, stem, data, source))
    return result


def score(item: dict, content: str) -> float:
    """Require two well-formed grids and at least one exact match for every test input."""
    if not isinstance(content, str):
        return 0.0
    response = content.strip()
    fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", response, re.IGNORECASE | re.DOTALL)
    try:
        attempts = json.loads(fence[1] if fence else response, object_pairs_hook=_arc_unique_keys)
    except (ValueError, RecursionError):
        return 0.0
    gold = item["answers"]
    if not gold or not isinstance(attempts, list) or len(attempts) != len(gold):
        return 0.0
    for pair, target in zip(attempts, gold):
        if not isinstance(pair, dict) or pair.keys() != set(_ARC_KEYS):
            return 0.0
        if not all(_arc_grid(grid) for grid in pair.values()) or target not in pair.values():
            return 0.0
    return 1.0
