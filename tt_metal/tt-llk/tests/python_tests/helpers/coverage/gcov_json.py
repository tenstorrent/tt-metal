# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Read gcov's per-function view, retaining raw names and branch identities."""

import functools
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable


def observation_key(record: dict) -> tuple:
    """Keep different build axes and instrumentation layouts separate."""
    return (
        record["arch"],
        record["trisc"],
        json.dumps(record.get("build_axes", {}), sort_keys=True),
        record["source"],
        record["symbol"],
        record["graph"],
        record.get("definition") or "",
    )


def read_gcov(gcov: str, notes: Path) -> dict:
    result = subprocess.run(
        [
            gcov,
            "--json-format",
            "--stdout",
            "--branch-probabilities",
            "--branch-counts",
            str(notes.resolve()),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    document = json.loads(result.stdout)
    if str(document.get("format_version")) not in {"1", "2"}:
        raise ValueError(
            f"Unsupported gcov JSON version: {document.get('format_version')}"
        )
    return document


def template_arguments(demangled: str) -> list[str]:
    """Top-level template argument groups of a demangled name, class arguments first: `A<1>::f<(E)0, true>(int)`."""
    arguments, depth, start = [], 0, None
    for index, char in enumerate(demangled):
        if char == "(" and depth == 0:
            break
        if char == "<":
            if depth == 0:
                start = index + 1
            depth += 1
        elif char == ">":
            depth -= 1
            if depth == 0 and start is not None:
                arguments.extend(_split_arguments(demangled[start:index]))
                start = None
    return arguments


def _split_arguments(text: str) -> list[str]:
    parts, depth, current = [], 0, ""
    for char in text:
        if char in "<(":
            depth += 1
        elif char in ">)":
            depth -= 1
        if char == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += char
    return [part for part in [*parts, current.strip()] if part]


_DEFINITION_INDEXES = {}


def definition_index(scan: dict) -> dict:
    """AST definitions by (absolute header, line) for joining gcov functions without a per-variant scan."""
    definitions = scan.get("definitions", [])
    # Every run of a variant passes the same shared scan document; the list is kept alive here so its id stays unique.
    cached = _DEFINITION_INDEXES.get(id(definitions))
    if cached is not None and cached[0] is definitions:
        return cached[1]
    index = {}
    for definition in definitions:
        for line in {definition["line"], definition["start_line"]}:
            index.setdefault((definition["header"], line), definition)
    _DEFINITION_INDEXES[id(definitions)] = (definitions, index)
    return index


@functools.lru_cache(maxsize=None)
def read_source(path: Path) -> tuple[list[str], str | None]:
    """Lines and digest of a source file, read once per run instead of once per gcov function list."""
    try:
        text = path.read_text()
    except (OSError, UnicodeError):
        return [], None
    return text.splitlines(), hashlib.sha256(text.encode()).hexdigest()


def function_records(document: dict, instances: dict, definitions: dict = None):
    """One record per gcov function that the AST scan identified, by symbol or by header and line."""
    for source in document["files"]:
        source_lines = None
        source_digest = None
        source_path = (
            Path(document.get("current_working_directory", ".")) / source["file"]
        ).resolve()
        lines_by_function = {}
        for line in source["lines"]:
            lines_by_function.setdefault(line.get("function_name"), []).append(line)
        for function in source["functions"]:
            instance = instances.get(function["name"])
            definition = (definitions or {}).get(
                (str(source_path), function["start_line"])
            )
            if instance is None and definition is not None:
                instance = {
                    "definition": definition["key"],
                    "function": definition["function"],
                    "arguments": template_arguments(function.get("demangled_name", "")),
                }
            if instance is None:
                continue
            if source_lines is None:
                source_lines, source_digest = read_source(source_path)
            lines = [dict(line) for line in lines_by_function.get(function["name"], [])]
            for line in lines:
                number = line["line_number"]
                if 0 < number <= len(source_lines):
                    line["source_text"] = source_lines[number - 1]
            # This distinguishes incompatible instrumentation, NOT semantic equivalence.
            topology = [
                [
                    line["line_number"],
                    [
                        [
                            branch.get("source_block_id"),
                            branch.get("destination_block_id"),
                            branch.get("fallthrough"),
                            branch.get("throw"),
                        ]
                        for branch in line.get("branches", [])
                    ],
                ]
                for line in lines
            ]
            graph = hashlib.sha256(
                json.dumps([function["blocks"], topology], sort_keys=True).encode()
            ).hexdigest()
            yield {
                "symbol": function["name"],
                "signature": function.get("demangled_name", function["name"]),
                "function": instance["function"],
                "arguments": instance["arguments"],
                "definition": instance["definition"],
                "source": source["file"],
                "source_digest": source_digest,
                "blocks": function["blocks"],
                "blocks_executed": function["blocks_executed"],
                "execution_count": function["execution_count"],
                "graph": graph,
                "lines": lines,
            }


def initial_document(gcov: str, notes: Path) -> dict:
    """Read build-only evidence without accidentally consuming leftover counters."""
    with tempfile.TemporaryDirectory(prefix="llk-gcno-") as directory:
        copied = Path(directory) / notes.name
        shutil.copyfile(notes, copied)
        return read_gcov(gcov, copied)


def collect_variant(
    gcov: str,
    variant: Path,
    arch: str,
    scan: Callable[[Path], dict],
    initial: bool = False,
) -> list[dict]:
    records = []
    notes_files = sorted((variant / "elf").glob("*.gcno"))
    if not notes_files:
        raise ValueError(f"No gcno files in {variant / 'elf'}")
    for notes in notes_files:
        match = re.match(r"(unpack|math|pack|sfpu)(?:[.-]|$)", notes.name)
        if match is None:
            raise ValueError(f"Cannot identify TRISC for {notes}")
        metadata = notes.parent / f"{match.group(1)}.coverage.json"
        context = json.loads(metadata.read_text()) if metadata.exists() else {}
        if context.get("arch", arch) != arch:
            raise ValueError(
                f"Architecture mismatch in {metadata}: expected {arch}, found {context['arch']}"
            )
        if arch == "quasar" and not context:
            raise ValueError(
                f"Missing Quasar build axes: {metadata}; rebuild with coverage"
            )
        document = initial_document(gcov, notes) if initial else read_gcov(gcov, notes)
        library = scan(metadata) if metadata.exists() else {}
        instances = library.get("instances", {}) if library.get("complete") else {}
        index = definition_index(library) if library.get("complete") else {}
        for record in function_records(document, instances, index):
            record.update(
                arch=arch,
                trisc=match.group(1),
                test=variant.parent.name,
                variant=variant.name,
                object=notes.name,
                build_axes=context.get("build_axes", {}),
                measurement=(
                    "build_only"
                    if initial or not notes.with_suffix(".gcda").exists()
                    else "runtime"
                ),
            )
            records.append(record)
    return records
