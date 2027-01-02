# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Import C++ graph capture reports into ttnn-visualizer SQLite database.

This module completely decouples graph capture (C++) from visualization (SQLite).
No database operations happen during model execution - everything is offline.

Workflow:
    1. C++ captures graph to JSON: ttnn::graph::end_graph_capture_to_file("report.json")
    2. Optional sidecars: ``*.python_io.json`` lives next to the report (written by ``end_graph_capture_to_file``).
       ``*.tensor_lifetime.json`` (producer / last-use / deallocate ops + optional source locations for
       #27868-style analysis) is written into the output directory by ``import_report`` (only when non-empty).
       Tables ``tensor_consumers`` / ``tensor_producers`` mirror ``input_tensors`` / ``output_tensors``
       as tensor-centric consumer and producer lists.
       Source file/line columns require Python stack traces in the capture; ``ttnn.graph.begin_graph_capture``
       enables those for the outermost session (see :mod:`ttnn.graph`).
    3. Later, import to SQLite: python -m ttnn.graph_report report.json ./visualizer_db/
    4. Open ttnn-visualizer pointing to ./visualizer_db/

This replaces the invasive approach where decorators.py inserted into SQLite during execution.

Note: Comparison mode (golden tensor validation) is Python-specific and is
captured in a sidecar JSON file. The importer consumes that sidecar offline and
populates the visualizer comparison tables.
"""

import contextlib
import errno
import fcntl
import hashlib
import json
import math
import os
import re
import secrets
import socket
import sqlite3
import stat
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Generator, NamedTuple, Optional, Union
from urllib.parse import urlparse, urlunparse

from loguru import logger

# Support both `import ttnn.graph_report` (package) and standalone
# `import graph_report` from tests that put ttnn/ttnn on sys.path to skip
# loading the C++-backed ttnn/__init__.py. Branch on __package__ so real
# import failures inside stack_trace_source surface instead of being masked.
if __package__:
    from .stack_trace_source import (
        CREATE_INDEX_STACK_TRACES_SOURCE_FILE_SQL,
        CREATE_SOURCE_FILES_TABLE_SQL,
        CREATE_STACK_TRACES_TABLE_WITH_SOURCE_SQL,
        get_source_file_id,
        normalize_source_path_from_stack_trace,
        read_source_file,
    )
else:
    from stack_trace_source import (
        CREATE_INDEX_STACK_TRACES_SOURCE_FILE_SQL,
        CREATE_SOURCE_FILES_TABLE_SQL,
        CREATE_STACK_TRACES_TABLE_WITH_SOURCE_SQL,
        get_source_file_id,
        normalize_source_path_from_stack_trace,
        read_source_file,
    )

SUPPORTED_REPORT_VERSION = 1


def run_pytest_graph_report_fixture(request) -> Generator[None, None, None]:
    """Pytest fixture for automatic graph capture and report generation.

    This fixture is used to automatically generate the graph report when the
    `enable_graph_report` or `enable_comparison_mode` configuration options are set.

    This function defines the body of the pytest fixture, but it is not a pytest fixture
    itself. To be used, it must be returned from a pytest fixture definition that is decorated
    with `@pytest.fixture`.
    """
    import ttnn

    if getattr(ttnn.CONFIG, "report_name", None) is not None:
        yield from _run_pytest_graph_report_fixture(request)
        return

    # A report was asked for but not named, so name it after the test. It has to happen here: this fixture is
    # autouse from the root conftest, so it runs before any deeper conftest (tests/ttnn) could set report_name.
    with ttnn.manage_config("report_name", derive_report_name(request.node.nodeid)):
        yield from _run_pytest_graph_report_fixture(request)


# ttnn::Config::get_report_path_impl keeps only the first 64 characters of report_name (then sanitizes them and
# appends "_<mon><dd>_<HHMM>"), so a derived name must fit in that budget with its unique part intact.
_REPORT_NAME_MAX_LENGTH = 64
_REPORT_NAME_HASH_LENGTH = 8


def derive_report_name(nodeid: str) -> str:
    """Name a report after the pytest test it is generated for.

    The name is ``<file stem>_<test name>_<hash>``, where the hash is over the full node id so parametrized
    cases and tests that share a long common prefix get distinct report directories. It is deterministic: every
    rank of a multi-process run derives the same name, and there is no timestamp to straddle a minute boundary
    (the C++ side stamps the report path with the minute itself).
    """
    file_part, _, test_name = nodeid.partition("::")
    test_name = test_name.rsplit("::", 1)[-1]
    stem = Path(file_part).stem
    prefix = f"{stem}_{test_name}" if test_name else stem
    prefix = prefix[: _REPORT_NAME_MAX_LENGTH - _REPORT_NAME_HASH_LENGTH - 1]
    digest = hashlib.sha1(nodeid.encode()).hexdigest()[:_REPORT_NAME_HASH_LENGTH]
    return f"{prefix}_{digest}"


def _run_pytest_graph_report_fixture(request) -> Generator[None, None, None]:
    import ttnn

    if ttnn.graph.is_graph_capture_active():
        yield
        return

    enable_graph_report = getattr(ttnn.CONFIG, "enable_graph_report", False)
    enable_comparison_mode = getattr(ttnn.CONFIG, "enable_comparison_mode", False)
    report_path = Path(ttnn.CONFIG.report_path)
    enable_detailed_buffer_report = getattr(ttnn.CONFIG, "enable_detailed_buffer_report", False)

    # Ensure we are torn down before device fixtures: request whichever device
    # the test uses so pytest tears us down first, then the device.
    if "mesh_device" in request.fixturenames:
        request.getfixturevalue("mesh_device")
    if "device" in request.fixturenames:
        request.getfixturevalue("device")

    if enable_graph_report:
        if enable_detailed_buffer_report:
            ttnn.graph.enable_detailed_buffer_tracing()
        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)

    try:
        yield
    finally:
        # Looked up at teardown: a test that opens its own device can initialize the distributed context.
        distributed = ttnn.distributed_context_is_initialized()
        if distributed:
            rank = int(ttnn.distributed_context_get_rank())
            world_size = int(ttnn.distributed_context_get_size())
        else:
            rank, world_size = 0, 1
        # graph_capture.json / config.json for a single process, graph_capture_<r>_of_<N>.json and so on for each rank.
        rank_suffix = _rank_file_suffix(rank, world_size) if world_size > 1 else ""
        report_path.mkdir(parents=True, exist_ok=True)
        try:
            if enable_graph_report:
                if not ttnn.graph.is_graph_capture_active():
                    logger.warning("Graph capture was already stopped (device may have been closed); skipping report.")
                else:
                    ttnn.graph.end_graph_capture_to_file(str(report_path / f"graph_capture{rank_suffix}.json"))
                    if distributed:
                        ttnn.distributed_context_barrier()
                    try:
                        if rank == 0:
                            import_report(report_path, report_path)
                            (report_path / "graph_capture.json").unlink(missing_ok=True)
                            for p in sorted(report_path.glob("graph_capture_*_of_*.json")):
                                p.unlink(missing_ok=True)
                    finally:
                        # Release the other ranks even if rank 0's import raised, or they wait here forever.
                        if distributed:
                            ttnn.distributed_context_barrier()
            elif enable_comparison_mode and world_size > 1:
                # Each rank writes its records to its own file and rank 0 merges them, rather than every rank writing
                # comparison_records.json and opening db.sqlite at once. Collective: every rank takes part in the
                # allgather and the barrier, with or without records of its own, and even when its write fails.
                write_error = None
                written = None
                try:
                    written = ttnn.graph.flush_comparison_records_to_db(report_path, rank=rank, world_size=world_size)
                except BaseException as e:  # Even KeyboardInterrupt: skipping the allgather would hang the others.
                    write_error = e
                # Also the barrier that puts every rank's file in place before rank 0 reads it. Rank 0 reads only the
                # files ranks say they wrote, by name: a listing of a directory shared by several hosts can be stale.
                wrote_by_rank = ttnn.distributed_context_allgather_int(0 if written is None else 1)
                try:
                    if rank == 0:
                        try:
                            # Even without records of its own: other ranks may have written theirs.
                            import_rank_comparison_records(
                                report_path, world_size, ranks=[r for r, w in enumerate(wrote_by_rank) if w]
                            )
                        except Exception as merge_error:
                            if write_error is not None:
                                raise merge_error from write_error
                            raise
                finally:
                    # Release the other ranks even if rank 0's merge raised, or they wait here forever.
                    ttnn.distributed_context_barrier()
                if write_error is not None:
                    raise write_error
            elif enable_comparison_mode:
                ttnn.graph.flush_comparison_records_to_db(report_path, rank=rank, world_size=world_size)
        finally:
            # Also when rank 0's import raised: tracing left on would leak into later tests, and the config is still
            # worth having next to the captures a failed import leaves in place.
            if enable_graph_report and enable_detailed_buffer_report:
                ttnn.graph.disable_detailed_buffer_tracing()
            ttnn.save_config_to_json_file(report_path / f"config{rank_suffix}.json")


def sanitize_git_remote_url(url: str) -> str:
    """Return a remote URL safe to persist in shared artifacts (no credentials or query parts).

    Strips userinfo and query/fragment for ``http``, ``https``, ``ssh``, and ``git`` URLs. For
    SCP-style remotes (``git@host:path``), drops the ``user@`` prefix so tokens cannot appear
    there. Unrecognized forms are returned unchanged.
    """
    s = (url or "").strip()
    if not s:
        return ""
    # SCP-style: no scheme, exactly one '@' before the path delimiter ':' (e.g. git@host:repo).
    if "://" not in s and s.count("@") == 1 and ":" in s.split("@", 1)[1]:
        _user, hostpath = s.split("@", 1)
        return hostpath
    parsed = urlparse(s)
    if parsed.scheme not in ("http", "https", "ssh", "git"):
        return s
    host = parsed.hostname
    if host is None:
        netloc = parsed.netloc
        if "@" in netloc:
            netloc = netloc.rsplit("@", 1)[-1]
        return urlunparse((parsed.scheme, netloc, parsed.path, "", "", ""))
    try:
        port = parsed.port
    except ValueError:
        # Non-numeric port token (e.g. ssh://git@github.com:org/repo.git); strip userinfo
        # from the raw netloc without relying on .port.
        netloc = parsed.netloc
        if "@" in netloc:
            netloc = netloc.rsplit("@", 1)[-1]
        return urlunparse((parsed.scheme, netloc, parsed.path, "", "", ""))
    if ":" in host and not host.startswith("["):
        host_bracketed = f"[{host}]"
    else:
        host_bracketed = host
    netloc = f"{host_bracketed}:{port}" if port is not None else host_bracketed
    return urlunparse((parsed.scheme, netloc, parsed.path, "", "", ""))


def get_tt_metal_git_report_metadata() -> dict[str, str]:
    """Return ``git_url`` and ``git_sha`` for the tt-metal tree that contains this module.

    Values are empty strings when git is unavailable (e.g. unpacked release). Used to populate
    ``report_metadata`` in the visualizer database. ``git_url`` is sanitized so embedded
    credentials are not stored.
    """
    root = Path(__file__).resolve().parents[2]
    out: dict[str, str] = {"git_url": "", "git_sha": ""}
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode == 0:
            out["git_sha"] = proc.stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.warning(f"Unable to determine git SHA for report metadata; leaving empty. Reason: {e}")
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode == 0:
            out["git_url"] = sanitize_git_remote_url(proc.stdout.strip())
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.warning(f"Unable to determine git remote URL for report metadata; leaving empty. Reason: {e}")
    return out


# String so we can follow semver-like bumps (was int on an older branch).
# Bump when the visualizer schema changes. Each import writes a fresh DB, so there is no migration path to maintain.
# Indexes alone don't bump it: they change no table or column a reader sees, only how fast it reads them.
# 3.1 — buffer_chunks (#46376) plus rank on buffer_chunks for multi-host merges.
# 3.2 - git hash and remote URL in report_metadata (#43830)
# 3.3 - rank on local/global_tensor_comparison_records (#45448)
# 3.4 - storage_type on tensors; buffer_type is NULL for host tensors instead of 0 (DRAM)
# 3.5 - sub-device topology and operation/program execution placement: sub_device_managers, sub_devices, operation_executions, execution_sub_devices
# 3.6 - rank_metadata: every rank's capture metadata; report_metadata holds the lowest rank's instead of the last file's (#66704)
DATABASE_SCHEMA_VERSION = "3.6"
PYTHON_IO_SIDECAR_SUFFIX = ".python_io.json"
COMPARISON_RECORDS_SIDECAR_SUFFIX = ".comparison_records.json"
COMPARISON_RECORDS_FALLBACK_NAME = "comparison_records.json"
# Written by import_report into the output directory, which the graph report fixture also imports from.
TENSOR_LIFETIME_SIDECAR_SUFFIX = ".tensor_lifetime.json"

# Second and later JSON files for the same rank get operation ids shifted by this stride
# so they do not collide (each capture must have fewer than this many ops).
_OPERATION_ID_STRIDE_PER_RANK_FILE = 10000

# operation_executions.execution_id is operation_id * this stride + a per-operation index, so ids
# stay unique wherever operation_id is. Bounds an operation to this many program executions, i.e.
# this many devices in one rank's local mesh.
_EXECUTION_ID_STRIDE_PER_OPERATION = 1024


def _report_rank(report, path: Path) -> int:
    """Distributed rank from ``metadata.rank`` (same as C++ ``GraphProcessor::get_report()``)."""
    if not isinstance(report, dict):
        raise ValueError(f"Graph report must be a JSON object: {path}")
    meta = report.get("metadata")
    if not isinstance(meta, dict):
        raise ValueError(f"Graph report missing metadata object: {path}")
    r = meta.get("rank")
    if r is None:
        raise ValueError(f"Graph report metadata missing required field rank: {path}")
    rank = int(r)
    if rank < 0:
        # It would sort ahead of rank 0 everywhere ranks are ordered, e.g. as the rank report_metadata is taken from.
        raise ValueError(f"Graph report metadata has negative rank {rank}: {path}")
    return rank


class _ReportFile(NamedTuple):
    """A capture file to import. ``rank`` and ``world_size`` come from a ``graph_capture_<r>_of_<N>.json`` name
    (``rank`` is the 0-based distributed rank, one less than ``<r>``); both are None for any other name."""

    path: Path
    rank: Optional[int] = None
    world_size: Optional[int] = None


def _rank_file_suffix(rank: int, world_size: int) -> str:
    """``_<r>_of_<N>``, numbering the 0-based distributed ``rank`` from 1, as every per-rank report file name does."""
    return f"_{rank + 1}_of_{world_size}"


# Comparison-only mode on a multi-rank run: each rank's records, which rank 0 merges into db.sqlite.
_RANK_COMPARISON_RECORDS_NAME_RE = re.compile(r"^comparison_records_(\d+)_of_(\d+)\.json$")


def rank_comparison_records_name(rank: int, world_size: int) -> str:
    """File a rank writes its comparison records to in comparison-only mode on a multi-rank run; ``rank`` is 0-based."""
    return f"comparison_records{_rank_file_suffix(rank, world_size)}.json"


# report_metadata key naming the run that wrote a comparison-only database (see write_comparison_records).
_COMPARISON_RUN_ID_METADATA_KEY = "comparison_run_id"
_comparison_run_id_by_pid: dict[int, str] = {}


def comparison_run_id() -> str:
    """This process's run id, ``<host>-<pid>-<random>``, which ``write_comparison_records`` tags its database with.

    Made once per process (and again in a forked child, whose pid differs). On a multi-rank run only rank 0 writes the
    database, so its id stands for the whole run and the ranks don't need to agree on one."""
    pid = os.getpid()
    if pid not in _comparison_run_id_by_pid:
        _comparison_run_id_by_pid[pid] = f"{socket.gethostname()}-{pid}-{secrets.token_hex(4)}"
    return _comparison_run_id_by_pid[pid]


def _comparison_run_id_of(db_path: Path) -> Optional[str]:
    """The run id the database at ``db_path`` was tagged with; None when there is none, or it can't be read."""
    try:
        conn = sqlite3.connect(f"{db_path.absolute().as_uri()}?mode=ro", uri=True)
        try:
            row = conn.execute(
                "SELECT value FROM report_metadata WHERE key = ?", (_COMPARISON_RUN_ID_METADATA_KEY,)
            ).fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return None
    return row[0] if row else None


def _add_comparison_records(
    conn: sqlite3.Connection, records_by_rank: list[tuple[int, dict]], extra_metadata: dict[str, str]
) -> None:
    cursor = conn.cursor()
    create_database_schema(cursor)
    save_database_schema_version(cursor)
    cursor.executemany("INSERT OR REPLACE INTO report_metadata (key, value) VALUES (?, ?)", extra_metadata.items())
    for rank, records in records_by_rank:
        import_tensor_comparison_records(cursor, records, rank=rank)
    conn.commit()


def write_comparison_records(db_path: Union[str, Path], records_by_rank: list[tuple[int, dict]]) -> None:
    """Write comparison-mode records into the database at ``db_path``, all of them or none.

    ``records_by_rank`` is a list of ``(rank, records)``, each ``records`` as ``ttnn.graph`` keeps them. Both
    ``ttnn.graph.flush_comparison_records_to_db`` on a single process and ``import_rank_comparison_records`` on a
    multi-rank run write through this.

    The database is tagged with the id of the run that wrote it (``comparison_run_id``). A database this run wrote is
    added to: tests that share a report_name flush into one directory, and each one's records must stay. Any other
    database at ``db_path`` (an earlier run's, one with no tag, or one that can't be read) is replaced by a new one,
    built under an importing name and moved into place, as ``import_report`` does. Report directory names only go down
    to the minute, so a rerun can land in the same directory; its tensor ids start over, and adding them to the earlier
    run's rows failed on the UNIQUE constraint (tenstorrent/ttnn-visualizer#2287).
    """
    db_path = Path(db_path)
    run_id = comparison_run_id()
    with _directory_lock(db_path.parent):
        if db_path.is_file() and _comparison_run_id_of(db_path) == run_id:
            conn = sqlite3.connect(db_path)
            try:
                _add_comparison_records(conn, records_by_rank, {})
            finally:
                conn.close()
            return
        replaced = db_path.exists()

    _remove_orphaned_importing_files(db_path.parent)
    # yaml_dir is the database's own directory, so publishing also removes YAMLs a replaced graph report recorded.
    staged = _StagedImport(db_path, db_path.parent)
    try:
        conn = _connect_without_sqlite_locking(staged.importing_db_path)
        try:
            _add_comparison_records(
                conn,
                records_by_rank,
                {_COMPARISON_RUN_ID_METADATA_KEY: run_id, _YAML_FILES_METADATA_KEY: json.dumps([])},
            )
        finally:
            conn.close()
        staged.publish()
    finally:
        staged.close()
    if replaced:
        logger.warning(f"Replaced {db_path}, written by an earlier run, with this run's comparison records")


def import_rank_comparison_records(
    report_dir: Union[str, Path],
    world_size: int,
    ranks: Optional[list[int]] = None,
    db_name: str = "db.sqlite",
) -> Path:
    """Merge the ranks' comparison-only records (``comparison_records_<r>_of_<world_size>.json``) into ``db_name``.

    In comparison-only mode on a multi-rank run each rank writes its records to its own file, since the ranks would
    otherwise all write the same database at once; rank 0 merges them here, tagging each rank's rows with its rank.
    Like ``ttnn.graph.flush_comparison_records_to_db`` on a single process, it adds to a database this run wrote and
    replaces one an earlier run wrote (see ``write_comparison_records``), and writes none when there is nothing to add.

    ``ranks`` are the 0-based ranks that wrote a file, and each must be there. Without it, every rank of ``world_size``
    whose file exists is merged. Files are opened by name rather than found by listing the directory: on a filesystem
    shared by several hosts, such as NFS, a listing can be cached and miss a file another host has just written.

    A file that is missing or can't be read is skipped and removed, the other ranks' records are still merged, and
    ``ValueError`` names the skipped files afterwards; their records are lost. The files merged are removed, so the
    next flush into the same directory (as when tests share a report_name) starts without them. When writing the
    database fails (locked, full disk, a row it already holds), nothing is added and the files are kept, since they are
    then the only copy of the records: the error is logged with their names and raised. A kept file is read again only
    by a call without ``ranks``; the next flush of that rank replaces it.
    """
    report_dir = Path(report_dir)
    db_path = report_dir / db_name
    expected = ranks is not None
    paths = {
        rank: report_dir / rank_comparison_records_name(rank, world_size)
        for rank in (ranks if expected else range(world_size))
    }
    records_by_rank = []
    skipped = []
    for rank, path in sorted(paths.items()):
        try:
            with open(path, "r") as f:
                records_by_rank.append((rank, json.load(f)))
        except FileNotFoundError:
            if expected:
                skipped.append(f"{path.name} (missing)")
        except (OSError, ValueError) as e:
            skipped.append(f"{path.name} ({e})")
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
    if records_by_rank:
        try:
            write_comparison_records(db_path, records_by_rank)
        except Exception:
            kept = ", ".join(paths[rank].name for rank, _ in records_by_rank)
            logger.error(f"Merging comparison records into {db_path} failed; their files are kept: {kept}")
            raise
        for rank, _ in records_by_rank:
            with contextlib.suppress(OSError):
                paths[rank].unlink(missing_ok=True)
    if skipped:
        raise ValueError(
            f"Comparison records of {len(skipped)} rank(s) were not merged into {db_path}: {', '.join(skipped)}"
        )
    return db_path


def _rank_capture_name(rank: int, world_size: int) -> str:
    """File name the pytest fixture writes for 0-based distributed ``rank`` of ``world_size`` ranks."""
    return f"graph_capture{_rank_file_suffix(rank, world_size)}.json"


# Matches main capture names, in any case and with zero padding so that duplicates of one rank are caught, but not
# their sidecars (graph_capture_1_of_2.python_io.json).
_RANK_CAPTURE_NAME_RE = re.compile(r"^graph_capture_(\d+)_of_(\d+)\.json$", re.IGNORECASE)


def _parse_report_file(path: Path) -> _ReportFile:
    m = _RANK_CAPTURE_NAME_RE.match(path.name)
    if m is None:
        return _ReportFile(path)
    return _ReportFile(path, int(m.group(1)) - 1, int(m.group(2)))


def _discover_report_json_files(report_path: Path) -> list[_ReportFile]:
    """
    List graph capture JSON files to import.

    Prefer ``graph_capture_<rank>_of_<world>.json`` (multi-host). The loose glob
    ``graph_capture_*_of_*.json`` also matches sidecars like
    ``graph_capture_1_of_2.python_io.json`` (a list, not a report dict), so we
    keep only names that match the main capture file pattern. Those captures must
    come from a single run and cover every rank (see ``_check_rank_captures_complete``).

    Otherwise all ``*.json`` except ``config.json`` and sidecar files (``_is_sidecar_path``).
    """
    if report_path.is_file():
        return [_parse_report_file(report_path)]
    rank_captures = [
        rf for rf in map(_parse_report_file, report_path.glob("graph_capture_*_of_*.json")) if rf.rank is not None
    ]
    if rank_captures:
        _check_rank_captures_complete(report_path, rank_captures)
        return sorted(rank_captures, key=lambda rf: rf.rank)
    return [
        _ReportFile(p)
        for p in sorted(report_path.glob("*.json"))
        if p.name != "config.json" and not _is_sidecar_path(p)
    ]


# Files named in an import error before it falls back to a count, so a bogus world size can't build a huge message.
_MAX_MISSING_CAPTURES_LISTED = 8


def _check_rank_captures_complete(report_path: Path, rank_captures: list[_ReportFile]) -> None:
    """Raise unless the ``graph_capture_<r>_of_<N>.json`` captures hold every rank of one run exactly once.

    Rank 0 merges whatever capture files it can see in its own report directory, so a rank whose file landed
    elsewhere (a host-local report directory, or a timestamped directory name that differs between hosts)
    would otherwise just be missing from the DB with no error. Leftover or copied files would be merged in
    just as silently, so ranks outside the run and ranks named twice are rejected too.
    """
    world_sizes = sorted({rf.world_size for rf in rank_captures})
    if len(world_sizes) > 1:
        raise ValueError(
            f"Graph capture files in {report_path} come from runs with different world sizes {world_sizes}; "
            "remove the stale graph_capture_*_of_*.json files before importing"
        )
    world_size = world_sizes[0]
    out_of_range = sorted(rf.path.name for rf in rank_captures if not 0 <= rf.rank < world_size)
    if out_of_range:
        raise ValueError(
            f"Graph capture files in {report_path} name ranks outside 1..{world_size}: {', '.join(out_of_range)}"
        )
    paths_by_rank = defaultdict(list)
    for rf in rank_captures:
        paths_by_rank[rf.rank].append(rf.path.name)
    repeated = [sorted(names) for _, names in sorted(paths_by_rank.items()) if len(names) > 1]
    if repeated:
        raise ValueError(
            f"Graph capture files in {report_path} name the same rank more than once: "
            + "; ".join(" and ".join(names) for names in repeated)
        )
    num_missing = world_size - len(paths_by_rank)
    if num_missing:
        missing = (rank for rank in range(world_size) if rank not in paths_by_rank)
        missing_names = [
            _rank_capture_name(rank, world_size) for _, rank in zip(range(_MAX_MISSING_CAPTURES_LISTED), missing)
        ]
        if num_missing > len(missing_names):
            missing_names.append(f"and {num_missing - len(missing_names)} more")
        raise ValueError(
            f"Graph capture files for {num_missing} of {world_size} ranks are missing from {report_path}: "
            f"{', '.join(missing_names)}. Every rank must write to the same report directory (a filesystem shared "
            "by all hosts, and the same report_path on every rank)"
        )


_IMPORTING_INFIX = ".importing-"
_SQLITE_SIDECAR_SUFFIXES = ("-journal", "-wal", "-shm")
# What _importing_name builds, plus a SQLite sidecar suffix for a database's journal.
_IMPORTING_FILE_RE = re.compile(
    r"^(?P<importing>\..+"
    + re.escape(_IMPORTING_INFIX)
    + r"(?P<host>.+)-(?P<pid>\d+)-[0-9a-f]+)(?:"
    + "|".join(map(re.escape, _SQLITE_SIDECAR_SUFFIXES))
    + r")?$"
)


def _importing_name(path: Path, host: str, pid: int, token: str) -> Path:
    """The importing file for ``path``, ``.<name>.importing-<host>-<pid>-<token>`` beside it: hidden, with the host and
    pid that let a later import tell whether the process writing it is still alive."""
    return path.with_name(f".{path.name}{_IMPORTING_INFIX}{host}-{pid}-{token}")


# (key in a capture, file stem) of the YAMLs written beside the database, one per rank of a multi-rank run.
_YAMLS_BESIDE_DATABASE = (
    ("cluster_descriptor", "cluster_descriptor"),
    ("mesh_coordinate_mapping", "physical_chip_mesh_coordinate_mapping"),
)
_YAML_BESIDE_DATABASE_RE = re.compile(
    r"^(?:" + "|".join(re.escape(stem) for _, stem in _YAMLS_BESIDE_DATABASE) + r")(?:_\d+_of_\d+)?\.yaml$"
)
# report_metadata key holding the names of the YAMLs an import published beside its database, as a JSON list. The next
# import into the directory removes the ones it doesn't write again, and never a YAML no import recorded.
_YAML_FILES_METADATA_KEY = "yaml_files"


# What flock raises on a filesystem that doesn't support it: some NFS mounts (ENOLCK) and Lustre mounted without
# -o flock (ENOSYS), both common for a report directory shared by the hosts of a multi-host run.
_FLOCK_UNSUPPORTED_ERRNOS = frozenset({errno.ENOLCK, errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOTSUP})


def _flock(fd: int, operation: int) -> bool:
    """``fcntl.flock(fd, operation)``; False, with no lock taken, where the filesystem doesn't support it."""
    try:
        fcntl.flock(fd, operation)
    except OSError as e:
        if e.errno in _FLOCK_UNSUPPORTED_ERRNOS:
            return False
        raise
    return True


class _ImportingFile(NamedTuple):
    """A file an import creates under an importing name, and the descriptor it holds open (and locked) on it."""

    path: Path
    fd: int


def _take_group_and_mode(fd: int, target: os.stat_result) -> None:
    """Give the file open at ``fd`` the group and permission bits of ``target``, keeping read and write for its owner.

    Where the group can't be taken (this user isn't in it), the group and other bits are cleared instead: the same bits
    under this user's group could let a different set of users read the file.
    """
    mode = (target.st_mode & 0o777) | stat.S_IRUSR | stat.S_IWUSR
    if os.fstat(fd).st_gid != target.st_gid:
        try:
            os.fchown(fd, -1, target.st_gid)
        except OSError:
            mode &= ~(stat.S_IRWXG | stat.S_IRWXO)
    os.fchmod(fd, mode)


def _create_importing_file(path: Path) -> _ImportingFile:
    """Create an empty hidden sibling of ``path`` that an import writes first and moves onto ``path`` once it succeeds.

    The descriptor holds an exclusive ``flock`` on it, which the caller releases once the file is published or removed;
    while it is held, ``_remove_orphaned_importing_files`` leaves the file alone. Where the filesystem doesn't support
    ``flock``, the descriptor holds no lock and the file is protected by its pid alone.

    Created exclusively, so a file or link already at that name is never followed, and with a random part, so
    overlapping imports into the same directory don't share one. When it replaces a file, it is created readable by its
    owner only and then given that file's group and permission bits (see ``_take_group_and_mode``), so it is never
    readable by anyone who can't read the file it replaces. Its owner is this user, whoever owned that file.
    """
    try:
        target = path.stat()
    except FileNotFoundError:
        target = None
    while True:
        candidate = _importing_name(path, socket.gethostname(), os.getpid(), secrets.token_hex(4))
        try:
            fd = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666 if target is None else 0o600)
        except FileExistsError:
            continue
        try:
            _flock(fd, fcntl.LOCK_EX)
            # Another import took it for an orphan and removed it before the lock was taken.
            removed = os.fstat(fd).st_nlink == 0
            if not removed and target is not None:
                _take_group_and_mode(fd, target)
        except BaseException:
            os.close(fd)
            candidate.unlink(missing_ok=True)
            raise
        if removed:
            os.close(fd)
            continue
        return _ImportingFile(candidate, fd)


def _write_through(fd: int, text: str) -> None:
    """Write ``text`` to the file open at ``fd``, leaving ``fd`` (and the lock on it) open."""
    with os.fdopen(os.dup(fd), "w", encoding="utf-8") as f:
        f.write(text)


def _connect_without_sqlite_locking(path: Path) -> sqlite3.Connection:
    """Open the importing database at ``path`` with SQLite's ``unix-none`` VFS, which takes no file locks.

    Only this connection ever opens the file. On macOS, SQLite's own locks conflict with the ``flock`` the import holds
    on it, and every write fails with ``database is locked``.
    """
    try:
        return sqlite3.connect(f"{path.absolute().as_uri()}?vfs=unix-none", uri=True)
    except sqlite3.OperationalError:  # A SQLite built without that VFS.
        return sqlite3.connect(path)


def _pid_is_alive(pid: int) -> bool:
    """Whether a process with ``pid`` exists in this process's PID namespace; a pid no process can have is not alive."""
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError, ValueError):
        return False
    except PermissionError:  # Alive, but owned by another user.
        return True
    return True


def _remove_orphaned_importing_files(directory: Path) -> None:
    """Remove importing files that an import on this host left in ``directory`` when its process was killed (SIGKILL,
    OOM, a CI timeout) before its clean-up ran; each would otherwise stay hidden at the size of a database.

    Files of live processes, and of other hosts sharing the directory, are left alone. So is a file whose ``flock`` is
    still held (for a SQLite journal, the database's): a process in another PID namespace on the same host, such as
    another container sharing the host's network and this directory, can be alive although its pid isn't here. Where
    the filesystem doesn't support ``flock``, the dead pid is all there is to go by; if that removes a live import's
    file, that import fails when it publishes, and publishes nothing. The clean-up is best effort: a file it can't lock
    or remove is left, and the import goes ahead.
    """
    host = socket.gethostname()
    for path in list(directory.glob(f".*{_IMPORTING_INFIX}*")):
        match = _IMPORTING_FILE_RE.match(path.name)
        if match is None or match["host"] != host or _pid_is_alive(int(match["pid"])):
            continue
        try:
            fd = os.open(path.with_name(match["importing"]), os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:  # A journal whose database is gone.
            path.unlink(missing_ok=True)
            continue
        except OSError:  # A link, or a file this user can't open: not this importer's to remove.
            continue
        try:
            _flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            path.unlink(missing_ok=True)
        except OSError:  # BlockingIOError: still locked, so its import is alive.
            continue
        finally:
            os.close(fd)


def _remove_sqlite_sidecars(path: Path) -> None:
    """Remove the journal files SQLite keeps beside the database at ``path``, such as a crashed writer's."""
    for suffix in _SQLITE_SIDECAR_SUFFIXES:
        path.with_name(path.name + suffix).unlink(missing_ok=True)


def _is_still_staged(staged: _ImportingFile) -> bool:
    """Whether ``staged.path`` is still the file this import created and holds open: where ``flock`` is unsupported,
    another import can take it for an orphan and remove it, and a name in a shared directory can be replaced."""
    held = os.fstat(staged.fd)
    try:
        current = os.lstat(staged.path)
    except FileNotFoundError:
        return False
    return (current.st_dev, current.st_ino) == (held.st_dev, held.st_ino)


def _check_still_staged(staged: _ImportingFile) -> None:
    if not _is_still_staged(staged):
        raise RuntimeError(
            f"{staged.path} was removed or replaced during the import, so none of its files were published. Another "
            f"import into {staged.path.parent} may have taken it for an orphan, which happens where the filesystem "
            "doesn't support flock and the two imports run in different PID namespaces on one host"
        )


def _publish_staged_file(staged: _ImportingFile, path: Path) -> None:
    """Move ``staged`` onto ``path``. A link at ``path`` is replaced by the file, not followed."""
    _check_still_staged(staged)
    os.replace(staged.path, path)


@contextlib.contextmanager
def _directory_lock(directory: Path) -> Generator[None, None, None]:
    """Hold an exclusive ``flock`` on ``directory`` itself, so imports into it publish one at a time.

    Best effort: where the directory can't be locked (``flock`` unsupported, or NFS, which only grants exclusive locks
    on files open for writing), this holds no lock.
    """
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        yield
        return
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError:
            pass
        yield
    finally:
        os.close(fd)


def _yamls_published_with(db_path: Path, yaml_dir: Path) -> set[Path]:
    """The YAMLs in ``yaml_dir`` that the import which wrote the database at ``db_path`` recorded publishing beside it.

    None for a database that recorded none (written before imports recorded them, or by
    ``ttnn.graph.flush_comparison_records_to_db``), or that can't be read. Only names an import could have written
    count, so a database can't name other files for removal.
    """
    if not db_path.is_file():
        return set()
    try:
        conn = sqlite3.connect(f"{db_path.absolute().as_uri()}?mode=ro", uri=True)
        try:
            row = conn.execute(
                "SELECT value FROM report_metadata WHERE key = ?", (_YAML_FILES_METADATA_KEY,)
            ).fetchone()
        finally:
            conn.close()
        names = json.loads(row[0]) if row else []
    except (sqlite3.Error, ValueError, TypeError):
        return set()
    if not isinstance(names, list):
        return set()
    return {yaml_dir / name for name in names if isinstance(name, str) and _YAML_BESIDE_DATABASE_RE.match(name)}


class _StagedImport:
    """The files one import writes beside its database, built under importing names and published together.

    ``publish`` moves them into place once the import has succeeded; ``close`` removes whatever is still staged (all
    of it after a failure, the rest if publishing stopped partway) and releases the locks.
    """

    def __init__(self, db_path: Path, yaml_dir: Path):
        self.db_path = db_path
        self.yaml_dir = yaml_dir
        self._created: list[_ImportingFile] = []
        self._db = self._create(db_path)
        self._staged_yamls: dict[Path, _ImportingFile] = {}  # final path -> its importing file

    @property
    def importing_db_path(self) -> Path:
        return self._db.path

    def _create(self, path: Path) -> _ImportingFile:
        staged = _create_importing_file(path)
        self._created.append(staged)
        return staged

    def stage_yaml(self, name: str, text: str) -> bool:
        """Stage ``text`` for ``yaml_dir / name``; the first capture of an import that carries it wins. Returns
        whether this call staged it."""
        path = self.yaml_dir / name
        if path in self._staged_yamls:
            return False
        self._staged_yamls[path] = self._create(path)
        _write_through(self._staged_yamls[path].fd, text)
        return True

    def yaml_names(self) -> list[str]:
        """Names of the staged YAMLs, which the database records (see ``_YAML_FILES_METADATA_KEY``)."""
        return sorted(path.name for path in self._staged_yamls)

    def publish(self) -> None:
        """Move the staged files into place, the database last, then remove the YAMLs the replaced database's import
        recorded that this one didn't write again.

        Imports into one directory publish one at a time where it can be locked (see ``_directory_lock``). Nothing is
        moved if a staged file was removed or replaced. Each move is atomic, but the set isn't: if one fails, the YAMLs
        already moved stay beside the earlier database, which keeps the rest of its YAMLs.
        """
        with _directory_lock(self.yaml_dir):
            for staged in self._created:
                _check_still_staged(staged)
            stale = _yamls_published_with(self.db_path, self.yaml_dir) - self._staged_yamls.keys()
            for path, staged in self._staged_yamls.items():
                _publish_staged_file(staged, path)
            # A journal left beside the old file would otherwise be taken for the new one's.
            _remove_sqlite_sidecars(self.db_path)
            _publish_staged_file(self._db, self.db_path)
            for path in stale:
                path.unlink(missing_ok=True)

    def close(self) -> None:
        try:
            for staged in self._created:
                # Published files have moved, and a name another process took over is not this import's to remove.
                if _is_still_staged(staged):
                    staged.path.unlink()
            _remove_sqlite_sidecars(self._db.path)
        finally:
            for staged in self._created:
                os.close(staged.fd)


# Matches "File \"path\", line N" lines in formatted Python stack traces (see ttnn.graph._capture_python_stack_trace).
_STACK_FILE_LINE_RE = re.compile(r'^\s*File "([^"]+)", line (\d+)', re.MULTILINE)


def _int_param(params, key):
    """Return an int from params[key], or None if missing."""
    v = params.get(key)
    if v is None:
        return None
    return v if isinstance(v, int) else int(v)


class _TensorRow(NamedTuple):
    """One ``tensors`` row, fields in column order."""

    tensor_id: Union[int, str]
    shape: Optional[str]
    dtype: Optional[str]
    layout: Optional[str]
    memory_config: Optional[str]
    device_id: Optional[int]
    address: Optional[int]
    buffer_type: Optional[int]
    rank: int
    storage_type: Optional[str]


_TENSORS_INSERT_SQL = (
    f"INSERT OR IGNORE INTO tensors ({', '.join(_TensorRow._fields)}) "
    f"VALUES ({', '.join('?' * len(_TensorRow._fields))})"
)


def _tensor_row_from_params(tensor_id, params: dict, rank: int) -> _TensorRow:
    """Build a ``tensors`` row from a captured tensor node's params.

    ``buffer_type`` stays None when the capture recorded none: ``0`` is DRAM, so defaulting to it
    mislabels host tensors. Captures predating ``storage_type`` only emitted ``memory_config`` and
    ``address`` for device tensors, so either marks one; their absence cannot mark a host tensor,
    because a deallocated device tensor looked the same.
    """
    dtype = params.get("dtype")
    layout = params.get("layout")
    if dtype and "::" in dtype:
        dtype = dtype.replace("::", ".")
    if layout and "::" in layout:
        layout = layout.replace("::", ".")
    memory_config = params.get("memory_config")
    address = _int_param(params, "address")
    storage_type = params.get("storage_type")
    if storage_type is None and (memory_config is not None or address is not None):
        storage_type = "DEVICE"
    return _TensorRow(
        tensor_id=tensor_id,
        shape=params.get("shape", ""),
        dtype=dtype,
        layout=layout,
        memory_config=memory_config,
        device_id=_int_param(params, "device_id"),
        address=address,
        buffer_type=_int_param(params, "buffer_type"),
        rank=rank,
        storage_type=storage_type,
    )


# Tensors whose buffers are live during an import: (device_id, address) -> [(buffer_type, tensor_id), ...].
_LiveTensors = dict[tuple[Optional[int], int], list[tuple[Optional[int], int]]]


def _add_live_tensor(
    live_tensors: _LiveTensors,
    device_id: Optional[int],
    address: int,
    buffer_type: Optional[int],
    tensor_id: int,
) -> None:
    """Record that ``tensor_id`` now lives at ``address`` on ``device_id``.

    ``live_tensors`` maps (device_id, address) to [(buffer_type, tensor_id), ...], most recent last. DRAM and L1
    addresses overlap, so an address can hold one live tensor per buffer type; ``buffer_type`` is None when the
    capture didn't record it. A tensor seen at a slot another tensor still holds replaces it, as the earlier one's
    buffer must have been freed without the capture seeing it.
    """
    entries = live_tensors.setdefault((device_id, address), [])
    entries[:] = [entry for entry in entries if entry[0] != buffer_type]
    entries.append((buffer_type, tensor_id))


def _take_live_tensor(
    live_tensors: _LiveTensors, device_id: Optional[int], address: int, buffer_type: Optional[int]
) -> Optional[int]:
    """Return the tensor whose buffer at ``address`` on ``device_id`` is being freed, and forget it, or None.

    Each owning buffer records one deallocation, so once freed the tensor can't own a later buffer at that address,
    such as a scratch buffer that no tensor names. Prefers a tensor of the freed buffer's type, then one whose type
    wasn't recorded; a deallocation with no buffer type takes the most recent tensor at the address.
    """
    entries = live_tensors.get((device_id, address))
    if not entries:
        return None
    if buffer_type is None:
        index = len(entries) - 1
    else:
        index = next((i for i, entry in enumerate(entries) if entry[0] == buffer_type), None)
        if index is None:
            index = next((i for i, entry in enumerate(entries) if entry[0] is None), None)
        if index is None:
            return None
    tensor_id = entries.pop(index)[1]
    if not entries:
        del live_tensors[(device_id, address)]
    return tensor_id


def _tid_int(tid):
    """Coerce a tensor ID (possibly a string) to int."""
    return int(tid) if isinstance(tid, str) else tid


def _in_flight_operation_frame(function_stack: list, error_operation: str):
    """Return the reported stack frame that should own a leftover JSON error node.

    Matches ``error_operation`` against the innermost frame of that name, then walks
    out to the enclosing non-nested operation (the row the Visualizer lists). Returns
    ``None`` when nothing on the stack matches, so the caller can keep a standalone row.
    """
    if not error_operation:
        return None
    match_index = None
    for i in range(len(function_stack) - 1, -1, -1):
        if function_stack[i].get("name") == error_operation:
            match_index = i
            break
    if match_index is None:
        return None
    for i in range(match_index, -1, -1):
        if not function_stack[i].get("nested"):
            return function_stack[i]
    return None


def _without_capture_boundaries(nodes: list) -> list:
    """Drop report-level capture_start/capture_end so the per-op wrapper can add exactly one pair."""
    return [node for node in nodes if node.get("node_type") not in ("capture_start", "capture_end")]


def _tensor_ids_from_function_start_inputs(graph: list, node_counters) -> list:
    """Resolve a function_start's C++ ``input_tensors`` (graph node counters) to tensor_ids.

    python_io is absent in older reports and C++-initiated captures; the start node still
    lists those counters, which is what the Visualizer uses to join the op to its tensors.
    """
    tensor_ids = []
    for node_counter in node_counters:
        if node_counter < len(graph):
            tensor_node = graph[node_counter]
            if tensor_node.get("node_type") == "tensor":
                tid = tensor_node.get("params", {}).get("tensor_id", "")
                if tid:
                    tensor_ids.append(int(tid))
    return tensor_ids


def _build_operation_subgraph(nodes: list) -> list:
    """Wrap an operation's trace nodes in capture_start/capture_end and renumber them."""
    capture_start = {
        "arguments": [],
        "connections": [1],
        "counter": 0,
        "input_tensors": [],
        "node_type": "capture_start",
        "params": {},
        "stacking_level": 0,
    }
    capture_end = {
        "arguments": [],
        "connections": [],
        "counter": 0,
        "input_tensors": [],
        "node_type": "capture_end",
        "params": {},
        "stacking_level": 0,
    }
    raw_subgraph = [capture_start] + nodes + [capture_end]
    old_to_new = {node.get("counter", 0): idx for idx, node in enumerate(raw_subgraph)}
    subgraph = []
    for idx, node in enumerate(raw_subgraph):
        node_copy = dict(node)
        node_copy["counter"] = idx
        if "connections" in node_copy:
            node_copy["connections"] = [old_to_new.get(c, c) for c in node_copy["connections"]]
        if "input_tensors" in node_copy:
            node_copy["input_tensors"] = [old_to_new.get(c, c) for c in node_copy["input_tensors"]]
        subgraph.append(node_copy)
    return subgraph


def _is_tensor_deallocate_operation(name: str) -> bool:
    """Return True if this trace op name corresponds to freeing device storage for a tensor.

    Only the three known op names are matched — no suffix heuristics.  Extend this set
    deliberately if a new dealloc op is ever added:

    - ``"Tensor::deallocate"``  — C++ tracker in tensor.cpp
      (``GraphTracker::instance().track_function_start("Tensor::deallocate")``)
    - ``"ttnn.deallocate"``     — Python-registered op
      (``ttnn.register_python_operation(name="ttnn.deallocate", ...)``)
    - ``"ttnn::deallocate"``    — synthesized by the importer for bare ``buffer_deallocate``
      graph nodes that are not wrapped in a function_start/end pair
    """
    return name in ("ttnn::deallocate", "ttnn.deallocate", "Tensor::deallocate")


def _innermost_stack_frame(trace_text: str | None):
    """Extract (filename, line) from the innermost frame in a formatted Python stack trace.

    ``ttnn.graph._capture_python_stack_trace`` orders frames **innermost first** (closest to
    ``record_python_operation``). Taking the **first** ``File "...", line ...`` line yields the
    callsite nearest each op — using the **last** match incorrectly pinned every tensor to the same
    outer frame (e.g. ``demo.py`` line that launched the model).
    """
    if not trace_text:
        return None, None
    matches = list(_STACK_FILE_LINE_RE.finditer(trace_text))
    if not matches:
        return None, None
    m = matches[0]
    return m.group(1), int(m.group(2))


def compute_tensor_lifetime_records(
    operations_batch: list,
    input_tensors_batch: list,
    output_tensors_batch: list,
    stack_traces_batch: list,
    tensor_ids: set,
) -> list[dict]:
    """
    Derive tensor lifetime metadata for visualizer late-deallocation analysis (see tt-metal#27868).

    Uses imported operation I/O only (same ordering as operations in the trace). For each tensor_id:
    - producer_operation_id: first op that lists the tensor as an output
    - last_use_operation_id: last op that lists the tensor as an input, **excluding**
      tensor-deallocation ops (those only free memory but also reference the tensor as input).
      ``None`` when no computational consumer exists — this lets callers distinguish "produced but
      never used" (potential orphan) from "used exactly once at the producer" (same op id).
    - deallocate_operation_id: first op that looks like tensor deallocate with this tensor as input
    - producer_* / last_use_* source file and line from stack_traces when available (innermost /
      nearest-op frame; see :func:`_innermost_stack_frame`)
    """
    if not tensor_ids:
        return []

    id_to_name = {row[0]: row[1] for row in operations_batch}
    outputs_by_tid = defaultdict(list)
    inputs_by_tid = defaultdict(list)
    dealloc_candidate_ops = defaultdict(list)

    for row in output_tensors_batch:
        op_id, tid = row[0], _tid_int(row[2])
        outputs_by_tid[tid].append(op_id)

    for row in input_tensors_batch:
        op_id, tid = row[0], _tid_int(row[2])
        name = id_to_name.get(op_id, "")
        if _is_tensor_deallocate_operation(name):
            dealloc_candidate_ops[tid].append(op_id)
            continue
        # Last *computational* use excludes free/deallocate ops (they also list the tensor as input).
        inputs_by_tid[tid].append(op_id)

    stack_by_op = {row[0]: row[1] for row in stack_traces_batch}

    records = []
    for tid in sorted(tensor_ids):
        tid_i = _tid_int(tid)
        out_ops = outputs_by_tid.get(tid_i)
        in_ops = inputs_by_tid.get(tid_i)
        producer_op = min(out_ops) if out_ops else None
        # Leave None when no computational consumer exists so callers can distinguish
        # "produced but never used" (orphan candidate) from "used once at the producer op".
        last_use_op = max(in_ops) if in_ops else None
        dealloc_ops = dealloc_candidate_ops.get(tid_i, [])
        dealloc_op = min(dealloc_ops) if dealloc_ops else None

        prod_trace = stack_by_op.get(producer_op) if producer_op is not None else None
        use_trace = stack_by_op.get(last_use_op) if last_use_op is not None else None
        pf, pl = _innermost_stack_frame(prod_trace)
        uf, ul = _innermost_stack_frame(use_trace)

        records.append(
            {
                "tensor_id": tid_i,
                "producer_operation_id": producer_op,
                "last_use_operation_id": last_use_op,
                "deallocate_operation_id": dealloc_op,
                "producer_source_file": pf,
                "producer_source_line": pl,
                "last_use_source_file": uf,
                "last_use_source_line": ul,
            }
        )
    return records


def _prepare_stack_traces_with_source_refs(
    stack_traces_batch: list[tuple[int, str, int]],
) -> tuple[list[tuple[str, str]], list[tuple[int, str, str | None, int]]]:
    """Return deduped (path, contents) rows and per-row (op_id, trace, path_or_none, rank)."""
    source_files_by_path: dict[str, str] = {}
    stack_rows: list[tuple[int, str, str | None, int]] = []

    for operation_id, stack_trace, rank in stack_traces_batch:
        normalized_path = normalize_source_path_from_stack_trace(stack_trace)
        if normalized_path is None:
            stack_rows.append((operation_id, stack_trace, None, rank))
            continue

        if normalized_path not in source_files_by_path:
            file_contents = read_source_file(normalized_path)
            if file_contents is None:
                stack_rows.append((operation_id, stack_trace, None, rank))
                continue
            source_files_by_path[normalized_path] = file_contents

        stack_rows.append((operation_id, stack_trace, normalized_path, rank))

    source_files_batch = list(source_files_by_path.items())
    return source_files_batch, stack_rows


# The lookups ttnn-visualizer makes on every request: without them SQLite builds a temporary index over the whole
# table each time (all of ``buffers`` to find one tensor's size) or scans it (all of ``buffer_chunks`` for one
# operation). Created once every row is in, by ``_create_report_indexes``: building an index over loaded rows costs
# less than updating it on each insert. The database is built offline from the capture, so the model run pays nothing.
# Columns with a handful of distinct values (``device_id``, ``buffer_type``) don't lead an index: no lookup narrows on
# them alone. tenstorrent/ttnn-visualizer#2779.
#
# ``idx_stack_traces_source_file_id`` is not here: ``create_database_schema`` creates it with its table, which holds
# one row per operation, so keeping it up to date on insert costs little, and comparison-only databases
# (``write_comparison_records``) that never reach the end of an import still get it.
_REPORT_INDEXES_SQL = (
    # A tensor's size and an operation's buffers: ``operation_id`` with ``device_id`` and ``address``, the lookup
    # ttnn-visualizer's ``DatabaseQueries.query_tensors`` and ``query_buffers`` make. ``buffer_type``,
    # ``max_size_per_bank`` and ``rank`` are carried so that its whole-table reads
    # (``query_buffer_totals_by_operation``, ``iter_buffer_sizes``, ``iter_l1_extents_by_operation``), which SQLite
    # walks in ``operation_id`` order through this index, never visit the table: without them each row costs a second
    # lookup, and those reads run slower than with no index at all.
    "CREATE INDEX IF NOT EXISTS idx_buffers_operation_device_address "
    "ON buffers (operation_id, device_id, address, buffer_type, max_size_per_bank, rank)",
    # The next allocation at an address after an operation (``query_next_buffer``).
    "CREATE INDEX IF NOT EXISTS idx_buffers_address_operation ON buffers (address, operation_id)",
    # One operation's chunks (``query_buffer_chunks``). ``address`` is left out: it narrows a few thousand rows to a
    # few, and would add a third to the index's size.
    "CREATE INDEX IF NOT EXISTS idx_buffer_chunks_operation ON buffer_chunks (operation_id)",
    # Joins from a tensor to the operations that read and write it, and to its device addresses (``query_tensors``).
    "CREATE INDEX IF NOT EXISTS idx_input_tensors_tensor ON input_tensors (tensor_id)",
    "CREATE INDEX IF NOT EXISTS idx_output_tensors_tensor ON output_tensors (tensor_id)",
    "CREATE INDEX IF NOT EXISTS idx_device_tensors_tensor ON device_tensors (tensor_id)",
)


def _create_report_indexes(cursor: sqlite3.Cursor) -> None:
    """Index the tables ttnn-visualizer reads by key. Call after the rows are inserted; see ``_REPORT_INDEXES_SQL``."""
    for statement in _REPORT_INDEXES_SQL:
        cursor.execute(statement)


def create_database_schema(cursor: sqlite3.Cursor) -> None:
    """Create the full ttnn-visualizer SQLite database schema."""

    # Devices table
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS devices (
            device_id int,
            num_y_cores int,
            num_x_cores int,
            num_y_compute_cores int,
            num_x_compute_cores int,
            worker_l1_size int,
            l1_num_banks int,
            l1_bank_size int,
            address_at_first_l1_bank int,
            address_at_first_l1_cb_buffer int,
            num_banks_per_storage_core int,
            num_compute_cores int,
            num_storage_cores int,
            total_l1_memory int,
            total_l1_for_tensors int,
            total_l1_for_interleaved_buffers int,
            total_l1_for_sharded_buffers int,
            cb_limit int,
            rank int NOT NULL DEFAULT 0
        )
    """
    )

    # Operations table
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS operations (
            operation_id int,
            name text,
            duration float,
            rank int NOT NULL DEFAULT 0,
            UNIQUE(operation_id, rank)
        )
    """
    )

    # Operation arguments
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS operation_arguments (
            operation_id int,
            name text,
            value text,
            rank int NOT NULL DEFAULT 0
        )
    """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS sub_device_managers (
            device_id int,
            sub_device_manager_id int,
            rank int NOT NULL DEFAULT 0,
            UNIQUE(device_id, sub_device_manager_id, rank)
        )
    """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS sub_devices (
            device_id int,
            sub_device_manager_id int,
            sub_device_id int,
            worker_core_ranges text,
            rank int NOT NULL DEFAULT 0,
            UNIQUE(device_id, sub_device_manager_id, sub_device_id, rank)
        )
    """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS operation_executions (
            execution_id int,
            operation_id int,
            device_id int,
            physical_device_id int,
            runtime_id int,
            global_call_count int,
            command_queue_id int,
            rank int NOT NULL DEFAULT 0,
            UNIQUE(execution_id, rank)
        )
    """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS execution_sub_devices (
            execution_id int,
            device_id int,
            sub_device_manager_id int,
            sub_device_id int,
            rank int NOT NULL DEFAULT 0,
            UNIQUE(execution_id, device_id, sub_device_manager_id, sub_device_id, rank)
        )
    """
    )

    # Tensors table
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS tensors (
            tensor_id int,
            shape text,
            dtype text,
            layout text,
            memory_config text,
            device_id int,
            address int,
            buffer_type int,
            rank int NOT NULL DEFAULT 0,
            storage_type text,
            UNIQUE(tensor_id, rank)
        )
    """
    )

    # Device tensors table (for multi-device tensor placement)
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS device_tensors (
            tensor_id int,
            device_id int,
            address int,
            rank int NOT NULL DEFAULT 0
        )
    """
    )

    # Buffers table
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS buffers (
            operation_id int,
            device_id int,
            address int,
            max_size_per_bank int,
            buffer_type int,
            buffer_layout int,
            rank int NOT NULL DEFAULT 0
        )
    """
    )

    # Captured graph (raw JSON)
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS captured_graph (
            operation_id int,
            captured_graph text,
            rank int NOT NULL DEFAULT 0
        )
    """
    )

    # Graph nodes (extracted from captured_graph)
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS nodes (
            operation_id int,
            unique_id int,
            node_operation_id int,
            name text,
            rank int NOT NULL DEFAULT 0
        )
    """
    )

    # Graph edges (extracted from connections in captured_graph)
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS edges (
            operation_id int,
            source_unique_id int,
            sink_unique_id int,
            source_output_index int,
            sink_input_index int,
            key int,
            rank int NOT NULL DEFAULT 0
        )
    """
    )

    # Report metadata
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS report_metadata (
            key text UNIQUE,
            value text
        )
    """
    )

    # Each rank's capture metadata. report_metadata holds the lowest rank's, for readers of a single report.
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS rank_metadata (
            key text NOT NULL,
            value text,
            rank int NOT NULL DEFAULT 0,
            UNIQUE(key, rank)
        )
    """
    )

    # Errors table (populated from C++ error nodes)
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS errors (
            operation_id int,
            operation_name text,
            error_type text,
            error_message text,
            stack_trace text,
            timestamp text,
            rank int NOT NULL DEFAULT 0
        )
    """
    )

    # Source files (deduped); stack_traces optionally reference source_files.id (includes rank)
    cursor.execute(CREATE_SOURCE_FILES_TABLE_SQL)
    cursor.execute(CREATE_STACK_TRACES_TABLE_WITH_SOURCE_SQL)

    # Input/output tensors
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS input_tensors (
            operation_id int,
            input_index int,
            tensor_id int,
            rank int NOT NULL DEFAULT 0
        )
    """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS output_tensors (
            operation_id int,
            output_index int,
            tensor_id int,
            rank int NOT NULL DEFAULT 0
        )
    """
    )

    # Per-tensor lifetime derived during import (producer / last use / deallocate + optional Python locations).
    # Supports TTNN Visualizer late-deallocation analysis (tt-metal#27868).
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS tensor_lifetime (
            tensor_id int,
            producer_operation_id int,
            last_use_operation_id int,
            deallocate_operation_id int,
            producer_source_file text,
            producer_source_line int,
            last_use_source_file text,
            last_use_source_line int,
            rank int NOT NULL DEFAULT 0,
            UNIQUE(tensor_id, rank)
        )
    """
    )

    # Tensor-centric view of consumers: each op that lists the tensor as an input (same data as input_tensors).
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS tensor_consumers (
            tensor_id int,
            operation_id int,
            input_index int,
            rank int NOT NULL DEFAULT 0,
            UNIQUE(tensor_id, operation_id, input_index, rank)
        )
    """
    )

    # Tensor-centric view of producers: each op that lists the tensor as an output (same data as output_tensors).
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS tensor_producers (
            tensor_id int,
            operation_id int,
            output_index int,
            rank int NOT NULL DEFAULT 0,
            UNIQUE(tensor_id, operation_id, output_index, rank)
        )
    """
    )

    # Comparison mode tables (populated from Python runtime sidecar data).
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS local_tensor_comparison_records (
            tensor_id int,
            golden_tensor_id int,
            matches int,
            desired_pcc float,
            actual_pcc float,
            rank int NOT NULL DEFAULT 0,
            UNIQUE(tensor_id, rank)
        )
    """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS global_tensor_comparison_records (
            tensor_id int,
            golden_tensor_id int,
            matches int,
            desired_pcc float,
            actual_pcc float,
            rank int NOT NULL DEFAULT 0,
            UNIQUE(tensor_id, rank)
        )
    """
    )

    # Buffer chunks table (pre-aggregated per (op, device, addr, bank, core)).
    # Replaces the legacy ``buffer_pages`` table: each chunk row collapses
    # the contiguous pages of a single buffer placement on a single core
    # into one record. ttnn-visualizer reads this table directly and falls
    # back to aggregating the legacy ``buffer_pages`` table on the fly when
    # only the old schema is available.
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS buffer_chunks (
            operation_id int,
            device_id int,
            address int,
            bank_id int,
            core_x int,
            core_y int,
            chunk_address int,
            chunk_size int,
            page_size int,
            num_pages int,
            buffer_type int,
            rank int NOT NULL DEFAULT 0
        )
    """
    )
    cursor.execute(CREATE_INDEX_STACK_TRACES_SOURCE_FILE_SQL)


def save_database_schema_version(cursor: sqlite3.Cursor) -> None:
    """Save the database schema version to the database."""
    cursor.execute(
        "INSERT OR REPLACE INTO report_metadata (key, value) VALUES ('schema_version', ?)", (DATABASE_SCHEMA_VERSION,)
    )


def import_devices(cursor: sqlite3.Cursor, devices: list, rank: int = 0) -> set:
    """Import device information using batch insert. Returns set of imported device IDs."""
    if not devices:
        return set()

    batch = []
    imported_ids = set()
    for device in devices:
        device_id = device.get("device_id", 0)
        batch.append(
            (
                device_id,
                device.get("num_y_cores", 0),
                device.get("num_x_cores", 0),
                device.get("num_y_compute_cores", 0),
                device.get("num_x_compute_cores", 0),
                device.get("worker_l1_size", 0),
                device.get("l1_num_banks", 0),
                device.get("l1_bank_size", 0),
                device.get("address_at_first_l1_bank", 0),
                device.get("address_at_first_l1_cb_buffer", 0),
                device.get("num_banks_per_storage_core", 0),
                device.get("num_compute_cores", 0),
                device.get("num_storage_cores", 0),
                device.get("total_l1_memory", 0),
                device.get("total_l1_for_tensors", 0),
                device.get("total_l1_for_interleaved_buffers", 0),
                device.get("total_l1_for_sharded_buffers", 0),
                device.get("cb_limit", 0),
                rank,
            )
        )
        imported_ids.add(device_id)

    cursor.executemany(
        """INSERT OR REPLACE INTO devices VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", batch
    )
    return imported_ids


def _compute_max_size_per_bank(size, page_size, buffer_type, layout, num_cores, dev_info):
    """Compute per-bank buffer allocation from total size and device bank count."""
    if page_size <= 0 or size <= 0:
        return size

    total_pages = size // page_size

    if layout == "INTERLEAVED":
        num_banks = dev_info.get("num_dram_channels", 0) if buffer_type == 0 else dev_info.get("l1_num_banks", 0)
        if num_banks > 0:
            pages_per_bank = math.ceil(total_pages / num_banks)
            return pages_per_bank * page_size
    elif num_cores > 0:
        pages_per_core = math.ceil(total_pages / num_cores)
        return pages_per_core * page_size

    return size


def _aggregate_pages_to_chunks(op_id, pages, rank: int = 0):
    """Collapse per-page rows for a single op_id into per-(addr, bank, core) chunks.

    Mirrors the SQL ``GROUP BY (operation_id, device_id, address, bank_id,
    core_x, core_y, buffer_type)`` used by ttnn-visualizer's legacy fallback,
    so the importer-written ``buffer_chunks`` rows are bit-identical to what
    the visualizer would compute from raw ``buffer_pages`` on the fly.

    ``pages`` is an iterable of 9-tuples in the order produced by
    ``_parse_page``: ``(device_id, address, core_y, core_x, bank_id,
    page_index, page_address, page_size, buffer_type)``.
    """
    # Mutable accumulator per group is a 4-slot list; these constants name the
    # slots so the in-place update block below stays self-describing without
    # paying the per-page allocation cost of a dataclass/namedtuple.
    ACC_START, ACC_END, ACC_PAGE_SIZE, ACC_COUNT = 0, 1, 2, 3

    groups = {}
    for device_id, address, core_y, core_x, bank_id, _page_index, page_address, page_size, buffer_type in pages:
        key = (device_id, address, bank_id, core_x, core_y, buffer_type)
        end = page_address + page_size
        existing = groups.get(key)
        if existing is None:
            groups[key] = [page_address, end, page_size, 1]
        else:
            if page_address < existing[ACC_START]:
                existing[ACC_START] = page_address
            if end > existing[ACC_END]:
                existing[ACC_END] = end
            if page_size > existing[ACC_PAGE_SIZE]:
                existing[ACC_PAGE_SIZE] = page_size
            existing[ACC_COUNT] += 1

    rows = []
    for (device_id, address, bank_id, core_x, core_y, buffer_type), (
        start,
        end,
        max_page_size,
        count,
    ) in groups.items():
        rows.append(
            (
                op_id,
                device_id,
                address,
                bank_id,
                core_x,
                core_y,
                start,
                end - start,
                max_page_size,
                count,
                buffer_type,
                rank,
            )
        )
    return rows


def _validate_graph_integrity(
    operations_batch,
    tensors_batch,
    input_tensors_batch,
    output_tensors_batch,
    operation_arguments_batch,
    device_tensors_batch,
    buffers_batch,
    devices,
) -> list:
    """
    Validate referential integrity of imported graph data.
    Returns a list of warning strings for any violations found.
    """
    warnings = []

    operation_ids = {row[0] for row in operations_batch}
    tensor_ids = {_tid_int(row[0]) for row in tensors_batch}
    device_ids = {dev.get("device_id", 0) for dev in devices} if devices else set()

    # input_tensors.tensor_id must reference a known tensor
    for op_id, idx, tid, _ in input_tensors_batch:
        tid_int = _tid_int(tid)
        if tid_int not in tensor_ids:
            warnings.append(
                f"input_tensors references tensor_id={tid} (operation_id={op_id}, input_index={idx}) "
                f"which does not exist in tensors table. "
                f"This may indicate node counters are being stored instead of real tensor_ids."
            )

    # output_tensors.tensor_id must reference a known tensor
    for op_id, idx, tid, _ in output_tensors_batch:
        tid_int = _tid_int(tid)
        if tid_int not in tensor_ids:
            warnings.append(
                f"output_tensors references tensor_id={tid} (operation_id={op_id}, output_index={idx}) "
                f"which does not exist in tensors table."
            )

    # input/output_tensors.operation_id must reference a known operation
    for op_id, idx, tid, _rk in input_tensors_batch:
        if op_id not in operation_ids:
            warnings.append(f"input_tensors references operation_id={op_id} which does not exist in operations table.")

    for op_id, idx, tid, _rk in output_tensors_batch:
        if op_id not in operation_ids:
            warnings.append(f"output_tensors references operation_id={op_id} which does not exist in operations table.")

    # operation_arguments.operation_id must reference a known operation
    for op_id, name, val, _rk in operation_arguments_batch:
        if op_id not in operation_ids:
            warnings.append(
                f"operation_arguments references operation_id={op_id} which does not exist in operations table."
            )
            break  # one warning is enough for args

    # device_tensors.tensor_id must reference a known tensor
    for tid, dev_id, addr, _rk in device_tensors_batch:
        tid_int = _tid_int(tid)
        if tid_int not in tensor_ids:
            warnings.append(f"device_tensors references tensor_id={tid} which does not exist in tensors table.")

    # buffers.device_id should reference a known device (if device info available)
    if device_ids:
        bad_device_ids = set()
        for row in buffers_batch:
            dev_id = row[1]
            if dev_id not in device_ids:
                bad_device_ids.add(dev_id)
        for dev_id in bad_device_ids:
            warnings.append(
                f"buffers references device_id={dev_id} which does not exist in devices table. "
                f"Known devices: {sorted(device_ids)}"
            )

    return warnings


def import_graph(
    cursor: sqlite3.Cursor,
    graph: list,
    base_operation_id: int = 0,
    devices: list = None,
    python_io: list = None,
    per_operation_buffers: dict = None,
    rank: int = 0,
    record_tensor_lifetime: bool = False,
) -> dict:
    """
    Import graph trace into database using batch inserts for performance.

    Extracts and imports:
    - Operations with durations
    - Tensors
    - Buffers
    - Operation arguments
    - Input/output tensor relationships
    - Graph edges

    Device tensors are deduplicated by address. Host tensors are kept only when
    referenced in input/output relationships. Nested (child) operations are filtered.

    Args:
        devices: Raw device info dicts from the report, used to compute per-bank buffer sizes.
        python_io: Optional list of Python-level I/O records from the decorator.
            Each record has ``name``, ``input_tensor_ids``, and ``output_tensor_ids``.
            When available, these override the heuristic I/O lifting.
        base_operation_id: Added to each per-capture operation index (default 0). Operation rows use
            ``operation_id = base_operation_id + operation_counter`` with ``operation_counter`` starting at 1.
            The importer sets this to 0 for the first JSON file per rank, then
            ``k * _OPERATION_ID_STRIDE_PER_RANK_FILE`` for the k-th additional file with the same rank
            so ids stay unique when merging multiple captures from one rank.
        rank: Distributed / SPMD rank for this capture (disambiguates tensor_id and ops when merging).
        record_tensor_lifetime: When True, compute and insert tensor lifetime metadata
            (producer / last-use / deallocate op IDs and source file/line) into the
            ``tensor_lifetime`` table.  Should be set to True only when the capture was
            made with ``enable_detailed_tensor_report=True`` (i.e. stack traces are
            present).  ``import_report`` derives this automatically from the python_io data.

    Returns dict with stats about what was imported.
    """
    from collections import defaultdict, deque

    # Collect data for batch inserts
    nodes_batch = []
    stack_traces_batch = []
    operations_batch = []
    operation_arguments_batch = []
    sub_device_managers_batch = []
    sub_devices_batch = []
    operation_executions_batch = []
    execution_sub_devices_batch = []
    input_tensors_batch = []
    output_tensors_batch = []
    tensors_batch = []
    device_tensors_batch = []
    buffers_batch = []
    errors_batch = []
    edges_batch = []
    captured_graph_batch = []
    pyid_to_cpp_tensor = {}

    # Build device bank info for per-bank buffer size computation
    device_bank_info = {}
    if devices:
        for dev in devices:
            dev_id = dev.get("device_id", 0)
            device_bank_info[dev_id] = {
                "num_dram_channels": dev.get("num_dram_channels", 0),
                "l1_num_banks": dev.get("l1_num_banks", 0),
            }

    # -------------------------------------------------------------------
    # Build per-name queues from Python I/O records.
    # Each function_start whose name matches consumes the next record.
    # -------------------------------------------------------------------
    python_io_by_name: dict[str, deque] = defaultdict(deque)
    if python_io:
        for rec in python_io:
            python_io_by_name[rec["name"]].append(rec)

    # Track function start nodes to pair with function end
    function_stack = []
    # (name, reason) of the innermost C++ scope that was left by an exception, held until the
    # enclosing reported operation closes so the diagnostic lands on the row users actually see.
    pending_abort = None
    operation_counter = 1
    tensor_ids_seen = set()
    active_buffers = []
    # Tensors whose buffers are live, so a buffer_deallocate is credited to the tensor living at the freed address,
    # not to whichever one first used it. See _take_live_tensor.
    live_tensors: _LiveTensors = {}
    current_op_nodes = []
    op_nesting_depth = 0
    # Counts only non-filtered, non-nested ops so filtered wrappers are transparent
    real_function_depth = 0

    # Map C++ graph node counter -> assigned operation_id (for per-op buffer pages)
    graph_counter_to_op_id = {}

    # Accumulate input/output tensors from nested children to lift to parent.
    nested_input_tensor_ids = []
    nested_output_tensor_ids = []
    nested_output_tensor_nodes = []
    # Track ALL nested outputs at every depth for internal-output filtering.
    # Excludes in-place outputs (where the output is also an input of the same op)
    # so that in-place operations like add_ correctly report their output.
    all_nested_output_ids = set()
    # Same as above but INCLUDING in-place outputs. Used for input filtering
    # to detect workspace tensors reused across calls (e.g., fold allocates
    # buffers that persist and are re-consumed in subsequent calls).
    all_scope_output_ids = set()
    # Track ALL nested inputs at every depth so we can identify intermediate tensors
    all_nested_input_ids = set()
    # Arguments lifted from the first C++ child operation for argument-less Python ops
    first_child_arguments = None
    # Internal C++ wrapper operations to skip (transparent: children still visible).
    _FILTERED_OP_PREFIXES = (
        "ttnn::convert_python_tensor_to_tt_tensor",
        "tt::tt_metal::detail::convert_tt_tensor_to_framework_tensor",
        "Tensor::deallocate",
        "Tensor::to_device",
        "Tensor::reshape",
        "tt::tt_metal::to_dtype",
    )

    # from_torch is only filtered in the leading block (model weight loading).
    # Once any real compute op is seen, subsequent from_torch ops are kept.
    seen_compute_op = False

    # -------------------------------------------------------------------
    # Pre-pass: build lookup tables for tensor nodes.
    # tensor_first_counter: first graph counter where a tensor_id appears
    # tensor_address: address of a tensor_id (for device vs host distinction)
    # -------------------------------------------------------------------
    tensor_first_counter = {}
    tensor_address = {}
    for node in graph:
        if node.get("node_type") == "tensor":
            params = node.get("params", {})
            tid = params.get("tensor_id", "")
            if tid:
                itid = int(tid)
                counter = node.get("counter", 0)
                if itid not in tensor_first_counter:
                    tensor_first_counter[itid] = counter
                addr = params.get("address")
                if addr and itid not in tensor_address:
                    tensor_address[itid] = addr

    # Running set of tensor_ids that have been emitted as outputs of tracked
    # (non-nested) operations.  Used during input lifting to reject "orphaned"
    # device tensors that were produced inside another operation's scope but
    # never surfaced as a formal output.
    emitted_output_tids = set()

    # First pass: collect all data
    for node in graph:
        node_type = node.get("node_type", "")
        counter = node.get("counter", 0)
        params = node.get("params", {})

        # Collect nodes for per-operation captured_graph subgraphs
        if op_nesting_depth > 0:
            current_op_nodes.append(node)

        if node_type == "function_start":
            name = params.get("name", "unknown")
            is_prefix_filtered = name.startswith(_FILTERED_OP_PREFIXES)
            is_leading_from_torch = name == "ttnn.from_torch" and not seen_compute_op
            is_filtered = is_prefix_filtered or is_leading_from_torch
            if not is_filtered and real_function_depth == 0 and name != "ttnn.from_torch":
                seen_compute_op = True
            is_nested = real_function_depth > 0 or is_filtered

            # Consume matching Python I/O record (keep queues in sync for
            # both nested and non-nested ops).
            py_io_record = None
            if name in python_io_by_name and python_io_by_name[name]:
                py_io_record = python_io_by_name[name].popleft()

            function_stack.append(
                {
                    "counter": counter,
                    "name": name,
                    "arguments": node.get("arguments", []),
                    "input_tensors": node.get("input_tensors", []),
                    "nested": is_nested,
                    "python_io": py_io_record,
                }
            )

            if not is_nested:
                real_function_depth += 1
                op_nesting_depth += 1
                pending_abort = None
                current_op_nodes = [node]
                nested_input_tensor_ids = []
                nested_output_tensor_ids = []
                nested_output_tensor_nodes = []
                all_nested_output_ids = set()
                all_scope_output_ids = set()
                all_nested_input_ids = set()
                first_child_arguments = None
                nodes_batch.append((base_operation_id + operation_counter, counter, operation_counter, name, rank))

            else:
                op_nesting_depth += 1

        elif node_type == "function_end":
            name = params.get("name", "unknown")
            # Set by GraphProcessor when it receives GraphFunctionAbort through
            # track_function_end: this scope was left by an exception.
            is_aborted = params.get("aborted") == "true"
            abort_reason = params.get("abort_reason", "")

            start_node = function_stack.pop() if function_stack else None
            if start_node and start_node.get("nested"):
                if is_aborted and pending_abort is None:
                    pending_abort = (name, abort_reason)
                op_nesting_depth -= 1

                # Gather this op's own input tensor IDs so we can detect in-place ops
                # (where the output tensor is the same as an input tensor)
                this_op_input_ids = set()
                for node_counter in start_node.get("input_tensors", []):
                    if node_counter < len(graph):
                        tensor_node = graph[node_counter]
                        if tensor_node.get("node_type") == "tensor":
                            tid = tensor_node.get("params", {}).get("tensor_id", "")
                            if tid:
                                this_op_input_ids.add(int(tid))

                # Track ALL input tensors at every depth for intermediate detection
                all_nested_input_ids.update(this_op_input_ids)

                # Collect output tensors from ALL depths for internal-output filtering.
                connections = node.get("connections", [])
                for conn_id in connections:
                    if conn_id < len(graph):
                        conn_node = graph[conn_id]
                        if conn_node.get("node_type") == "tensor":
                            tid = conn_node.get("params", {}).get("tensor_id", "")
                            if tid:
                                itid = int(tid)
                                all_scope_output_ids.add(itid)
                                # For the output-lifting intermediate filter, skip
                                # in-place outputs (same tensor as input to same op)
                                if itid not in this_op_input_ids:
                                    all_nested_output_ids.add(itid)

                # Lift INPUT tensors from ALL depths (not just direct children).
                # Filters below correctly discard internal intermediates.
                for tid in this_op_input_ids:
                    nested_input_tensor_ids.append(tid)

                # Collect OUTPUT tensor candidates from ALL depths.
                for conn_id in connections:
                    if conn_id < len(graph):
                        conn_node = graph[conn_id]
                        if conn_node.get("node_type") == "tensor":
                            tid = conn_node.get("params", {}).get("tensor_id", "")
                            if tid:
                                nested_output_tensor_ids.append(int(tid))
                                nested_output_tensor_nodes.append(conn_node)

                continue

            real_function_depth -= 1
            op_nesting_depth -= 1

            duration_ns = node.get("duration_ns", 0)
            duration_s = duration_ns / 1e9 if duration_ns else 0

            operation_id = base_operation_id + operation_counter
            operations_batch.append((operation_id, name, duration_s, rank))

            execution_index = 0
            for execution_node in current_op_nodes:
                execution_node_type = execution_node.get("node_type")

                # Sub-device topology is snapshotted per manager by the producer, so it covers
                # sub-devices that never ran an operation. Deriving it from executions would not.
                if execution_node_type == "sub_device_manager":
                    manager_params = execution_node.get("params") or {}
                    device_id = int(manager_params["device_id"])
                    manager_id = int(manager_params["sub_device_manager_id"])
                    sub_device_managers_batch.append((device_id, manager_id, rank))
                    for sub_device in json.loads(manager_params.get("sub_devices") or "[]"):
                        sub_devices_batch.append(
                            (
                                device_id,
                                manager_id,
                                int(sub_device["sub_device_id"]),
                                json.dumps(sub_device.get("worker_core_ranges", [])),
                                rank,
                            )
                        )
                    continue

                if execution_node_type != "program_execution":
                    continue
                execution_params = execution_node.get("params") or {}
                # Derive the id from operation_id, which is already unique across ranks and merged
                # files. Deriving it from the graph node counter instead would collide across files,
                # because node counters routinely exceed _OPERATION_ID_STRIDE_PER_RANK_FILE.
                if execution_index >= _EXECUTION_ID_STRIDE_PER_OPERATION:
                    logger.warning(
                        f"operation_id={operation_id} has more than {_EXECUTION_ID_STRIDE_PER_OPERATION} "
                        f"program executions; dropping the remainder to keep execution_id unique"
                    )
                    break
                execution_id = operation_id * _EXECUTION_ID_STRIDE_PER_OPERATION + execution_index
                execution_index += 1
                device_id = int(execution_params["device_id"])
                physical_device_id = int(execution_params.get("physical_device_id", device_id))
                manager_id = int(execution_params["sub_device_manager_id"])
                # Absent when capture could not place the program on a sub-device. The execution
                # still gets its operation_executions row -- which chip ran the operation is worth
                # reporting on its own -- and only the execution_sub_devices link is omitted, so
                # an unplaced execution reads as unknown rather than as sub-device 0.
                raw_sub_device_id = execution_params.get("sub_device_id")

                operation_executions_batch.append(
                    (
                        execution_id,
                        operation_id,
                        device_id,
                        physical_device_id,
                        int(execution_params["runtime_id"]),
                        int(execution_params["global_call_count"]),
                        int(execution_params["command_queue_id"]),
                        rank,
                    )
                )
                if raw_sub_device_id is not None:
                    execution_sub_devices_batch.append(
                        (execution_id, device_id, manager_id, int(raw_sub_device_id), rank)
                    )

            if start_node:
                graph_counter_to_op_id[start_node["counter"]] = operation_id

            # ----- Python I/O: if available, use directly -----
            py_io = start_node.get("python_io") if start_node else None

            if py_io and py_io.get("error"):
                error = py_io["error"]
                errors_batch.append(
                    (
                        operation_id,
                        name,
                        error.get("type", "exception"),
                        error.get("message", ""),
                        "\n".join(py_io.get("python_stack_trace", [])),
                        "",
                        rank,
                    )
                )
            elif is_aborted or pending_abort:
                # No Python-side record, so this is a C++-initiated capture or an op with no Python
                # wrapper. The abort marker is then the only evidence that the operation failed.
                failing_name, reason = (name, abort_reason) if is_aborted else pending_abort
                errors_batch.append(
                    (
                        operation_id,
                        name,
                        "aborted_operation",
                        reason or f"Operation '{failing_name}' was aborted by an exception",
                        "\n".join(py_io.get("python_stack_trace", [])) if py_io else "",
                        "",
                        rank,
                    )
                )
            elif start_node and start_node.get("deferred_error"):
                deferred = start_node["deferred_error"]
                errors_batch.append(
                    (
                        operation_id,
                        name,
                        deferred.get("type", "exception"),
                        deferred.get("message", ""),
                        "\n".join(py_io.get("python_stack_trace", [])) if py_io else "",
                        "",
                        rank,
                    )
                )
            pending_abort = None

            if py_io and py_io.get("arguments"):
                for key, val in py_io["arguments"].items():
                    operation_arguments_batch.append((operation_id, str(key), str(val), rank))
            elif start_node:
                for idx, arg in enumerate(start_node.get("arguments", [])):
                    operation_arguments_batch.append((operation_id, f"arg_{idx}", str(arg), rank))

            if py_io and py_io.get("python_stack_trace"):
                py_trace = "\n".join(py_io["python_stack_trace"])
                stack_traces_batch.append((operation_id, py_trace, rank))

            if py_io and py_io.get("input_tensor_ids"):
                for idx, tid in enumerate(py_io["input_tensor_ids"]):
                    input_tensors_batch.append((operation_id, idx, int(tid), rank))
            elif start_node:
                direct_inputs = _tensor_ids_from_function_start_inputs(graph, start_node.get("input_tensors", []))

                if direct_inputs:
                    for idx, tid in enumerate(direct_inputs):
                        input_tensors_batch.append((operation_id, idx, tid, rank))
                elif nested_input_tensor_ids:
                    seen = set()
                    lifted_inputs = []
                    for tid in nested_input_tensor_ids:
                        if tid in all_nested_output_ids:
                            continue
                        if tid in seen:
                            continue
                        seen.add(tid)
                        lifted_inputs.append(tid)
                    for idx, tid in enumerate(lifted_inputs):
                        input_tensors_batch.append((operation_id, idx, tid, rank))

            # ----- Outputs -----
            output_tensor_nodes = []
            output_idx = 0

            if py_io and py_io.get("output_tensor_ids"):
                cpp_output_nodes = []
                for conn_id in node.get("connections", []):
                    if conn_id < len(graph):
                        cn = graph[conn_id]
                        if cn.get("node_type") == "tensor":
                            cpp_output_nodes.append(cn)
                if not cpp_output_nodes and nested_output_tensor_nodes:
                    cpp_output_nodes = nested_output_tensor_nodes

                for i, tid in enumerate(py_io["output_tensor_ids"]):
                    output_tensors_batch.append((operation_id, output_idx, int(tid), rank))
                    emitted_output_tids.add(int(tid))
                    output_idx += 1
                    if i < len(cpp_output_nodes):
                        pyid_to_cpp_tensor[int(tid)] = cpp_output_nodes[i]
            else:
                connections = node.get("connections", [])
                for conn_id in connections:
                    if conn_id < len(graph):
                        conn_node = graph[conn_id]
                        if conn_node.get("node_type") == "tensor":
                            tid = conn_node.get("params", {}).get("tensor_id", "")
                            if tid:
                                itid = int(tid)
                                output_tensors_batch.append((operation_id, output_idx, itid, rank))
                                emitted_output_tids.add(itid)
                                output_idx += 1
                                output_tensor_nodes.append(conn_node)

                # If parent had no direct outputs, lift from nested children.
                if output_idx == 0 and nested_output_tensor_ids:
                    intermediate_tids = all_nested_output_ids & all_nested_input_ids
                    seen = set()
                    kept_nodes = []
                    for i, tid in enumerate(nested_output_tensor_ids):
                        if tid in intermediate_tids:
                            continue
                        tensor_node = nested_output_tensor_nodes[i]
                        if tid not in seen:
                            seen.add(tid)
                            output_tensors_batch.append((operation_id, output_idx, tid, rank))
                            emitted_output_tids.add(tid)
                            output_idx += 1
                            kept_nodes.append(tensor_node)
                    output_tensor_nodes = kept_nodes

            # Per-operation captured_graph subgraph
            if py_io and py_io.get("captured_graph"):
                subgraph = py_io["captured_graph"]
            else:
                subgraph = _build_operation_subgraph(current_op_nodes + output_tensor_nodes)

            for snode in subgraph:
                if "counter" in snode:
                    snode["id"] = snode["counter"]
            captured_graph_batch.append((operation_id, json.dumps(subgraph), rank))
            current_op_nodes = []

            # Use real buffer snapshot from get_buffers() when available;
            # fall back to reconstructed active_buffers for older reports.
            start_counter = start_node["counter"] if start_node else None
            real_bufs = (
                per_operation_buffers.get(str(start_counter))
                if per_operation_buffers and start_counter is not None
                else None
            )
            if real_bufs is not None:
                for buf in real_bufs:
                    buffers_batch.append(
                        (
                            operation_id,
                            buf.get("device_id", 0),
                            buf.get("address", 0),
                            buf.get("max_size_per_bank", 0),
                            buf.get("buffer_type", 0),
                            buf.get("buffer_layout", 0),
                            rank,
                        )
                    )
            else:
                for buf in active_buffers:
                    buffers_batch.append((operation_id, *buf, rank))

            operation_counter += 1

        elif node_type == "tensor":
            tensor_id = params.get("tensor_id", "")
            if tensor_id and tensor_id not in tensor_ids_seen:
                tensor_ids_seen.add(tensor_id)
                tensor_row = _tensor_row_from_params(tensor_id, params, rank)
                tensors_batch.append(tensor_row)
                if tensor_row.address is not None:
                    _add_live_tensor(
                        live_tensors,
                        tensor_row.device_id,
                        tensor_row.address,
                        tensor_row.buffer_type,
                        _tid_int(tensor_id),
                    )

                device_tensors_str = params.get("device_tensors")
                if device_tensors_str:
                    device_tensors = json.loads(device_tensors_str)
                    for dt in device_tensors:
                        device_tensors_batch.append(
                            (tensor_id, dt.get("mesh_device_id", dt.get("device_id")), dt.get("address"), rank)
                        )

        elif node_type == "buffer_allocate":
            device_id = _int_param(params, "device_id") or 0
            address = _int_param(params, "address") or 0
            size = _int_param(params, "size") or 0
            page_size = _int_param(params, "page_size") or 0
            num_cores = _int_param(params, "num_cores") or 0
            buffer_type = _int_param(params, "buffer_type") or 0
            layout = params.get("layout", "INTERLEAVED")
            layout_int = {"INTERLEAVED": 0, "HEIGHT_SHARDED": 1, "WIDTH_SHARDED": 2, "BLOCK_SHARDED": 3}.get(layout, 0)

            # Prefer pre-computed value from C++ (uses real allocator bank counts);
            # fall back to Python approximation for older traces without it.
            if "max_size_per_bank" in params:
                max_size_per_bank = int(params["max_size_per_bank"])
            else:
                max_size_per_bank = _compute_max_size_per_bank(
                    size,
                    page_size,
                    buffer_type,
                    layout,
                    num_cores,
                    device_bank_info.get(device_id, {}),
                )
            active_buffers.append((device_id, address, max_size_per_bank, buffer_type, layout_int))

        elif node_type == "buffer_deallocate":
            # Resolve address: prefer direct param, fall back to connected buffer_allocate
            dealloc_address = None
            dealloc_params = params
            if "address" in params:
                dealloc_address = int(params["address"])
            else:
                for conn_id in node.get("connections", []):
                    if conn_id < len(graph) and graph[conn_id].get("node_type") == "buffer_allocate":
                        dealloc_params = graph[conn_id].get("params", {})
                        dealloc_address = int(dealloc_params.get("address", 0))
                        break
            dealloc_device_id = _int_param(dealloc_params, "device_id")
            dealloc_buffer_type = _int_param(dealloc_params, "buffer_type")

            dealloc_tensor_id = None
            if dealloc_address is not None:
                # Only the freed buffer: not a buffer of another type, or on another device, at the same address. A
                # free that doesn't say which device or type matches any.
                active_buffers = [
                    b
                    for b in active_buffers
                    if not (
                        b[1] == dealloc_address
                        and dealloc_device_id in (None, b[0])
                        and dealloc_buffer_type in (None, b[3])
                    )
                ]
                # The tensor that owns the deallocated address
                dealloc_tensor_id = _take_live_tensor(
                    live_tensors, dealloc_device_id, dealloc_address, dealloc_buffer_type
                )

            if not function_stack:
                # Synthesize a deallocate operation if not inside a function_start/end pair
                operation_id = base_operation_id + operation_counter
                op_name = "ttnn::deallocate"
                operations_batch.append((operation_id, op_name, 0, rank))
                nodes_batch.append((base_operation_id + operation_counter, counter, operation_counter, op_name, rank))

                if dealloc_tensor_id is not None:
                    input_tensors_batch.append((operation_id, 0, dealloc_tensor_id, rank))

                for buf in active_buffers:
                    buffers_batch.append((operation_id, *buf, rank))

                node_copy = dict(node)
                node_copy["counter"] = 1
                node_copy["id"] = 1
                if "connections" in node_copy:
                    node_copy["connections"] = [2]
                capture_start = {
                    "arguments": [],
                    "connections": [1],
                    "counter": 0,
                    "id": 0,
                    "input_tensors": [],
                    "node_type": "capture_start",
                    "params": {},
                    "stacking_level": 0,
                }
                capture_end = {
                    "arguments": [],
                    "connections": [],
                    "counter": 2,
                    "id": 2,
                    "input_tensors": [],
                    "node_type": "capture_end",
                    "params": {},
                    "stacking_level": 0,
                }
                dealloc_subgraph = [capture_start, node_copy, capture_end]
                captured_graph_batch.append((operation_id, json.dumps(dealloc_subgraph), rank))

                operation_counter += 1
            else:
                # Inside a function pair (e.g., Python-level ttnn.deallocate) -
                # lift the deallocated tensor as a nested input for the parent
                if dealloc_tensor_id is not None:
                    nested_input_tensor_ids.append(dealloc_tensor_id)

        elif node_type == "error":
            error_type = params.get("error_type", "unknown")
            error_message = params.get("error_message", "")
            error_operation = params.get("error_operation", "")
            owner = _in_flight_operation_frame(function_stack, error_operation)
            if owner is not None:
                # Bind to the in-flight operation so the Visualizer can join on operation_id.
                # Emitted when that start is closed (function_end) or imported as an orphan.
                if "deferred_error" not in owner:
                    owner["deferred_error"] = {"type": error_type, "message": error_message}
            else:
                errors_batch.append((base_operation_id, error_operation, error_type, error_message, "", "", rank))

    # Orphan function_start (started, never ended): record the operation that died, with its error.
    # Deduplicate by (operation_id, rank), never by operation name: a retried ttnn.conv2d is a
    # different row from the earlier failure of the same name.
    already_errored = {(e[0], e[6]) for e in errors_batch}
    for orphan in function_stack:
        if orphan.get("nested"):
            continue

        op_name = orphan.get("name", "unknown")
        py_io = orphan.get("python_io") or {}
        error = py_io.get("error") or {}
        deferred_error = orphan.get("deferred_error") or {}
        operation_id = base_operation_id + operation_counter
        operation_counter += 1
        graph_counter_to_op_id[orphan["counter"]] = operation_id
        operations_batch.append((operation_id, op_name, 0, rank))

        if py_io.get("arguments"):
            for key, val in py_io["arguments"].items():
                operation_arguments_batch.append((operation_id, str(key), str(val), rank))
        else:
            for idx, arg in enumerate(orphan.get("arguments", [])):
                operation_arguments_batch.append((operation_id, f"arg_{idx}", str(arg), rank))

        if py_io.get("input_tensor_ids"):
            for idx, tid in enumerate(py_io["input_tensor_ids"]):
                input_tensors_batch.append((operation_id, idx, int(tid), rank))
        else:
            direct_inputs = _tensor_ids_from_function_start_inputs(graph, orphan.get("input_tensors", []))
            if direct_inputs:
                for idx, tid in enumerate(direct_inputs):
                    input_tensors_batch.append((operation_id, idx, tid, rank))
            elif nested_input_tensor_ids:
                seen = set()
                lifted_inputs = []
                for tid in nested_input_tensor_ids:
                    if tid in all_nested_output_ids:
                        continue
                    if tid in seen:
                        continue
                    seen.add(tid)
                    lifted_inputs.append(tid)
                for idx, tid in enumerate(lifted_inputs):
                    input_tensors_batch.append((operation_id, idx, tid, rank))

        subgraph = py_io.get("captured_graph") or _build_operation_subgraph(
            _without_capture_boundaries(current_op_nodes)
        )
        if subgraph:
            for snode in subgraph:
                if "counter" in snode:
                    snode["id"] = snode["counter"]
            captured_graph_batch.append((operation_id, json.dumps(subgraph), rank))

        stack_trace = "\n".join(py_io.get("python_stack_trace", []))
        if stack_trace:
            stack_traces_batch.append((operation_id, stack_trace, rank))

        if (operation_id, rank) not in already_errored:
            if error:
                error_type = error.get("type", "incomplete_operation")
                error_message = error.get(
                    "message", f"Operation '{op_name}' started but never completed (likely crashed)"
                )
            elif deferred_error:
                error_type = deferred_error.get("type", "incomplete_operation")
                error_message = deferred_error.get(
                    "message", f"Operation '{op_name}' started but never completed (likely crashed)"
                )
            else:
                error_type = "incomplete_operation"
                error_message = f"Operation '{op_name}' started but never completed (likely crashed)"
            errors_batch.append(
                (
                    operation_id,
                    op_name,
                    error_type,
                    error_message,
                    stack_trace,
                    "",
                    rank,
                )
            )

    # Keep host tensors only when referenced in I/O; keep all device tensors as-is.
    referenced_tids = set()
    for _, _, tid, _ in input_tensors_batch:
        referenced_tids.add(_tid_int(tid))
    for _, _, tid, _ in output_tensors_batch:
        referenced_tids.add(_tid_int(tid))

    # A device tensor without a buffer has no device_id either, so storage_type decides; captures
    # predating it fall back to device_id.
    tensors_batch = [
        t
        for t in tensors_batch
        if t.storage_type == "DEVICE" or t.device_id is not None or _tid_int(t.tensor_id) in referenced_tids
    ]

    # Ensure py_io tensor IDs that don't have C++ graph entries get created.
    # When enable_logging=True, Python's set_output_tensor_id_decorator assigns
    # new tensor IDs after C++ records the output.  These Python-level IDs appear
    # in py_io output_tensor_ids but have no C++ tensor node.  Create tensor
    # entries for them by copying from the nearest tensor at the same address.
    existing_tids = {_tid_int(t.tensor_id) for t in tensors_batch}
    io_tids = set()
    for _, _, tid, _ in input_tensors_batch:
        io_tids.add(_tid_int(tid))
    for _, _, tid, _ in output_tensors_batch:
        io_tids.add(_tid_int(tid))
    missing_tids = io_tids - existing_tids
    if missing_tids:
        addr_to_tensor = {}
        for t in tensors_batch:
            if t.address is not None and t.address not in addr_to_tensor:
                addr_to_tensor[t.address] = t
        for mtid in missing_tids:
            addr = tensor_address.get(mtid)
            if addr is not None and addr in addr_to_tensor:
                tensors_batch.append(addr_to_tensor[addr]._replace(tensor_id=mtid, address=addr, rank=rank))
            elif mtid in pyid_to_cpp_tensor:
                tensors_batch.append(_tensor_row_from_params(mtid, pyid_to_cpp_tensor[mtid].get("params", {}), rank))

    kept_tensor_ids = {_tid_int(t.tensor_id) for t in tensors_batch}

    # Deduplicate per operation (same op + same tensor = one entry)
    seen_input = set()
    deduped_inputs = []
    input_idx_counter = {}
    for op_id, idx, tid, rk in input_tensors_batch:
        tid_int = _tid_int(tid)
        if tid_int in kept_tensor_ids:
            key = (op_id, tid_int)
            if key not in seen_input:
                seen_input.add(key)
                new_idx = input_idx_counter.get(op_id, 0)
                input_idx_counter[op_id] = new_idx + 1
                deduped_inputs.append((op_id, new_idx, tid_int, rk))
    input_tensors_batch = deduped_inputs

    seen_output = set()
    deduped_outputs = []
    output_idx_counter = {}
    for op_id, idx, tid, rk in output_tensors_batch:
        tid_int = _tid_int(tid)
        if tid_int in kept_tensor_ids:
            key = (op_id, tid_int)
            if key not in seen_output:
                seen_output.add(key)
                new_idx = output_idx_counter.get(op_id, 0)
                output_idx_counter[op_id] = new_idx + 1
                deduped_outputs.append((op_id, new_idx, tid_int, rk))
    output_tensors_batch = deduped_outputs
    device_tensors_batch = [
        (_tid_int(tid), dev_id, addr, rk)
        for tid, dev_id, addr, rk in device_tensors_batch
        if _tid_int(tid) in kept_tensor_ids
    ]
    seen_dt = set()
    filtered_dt = []
    for dt in device_tensors_batch:
        key = (dt[0], dt[1], dt[2], dt[3])
        if key not in seen_dt:
            seen_dt.add(key)
            filtered_dt.append(dt)
    device_tensors_batch = filtered_dt
    source_files_batch, stack_traces_with_paths = _prepare_stack_traces_with_source_refs(stack_traces_batch)

    # Batch inserts
    if captured_graph_batch:
        cursor.executemany("""INSERT INTO captured_graph VALUES (?, ?, ?)""", captured_graph_batch)
        for op_id, graph_json_str, er in captured_graph_batch:
            subgraph = json.loads(graph_json_str)
            for snode in subgraph:
                source_id = snode.get("counter", 0)
                for conn_idx, target_id in enumerate(snode.get("connections", [])):
                    edges_batch.append((op_id, source_id, target_id, conn_idx, 0, conn_idx, er))
    if nodes_batch:
        cursor.executemany("""INSERT INTO nodes VALUES (?, ?, ?, ?, ?)""", nodes_batch)
    if edges_batch:
        cursor.executemany("""INSERT INTO edges VALUES (?, ?, ?, ?, ?, ?, ?)""", edges_batch)
    path_to_source_id: dict[str, int] = {}
    for path, contents in source_files_batch:
        path_to_source_id[path] = get_source_file_id(cursor, path, contents)
    stack_traces_rows = [
        (op_id, trace, path_to_source_id[path] if path else None, rk)
        for op_id, trace, path, rk in stack_traces_with_paths
    ]
    if stack_traces_rows:
        cursor.executemany("""INSERT INTO stack_traces VALUES (?, ?, ?, ?)""", stack_traces_rows)
    if operations_batch:
        cursor.executemany("""INSERT OR REPLACE INTO operations VALUES (?, ?, ?, ?)""", operations_batch)
    if sub_device_managers_batch:
        cursor.executemany(
            """INSERT OR IGNORE INTO sub_device_managers VALUES (?, ?, ?)""",
            sub_device_managers_batch,
        )
    if sub_devices_batch:
        cursor.executemany(
            """INSERT OR IGNORE INTO sub_devices VALUES (?, ?, ?, ?, ?)""",
            sub_devices_batch,
        )
    if operation_executions_batch:
        cursor.executemany(
            """INSERT OR REPLACE INTO operation_executions VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            operation_executions_batch,
        )
    if execution_sub_devices_batch:
        cursor.executemany(
            """INSERT OR IGNORE INTO execution_sub_devices VALUES (?, ?, ?, ?, ?)""",
            execution_sub_devices_batch,
        )
    if operation_arguments_batch:
        cursor.executemany("""INSERT INTO operation_arguments VALUES (?, ?, ?, ?)""", operation_arguments_batch)
    if input_tensors_batch:
        cursor.executemany("""INSERT INTO input_tensors VALUES (?, ?, ?, ?)""", input_tensors_batch)
        tensor_consumers_batch = [(tid_int, op_id, idx, rk) for op_id, idx, tid_int, rk in input_tensors_batch]
        cursor.executemany(
            """INSERT OR IGNORE INTO tensor_consumers VALUES (?, ?, ?, ?)""",
            tensor_consumers_batch,
        )
    if output_tensors_batch:
        cursor.executemany("""INSERT INTO output_tensors VALUES (?, ?, ?, ?)""", output_tensors_batch)
        tensor_producers_batch = [(tid_int, op_id, idx, rk) for op_id, idx, tid_int, rk in output_tensors_batch]
        cursor.executemany(
            """INSERT OR IGNORE INTO tensor_producers VALUES (?, ?, ?, ?)""",
            tensor_producers_batch,
        )
    if tensors_batch:
        cursor.executemany(_TENSORS_INSERT_SQL, tensors_batch)
    tensor_lifetime_records = []
    if record_tensor_lifetime:
        tensor_lifetime_records = compute_tensor_lifetime_records(
            operations_batch,
            input_tensors_batch,
            output_tensors_batch,
            stack_traces_batch,
            kept_tensor_ids,
        )
        if tensor_lifetime_records:
            for rec in tensor_lifetime_records:
                rec["rank"] = rank
            tl_rows = [
                (
                    r["tensor_id"],
                    r["producer_operation_id"],
                    r["last_use_operation_id"],
                    r["deallocate_operation_id"],
                    r["producer_source_file"],
                    r["producer_source_line"],
                    r["last_use_source_file"],
                    r["last_use_source_line"],
                    r["rank"],
                )
                for r in tensor_lifetime_records
            ]
            cursor.executemany(
                """INSERT OR REPLACE INTO tensor_lifetime VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                tl_rows,
            )
    if device_tensors_batch:
        cursor.executemany("""INSERT INTO device_tensors VALUES (?, ?, ?, ?)""", device_tensors_batch)
    if buffers_batch:
        cursor.executemany("""INSERT INTO buffers VALUES (?, ?, ?, ?, ?, ?, ?)""", buffers_batch)
    if errors_batch:
        cursor.executemany("""INSERT INTO errors VALUES (?, ?, ?, ?, ?, ?, ?)""", errors_batch)

    # Validate referential integrity
    warnings = _validate_graph_integrity(
        operations_batch,
        tensors_batch,
        input_tensors_batch,
        output_tensors_batch,
        operation_arguments_batch,
        device_tensors_batch,
        buffers_batch,
        devices,
    )
    for w in warnings:
        logger.warning(f"[graph import] {w}")

    return {
        "operations": len(operations_batch),
        "operation_executions": len(operation_executions_batch),
        "sub_device_managers": len(set(sub_device_managers_batch)),
        "sub_devices": len(set(sub_devices_batch)),
        "tensors": len(tensors_batch),
        "device_tensors": len(device_tensors_batch),
        "buffers": len(buffers_batch),
        "nodes": len(nodes_batch),
        "edges": len(edges_batch),
        "stack_traces": len(stack_traces_batch),
        "errors": len(errors_batch),
        "warnings": warnings,
        "graph_counter_to_op_id": graph_counter_to_op_id,
        "tensor_lifetime": tensor_lifetime_records,
        "tensor_consumers": len(input_tensors_batch) if input_tensors_batch else 0,
        "tensor_producers": len(output_tensors_batch) if output_tensors_batch else 0,
    }


def _is_sidecar_path(path: Path) -> bool:
    """Whether ``path`` is a file written beside a capture or a database rather than a capture itself."""
    name = path.name
    return (
        name.endswith(PYTHON_IO_SIDECAR_SUFFIX)
        or name.endswith(COMPARISON_RECORDS_SIDECAR_SUFFIX)
        or name.endswith(TENSOR_LIFETIME_SIDECAR_SUFFIX)
        or name == COMPARISON_RECORDS_FALLBACK_NAME
        or _RANK_COMPARISON_RECORDS_NAME_RE.match(name) is not None
    )


def _comparison_record_to_row(record: dict, rank: int = 0) -> tuple:
    return (
        int(record["tensor_id"]),
        int(record["golden_tensor_id"]),
        int(bool(record["matches"])),
        float(record["desired_pcc"]),
        float(record["actual_pcc"]),
        int(record.get("rank", rank)),
    )


def _tensor_record_to_row(tensor: dict, rank: int = 0) -> _TensorRow:
    # Same fields as a captured tensor node, so sidecars predating storage_type get the same inference
    return _tensor_row_from_params(int(tensor["tensor_id"]), tensor, rank)


def import_tensor_comparison_records(cursor: sqlite3.Cursor, comparison_data: dict, rank: int = 0) -> dict:
    """Import comparison-mode sidecar records into the visualizer schema."""
    if not comparison_data:
        return {"local_tensor_comparison_records": 0, "global_tensor_comparison_records": 0, "tensors": 0}

    tensors_batch = [_tensor_record_to_row(tensor, rank) for tensor in comparison_data.get("tensors", [])]
    local_records_batch = [
        _comparison_record_to_row(record, rank) for record in comparison_data.get("local_tensor_comparison_records", [])
    ]
    global_records_batch = [
        _comparison_record_to_row(record, rank)
        for record in comparison_data.get("global_tensor_comparison_records", [])
    ]

    if tensors_batch:
        cursor.executemany(_TENSORS_INSERT_SQL, tensors_batch)
    if local_records_batch:
        cursor.executemany(
            """INSERT INTO local_tensor_comparison_records VALUES (?, ?, ?, ?, ?, ?)""", local_records_batch
        )
    if global_records_batch:
        cursor.executemany(
            """INSERT INTO global_tensor_comparison_records VALUES (?, ?, ?, ?, ?, ?)""", global_records_batch
        )

    return {
        "local_tensor_comparison_records": len(local_records_batch),
        "global_tensor_comparison_records": len(global_records_batch),
        "tensors": len(tensors_batch),
    }


def _load_comparison_records_sidecar(report_file: Path, include_fallback: bool) -> tuple[Optional[dict], bool]:
    """Comparison records for the capture at ``report_file``, and whether they came from the fallback.

    The capture's own ``<capture>.comparison_records.json`` comes first. Otherwise, when ``include_fallback``, the
    ``comparison_records.json`` that ``ttnn.graph.flush_comparison_records_to_db`` leaves in the capture's directory:
    it belongs to the directory rather than to any one capture, so an import reads it at most once.
    """
    own = report_file.with_suffix(COMPARISON_RECORDS_SIDECAR_SUFFIX)
    fallback = report_file.parent / COMPARISON_RECORDS_FALLBACK_NAME
    for sidecar_path, from_fallback in ((own, False), (fallback, True)):
        if from_fallback and not include_fallback:
            break
        if sidecar_path.exists():
            with open(sidecar_path, "r") as f:
                return json.load(f), from_fallback
    return None, False


def import_metadata(cursor: sqlite3.Cursor, metadata: dict, rank: int = 0) -> None:
    """Import one capture's metadata into rank_metadata under ``rank``.

    When several captures share a rank, the last one imported wins for each key it has.
    ``_fill_report_metadata`` copies one rank's into report_metadata once every capture is in.
    """
    if not metadata:
        return
    cursor.executemany(
        """INSERT OR REPLACE INTO rank_metadata (key, value, rank) VALUES (?, ?, ?)""",
        [(key, str(value), rank) for key, value in metadata.items()],
    )


def _fill_report_metadata(cursor: sqlite3.Cursor) -> None:
    """Copy the lowest imported rank's capture metadata (rank 0's in a full multi-rank import) into report_metadata,
    which holds one value per key, then write the schema version, so a capture's own key of that name can't
    replace it. Run after every capture is imported: loose captures arrive in file-name order, not rank order."""
    cursor.execute(
        """INSERT OR REPLACE INTO report_metadata (key, value)
        SELECT key, value FROM rank_metadata WHERE rank = (SELECT MIN(rank) FROM rank_metadata)"""
    )
    save_database_schema_version(cursor)


def extract_total_duration_from_graph(graph: list) -> float:
    """Extract total capture duration in seconds."""
    for node in reversed(graph):
        if node.get("node_type") == "capture_end":
            return node.get("duration_ns", 0) / 1e9
    return 0.0


def extract_operation_durations(graph: list) -> dict:
    """Extract per-operation durations as {name: seconds}."""
    durations = {}
    for node in graph:
        if node.get("node_type") == "function_end":
            name = node.get("params", {}).get("name", "unknown")
            durations[name] = node.get("duration_ns", 0) / 1e9
    return durations


def generate_svg(graph: list, output_path: Union[str, Path]) -> Path:
    """
    Generate SVG visualization from graph data.

    Args:
        graph: Graph data (list of nodes from JSON report)
        output_path: Path for output SVG file

    Returns:
        Path to generated SVG file
    """
    # Import here to avoid circular dependency and allow CLI usage without ttnn
    try:
        import ttnn.graph

        output_path = Path(output_path)
        ttnn.graph.visualize(graph, file_name=output_path)
        return output_path
    except ImportError:
        logger.warning("ttnn.graph not available, skipping SVG generation")
        return None


def import_report(
    report_path: Union[str, Path],
    output_dir: Union[str, Path],
    db_name: str = "db.sqlite",
    generate_svgs: bool = False,
) -> Path:
    """
    Import a C++ graph capture report into ttnn-visualizer SQLite database.

    This is the main entry point for offline import.

    Args:
        report_path: Path to a JSON report file, or a directory whose captures are merged
            (prefers ``graph_capture_*_of_*.json``; otherwise ``*.json`` except ``config.json``).
        output_dir: Directory to create SQLite database in
        db_name: Database filename
        generate_svgs: If True, generate SVG visualizations for each report

    Returns:
        Path to created database

    Raises:
        ValueError: If the ``graph_capture_<r>_of_<N>.json`` captures in a directory don't hold every rank of one
            run exactly once (a rank missing, ranks from runs of different sizes, a rank outside 1..N, or a rank
            named twice), if a capture's metadata rank or world size disagrees with its file name, if one of
            those captures has an unsupported version, or if there is no capture to import (none found, or every
            loose capture skipped for its version). No database is created, and one that was already in
            ``output_dir`` is left as it was, as are the cluster descriptor and mesh mapping YAMLs beside it; the
            message then ends with "``<db_path>`` was not updated". When the error comes after the import has started,
            other files written beside the database for the captures already read (``*.tensor_lifetime.json``, SVGs)
            are kept.

    Each import writes a new database, built beside the target and moved over it only once the import succeeds: a
    finished import holds only these captures, never rows left from an earlier import into the same directory, and a
    failed one leaves whatever file ``output_dir`` already held as it was, whatever its schema, even if it is not a
    SQLite database. Until the move, the earlier database and the new one are both on disk, so a re-import needs room
    for two copies, which matters for large multi-rank captures. Indexing the loaded tables also sorts them in SQLite's
    temporary directory (``SQLITE_TMPDIR``, else ``TMPDIR``, else ``/var/tmp`` or ``/tmp``), up to the size of the
    largest index: 160 MB for one 500 MB DeepSeek report. A small tmpfs there fails the import with "database or disk is
    full"; point ``SQLITE_TMPDIR`` at a disk with room.

    The cluster descriptor and mesh mapping YAMLs are staged and published the same way. The database records which
    YAMLs its import published, and publishing removes the ones the replaced database recorded that this import doesn't
    write again, so the YAMLs beside a database come from the import that wrote it; YAMLs no import recorded (hand-written
    ones, or ones beside a database from before imports recorded them) are left alone. Imports into one directory
    publish one at a time where the filesystem supports ``flock``. The files are moved one at a time, the database
    last, and stale YAMLs are removed only after it: in the unlikely case that a move fails (all of them stay within
    ``output_dir``), the YAMLs already moved stay beside the earlier database, which keeps the rest of its YAMLs.

    Replacing the file also drops rows another writer added to it since the previous import, such as the comparison
    records ``ttnn.graph.flush_comparison_records_to_db`` writes. That function also leaves them in
    ``comparison_records.json`` in its directory, which an import reads once, for its first capture without comparison
    records of its own, whichever run wrote it. On a multi-rank run it keeps no such file: rank 0 merges every rank's
    records into the database and removes their files, so an import into that directory afterwards drops them.

    A replaced file keeps its group (where this user is in it; otherwise its group and other permission bits are
    cleared) and its permission bits, and its temporary copy is no more readable than it at any point; a new one gets
    the umask's. Its owner becomes this user, ACLs are not copied, and a symbolic link at the database's or a YAML's
    path is replaced by the new file rather than followed. The temporary files are removed when the import raises; ones
    left by a process that was killed are removed by the next import into the same directory on the same host.
    """
    report_path = Path(report_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    db_path = output_dir / db_name
    db_existed = db_path.exists()
    try:
        _import_report(report_path, output_dir, db_path, generate_svgs)
    except ValueError as e:
        # Nothing is published before the import has succeeded, so an earlier database is still as it was.
        if not db_existed:
            raise
        raise ValueError(f"{e}. {db_path} was not updated") from e
    return db_path


def _import_report(report_path: Path, output_dir: Path, db_path: Path, generate_svgs: bool) -> None:
    # Before creating anything in output_dir, so a bad set of captures leaves it as it was.
    report_files = _discover_report_json_files(report_path)

    # Create graphs directory if generating SVGs
    graphs_dir = None
    if generate_svgs:
        graphs_dir = output_dir / "graphs"
        graphs_dir.mkdir(parents=True, exist_ok=True)

    for directory in {output_dir, db_path.parent}:
        _remove_orphaned_importing_files(directory)
    # Built under temporary names and moved into place at the end, so a reader never sees a partial database.
    staged = _StagedImport(db_path, output_dir)

    conn = None
    imported = False

    try:
        _prev_trace = sys.gettrace()
        _prev_profile = sys.getprofile()
        sys.settrace(None)
        sys.setprofile(None)

        conn = _connect_without_sqlite_locking(staged.importing_db_path)
        cursor = conn.cursor()

        create_database_schema(cursor)

        total_stats = {
            "files": 0,
            "operations": 0,
            "tensors": 0,
            "buffers": 0,
            "edges": 0,
            "devices": 0,
            "errors": 0,
            "stack_traces": 0,
            "comparison_records": 0,
            "svgs": 0,
            "tensor_lifetime_records": 0,
            "tensor_consumer_rows": 0,
            "tensor_producer_rows": 0,
        }

        git_meta = get_tt_metal_git_report_metadata()

        # First JSON file per rank uses operation ids 1..N; each additional file for the same rank
        # shifts ids by _OPERATION_ID_STRIDE_PER_RANK_FILE so they stay unique in the merged DB.
        import_index_by_rank: dict[int, int] = {}
        # Loose captures skipped for their version, as (name, version or None when missing).
        skipped_for_version: list[tuple[str, object]] = []
        comparison_fallback_read = False

        # Keep the discovery order: a plain sort would put graph_capture_10_of_16 before graph_capture_2_of_16.
        for idx, (rpath, file_rank, file_world_size) in enumerate(report_files):
            stats = {}
            with open(rpath, "r") as f:
                report = json.load(f)

            stats = {}
            rank = _report_rank(report, rpath)

            meta = report.setdefault("metadata", {})
            for key, value in git_meta.items():
                meta.setdefault(key, value)

            version = report.get("version", 0)
            if version != SUPPORTED_REPORT_VERSION:
                if file_rank is not None:
                    # Skipping it would leave that rank out of a merge that _check_rank_captures_complete passed.
                    raise ValueError(f"{rpath} has version {version}, expected {SUPPORTED_REPORT_VERSION}")
                logger.warning(f"{rpath} has version {version}, expected {SUPPORTED_REPORT_VERSION}")
                skipped_for_version.append((rpath.name, report.get("version")))
                continue

            file_index_for_rank = import_index_by_rank.get(rank, 0)
            base_operation_id = file_index_for_rank * _OPERATION_ID_STRIDE_PER_RANK_FILE
            import_index_by_rank[rank] = file_index_for_rank + 1

            report_world_size = int((report.get("metadata") or {}).get("world_size", 1))
            if file_rank is not None and (rank, report_world_size) != (file_rank, file_world_size):
                raise ValueError(
                    f"{rpath} holds the capture of {_rank_capture_name(rank, report_world_size)} according to its "
                    f"metadata (rank {rank} of world size {report_world_size})"
                )

            devices_data = report.get("devices", [])
            # Normalize device IDs to 0-based sequential indices so the visualizer
            # works regardless of the physical chip IDs the C++ trace emits.
            raw_dev_ids = sorted({d.get("device_id", 0) for d in devices_data})
            dev_id_remap = {raw: remap_idx for remap_idx, raw in enumerate(raw_dev_ids)}
            if dev_id_remap:
                for d in devices_data:
                    d["device_id"] = dev_id_remap.get(d.get("device_id", 0), 0)
                for node in report.get("graph", []):
                    p = node.get("params") or {}
                    if "device_id" in p:
                        old = int(p["device_id"]) if isinstance(p["device_id"], str) else p["device_id"]
                        p["device_id"] = dev_id_remap.get(old, old)
                    if "device_tensors" in p:
                        dt_list = json.loads(p["device_tensors"])
                        for dt in dt_list:
                            for _dk in ("device_id", "mesh_device_id"):
                                if _dk in dt:
                                    dt[_dk] = dev_id_remap.get(dt[_dk], dt[_dk])
                        p["device_tensors"] = json.dumps(dt_list)
                for bufs in report.get("per_operation_buffers", {}).values():
                    for buf in bufs:
                        if "device_id" in buf:
                            buf["device_id"] = dev_id_remap.get(buf["device_id"], buf["device_id"])

            if devices_data:
                device_ids = import_devices(cursor, devices_data, rank)
                total_stats["devices"] += len(device_ids)

            if "graph" in report:
                for node in report["graph"]:
                    if "counter" in node:
                        node["id"] = node["counter"]

                python_io = report.get("python_io")
                if python_io is None:
                    sidecar_path = rpath.with_suffix(PYTHON_IO_SIDECAR_SUFFIX)
                    if sidecar_path.exists():
                        with open(sidecar_path, "r") as pio:
                            python_io = json.load(pio)

                # Derive whether tensor lifetime tracking was requested at capture time.
                # When enable_detailed_tensor_report=True, begin_graph_capture records
                # Python stack traces; their presence in python_io is the reliable offline
                # signal that the detailed report was requested.
                has_stack_traces = python_io is not None and any(
                    record.get("python_stack_trace") for record in python_io
                )

                stats = import_graph(
                    cursor,
                    report["graph"],
                    base_operation_id=base_operation_id,
                    devices=devices_data,
                    python_io=python_io,
                    per_operation_buffers=report.get("per_operation_buffers"),
                    rank=rank,
                    record_tensor_lifetime=has_stack_traces,
                )
                total_stats["operations"] += stats["operations"]
                total_stats["tensors"] += stats["tensors"]
                total_stats["device_tensors"] = total_stats.get("device_tensors", 0) + stats.get("device_tensors", 0)
                total_stats["buffers"] += stats["buffers"]
                total_stats["edges"] += stats.get("edges", 0)
                total_stats["errors"] += stats.get("errors", 0)
                total_stats["stack_traces"] += stats.get("stack_traces", 0)
                tl = stats.get("tensor_lifetime") or []
                total_stats["tensor_lifetime_records"] += len(tl)
                total_stats["tensor_consumer_rows"] += stats.get("tensor_consumers", 0)
                total_stats["tensor_producer_rows"] += stats.get("tensor_producers", 0)
                if tl:
                    tl_path = output_dir / (rpath.stem + TENSOR_LIFETIME_SIDECAR_SUFFIX)
                    with open(tl_path, "w") as f:
                        json.dump(tl, f, indent=2)

                # Generate SVG if requested
                if generate_svgs and graphs_dir:
                    svg_path = graphs_dir / f"{rpath.stem}.svg"
                    if generate_svg(report["graph"], svg_path):
                        total_stats["svgs"] += 1

            comparison_data = report.get("comparison_records")
            if comparison_data is None:
                comparison_data, from_fallback = _load_comparison_records_sidecar(
                    rpath, include_fallback=not comparison_fallback_read
                )
                comparison_fallback_read |= from_fallback
            if comparison_data:
                comparison_stats = import_tensor_comparison_records(cursor, comparison_data, rank=rank)
                total_stats["comparison_records"] += (
                    comparison_stats["local_tensor_comparison_records"]
                    + comparison_stats["global_tensor_comparison_records"]
                )
                total_stats["tensors"] += comparison_stats["tensors"]

            if "metadata" in report:
                import_metadata(cursor, report["metadata"], rank)

            # Stage the cluster descriptor and mesh mapping YAMLs; published with the database.
            yaml_suffix = _rank_file_suffix(rank, report_world_size) if report_world_size > 1 else ""
            for report_key, stem in _YAMLS_BESIDE_DATABASE:
                if report.get(report_key) and staged.stage_yaml(f"{stem}{yaml_suffix}.yaml", report[report_key]):
                    total_stats[report_key] = True

            # Import buffer chunks (collapsed per-(op, device, addr, bank, core)).
            # Preferred: buffer_pages_by_address (compact, ~0.5 MB) combined with
            # per_operation_buffers to reconstruct per-operation pages, then
            # aggregate into chunks. Fallback: flat buffer_pages snapshot from
            # end of capture, also aggregated.
            graph_counter_to_op_id = stats.get("graph_counter_to_op_id", {}) if "graph" in report else {}
            bp_by_addr = report.get("buffer_pages_by_address")
            per_op_bufs = report.get("per_operation_buffers")

            if bp_by_addr and per_op_bufs:

                def _parse_page(p):
                    raw_device_id = p.get("device_id", 0)
                    return (
                        dev_id_remap.get(raw_device_id, raw_device_id),
                        p.get("address", 0),
                        p.get("core_y", 0),
                        p.get("core_x", 0),
                        p.get("bank_id", 0),
                        p.get("page_index", 0),
                        p.get("page_address", 0),
                        p.get("page_size", 0),
                        p.get("buffer_type", 0),
                    )

                # Build a timeline of page snapshots per address.
                # Each address may have multiple snapshots from re-allocations.
                # Format: {addr: [(alloc_counter, [page_tuples]), ...]} sorted by counter.
                pages_timeline = {}
                for addr_str, snapshots in bp_by_addr.items():
                    addr_int = int(addr_str)
                    if (
                        isinstance(snapshots, list)
                        and snapshots
                        and isinstance(snapshots[0], dict)
                        and "alloc_counter" in snapshots[0]
                    ):
                        timeline = sorted(
                            [(s["alloc_counter"], [_parse_page(p) for p in s["pages"]]) for s in snapshots],
                            key=lambda x: x[0],
                        )
                    else:
                        timeline = [(0, [_parse_page(p) for p in snapshots])]
                    pages_timeline[addr_int] = timeline

                import bisect

                def _get_pages_for_addr(addr, op_counter):
                    """Pick the latest snapshot whose alloc_counter <= op_counter."""
                    timeline = pages_timeline.get(addr)
                    if not timeline:
                        return []
                    counters = [t[0] for t in timeline]
                    idx = bisect.bisect_right(counters, op_counter) - 1
                    if idx < 0:
                        return timeline[0][1]
                    return timeline[idx][1]

                # Build function_start → function_end counter mapping.
                # per_op_bufs keys are function_start counters but buffers
                # are allocated DURING the operation, so we need the end
                # counter to pick the correct page snapshot.
                start_to_end = {}
                if "graph" in report:
                    end_stack = []
                    for node in report["graph"]:
                        nt = node.get("node_type", "")
                        c = node.get("counter", 0)
                        if nt == "function_start":
                            end_stack.append(c)
                        elif nt == "function_end" and end_stack:
                            start_c = end_stack.pop()
                            start_to_end[start_c] = c

                pages_by_op = {}
                for graph_counter_str, bufs in per_op_bufs.items():
                    graph_counter = int(graph_counter_str)
                    op_id = graph_counter_to_op_id.get(graph_counter)
                    if op_id is None:
                        continue
                    end_counter = start_to_end.get(graph_counter, graph_counter)
                    bucket = pages_by_op.get(op_id)
                    if bucket is None:
                        bucket = []
                        pages_by_op[op_id] = bucket
                    for buf in bufs:
                        addr = buf.get("address", 0)
                        bucket.extend(_get_pages_for_addr(addr, end_counter))

                buffer_chunks_batch = []
                for op_id, pages in pages_by_op.items():
                    if pages:
                        buffer_chunks_batch.extend(_aggregate_pages_to_chunks(op_id, pages, rank=rank))
                if buffer_chunks_batch:
                    cursor.executemany(
                        """INSERT INTO buffer_chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        buffer_chunks_batch,
                    )
                    total_stats["buffer_chunks"] = total_stats.get("buffer_chunks", 0) + len(buffer_chunks_batch)
            elif "buffer_pages" in report and report["buffer_pages"]:
                # Legacy flat snapshot: attach to first operation id in this file's range when possible.
                legacy_op_id = base_operation_id + 1 if stats.get("operations", 0) > 0 else base_operation_id
                pages_for_op = [
                    (
                        dev_id_remap.get(page.get("device_id", 0), page.get("device_id", 0)),
                        page.get("address", 0),
                        page.get("core_y", 0),
                        page.get("core_x", 0),
                        page.get("bank_id", 0),
                        page.get("page_index", 0),
                        page.get("page_address", 0),
                        page.get("page_size", 0),
                        page.get("buffer_type", 0),
                    )
                    for page in report["buffer_pages"]
                ]
                buffer_chunks_batch = _aggregate_pages_to_chunks(legacy_op_id, pages_for_op, rank=rank)
                if buffer_chunks_batch:
                    cursor.executemany(
                        """INSERT INTO buffer_chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        buffer_chunks_batch,
                    )
                    total_stats["buffer_chunks"] = total_stats.get("buffer_chunks", 0) + len(buffer_chunks_batch)

            total_stats["files"] += 1

        if total_stats["files"] == 0:
            # Publishing would replace an earlier import's database with an empty one.
            raise ValueError(_no_capture_imported_message(report_path, skipped_for_version))
        _fill_report_metadata(cursor)
        cursor.execute(
            "INSERT OR REPLACE INTO report_metadata VALUES (?, ?)",
            (_YAML_FILES_METADATA_KEY, json.dumps(staged.yaml_names())),
        )
        _create_report_indexes(cursor)
        conn.commit()
        imported = True
        summary = [f"Imported {total_stats['files']} report(s) into {db_path}"]
        summary.append(f"  - {total_stats['devices']} devices")
        summary.append(f"  - {total_stats['operations']} operations")
        summary.append(f"  - {total_stats['tensors']} tensors")
        if total_stats.get("device_tensors", 0) > 0:
            summary.append(f"  - {total_stats['device_tensors']} device tensor entries")
        summary.append(f"  - {total_stats['buffers']} buffers")
        summary.append(f"  - {total_stats['edges']} edges")
        if total_stats["errors"] > 0:
            summary.append(f"  - {total_stats['errors']} errors captured")
        if total_stats["stack_traces"] > 0:
            summary.append(f"  - {total_stats['stack_traces']} stack traces captured")
        if total_stats["comparison_records"] > 0:
            summary.append(f"  - {total_stats['comparison_records']} tensor comparison records")
        if total_stats.get("tensor_lifetime_records", 0) > 0:
            summary.append(
                f"  - {total_stats['tensor_lifetime_records']} tensor lifetime rows (also in {output_dir}/*.tensor_lifetime.json)"
            )
        if total_stats.get("tensor_consumer_rows", 0) > 0:
            summary.append(f"  - {total_stats['tensor_consumer_rows']} tensor_consumers rows")
        if total_stats.get("tensor_producer_rows", 0) > 0:
            summary.append(f"  - {total_stats['tensor_producer_rows']} tensor_producers rows")
        if total_stats.get("buffer_chunks", 0) > 0:
            summary.append(f"  - {total_stats['buffer_chunks']} buffer chunks")
        if total_stats.get("cluster_descriptor"):
            summary.append("  - cluster_descriptor YAML saved")
        if total_stats.get("mesh_coordinate_mapping"):
            summary.append("  - physical_chip_mesh_coordinate_mapping YAML saved")
        if generate_svgs:
            summary.append(f"  - {total_stats['svgs']} SVG visualizations in {graphs_dir}/")
        logger.info("\n".join(summary))

    finally:
        sys.settrace(_prev_trace)
        sys.setprofile(_prev_profile)
        if conn is not None:
            conn.close()
        try:
            if imported:
                staged.publish()
        finally:
            staged.close()


def _no_capture_imported_message(report_path: Path, skipped_for_version: list[tuple[str, object]]) -> str:
    """Why an import of ``report_path`` imported no capture: none was found, or each was skipped for its version."""
    if not skipped_for_version:
        return (
            f"No graph captures were imported from {report_path}: it holds no capture file. Point the import at a "
            "graph capture JSON file, or a directory holding graph_capture*.json files (config.json and sidecar files "
            "such as *.python_io.json are not captures)"
        )
    listed = [
        f"{name} ({'no version' if version is None else f'version {version}'})"
        for name, version in skipped_for_version[:_MAX_MISSING_CAPTURES_LISTED]
    ]
    if len(skipped_for_version) > len(listed):
        listed.append(f"and {len(skipped_for_version) - len(listed)} more")
    return (
        f"No graph captures were imported from {report_path}: all {len(skipped_for_version)} capture file(s) were "
        f"skipped because this importer only reads version {SUPPORTED_REPORT_VERSION}: {', '.join(listed)}. Capture "
        "them again with this version of ttnn"
    )


def main():
    """CLI for importing reports."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Import C++ graph capture reports into ttnn-visualizer database",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Import single report
    python -m ttnn.graph_report report.json ./visualizer_db/

    # Merge all graph_capture_*_of_*.json under a directory (multi-host).
    # Fails if any rank's capture is missing, or the captures come from different runs.
    python -m ttnn.graph_report ./reports/ ./visualizer_db/

    # Import with SVG visualization generation
    python -m ttnn.graph_report report.json ./visualizer_db/ --svg

    # Then open ttnn-visualizer pointing to ./visualizer_db/
        """,
    )
    parser.add_argument("report_path", help="JSON report file or directory containing reports")
    parser.add_argument("output_dir", help="Directory to create SQLite database in")
    parser.add_argument("--db-name", default="db.sqlite", help="Database filename")
    parser.add_argument("--svg", action="store_true", help="Generate SVG visualizations")

    args = parser.parse_args()
    import_report(args.report_path, args.output_dir, args.db_name, generate_svgs=args.svg)


if __name__ == "__main__":
    main()
