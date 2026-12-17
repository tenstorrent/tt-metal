# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import glob
import os
import re
import shutil
from dataclasses import fields
from datetime import datetime, timezone
from functools import reduce
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd
import pytest

from ..chip_architecture import ChipArchitecture
from ..counters import read_counters, read_family_counters
from ..device import BootMode
from ..format_config import FormatConfig
from ..llk_params import DestAccumulation, L1Accumulation, PerfRunType
from ..logger import logger
from ..metrics import compute_metrics, export_counters, export_metrics
from ..profiler import QUASAR_ACCOUNTING_VERSION, Profiler, ProfilerData
from ..stimuli_config import StimuliConfig
from ..test_config import LLK_CODE_SHIFT, BuildMode, ProfilerBuild, TestConfig
from ..test_variant_parameters import PERF_RUN_TYPE, RuntimeParameter, TemplateParameter
from . import window_hash
from .schema import (
    FLAG_HEADERS,
    FORMAT_HEADERS,
    LOOP_FACTOR_COLUMN,
    MARKER,
    MEAN,
    NON_RENDEZVOUS_MARKERS,
    STD,
    TEXT_SIZE_PREFIX,
    TILE_CNT_COLUMN,
    PerfSchemaError,
    assert_unique_columns,
    stat_prefix,
    text_size_column,
)
from .test_schemas import PERF_TEST_SCHEMAS, PERF_TEST_SCHEMAS_QSR

CODE_SHIFTS = [int(s) for s in os.environ.get("LLK_CODE_SHIFTS", "").split()]

# Zone/marker names emitted by MEASURE_PERF_COUNTERS, in ID order. These must
# match the marker values the kernels record; a mismatch silently empties the
# TILE_LOOP mask in postprocess_tile_loop (no KeyError raised).
INIT_MARKER = "INIT"
TILE_LOOP_MARKER = "TILE_LOOP"
# counters.h counted_zones: a bit per fixed zone id (ZONE_ID_INIT 0, ZONE_ID_TILE_LOOP 1)
COUNT_INIT, COUNT_TILE_LOOP = 1 << 0, 1 << 1


def read_perf_zone_names_from_elf(elf_dir: Path) -> list[str] | None:
    """
    Return zone names for mapping counter zones to profiler markers.

    Zone 0 = INIT, Zone 1 = TILE_LOOP. This matches the order in which
    MEASURE_PERF_COUNTERS is called in all perf test source files
    (get_zone_id allocates sequential IDs on first encounter).
    """
    _ = elf_dir
    return [INIT_MARKER, TILE_LOOP_MARKER]  # zone 0 = INIT, zone 1 = TILE_LOOP


# All perf run types in canonical order. Tests that exercise the full pipeline
# pass this; a test may still pass a subset (e.g. [MATH_ISOLATE]) when that is
# all it can measure.
ALL_PERF_RUN_TYPES = [
    PerfRunType.L1_TO_L1,
    PerfRunType.UNPACK_ISOLATE,
    PerfRunType.MATH_ISOLATE,
    PerfRunType.PACK_ISOLATE,
]

# Run-type → kernel components for the ELF_SIZE column.
_CODE_SIZE_COMPONENTS = {
    PerfRunType.L1_TO_L1: ["unpack", "math", "pack"],
    PerfRunType.UNPACK_ISOLATE: ["unpack"],
    PerfRunType.MATH_ISOLATE: ["math"],
    PerfRunType.PACK_ISOLATE: ["pack"],
    PerfRunType.SFPU_ISOLATE: ["sfpu"],
}

# Common postprocessing


def postprocess_tile_loop(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive per-tile TILE_LOOP figures from a raw report frame.

    Divides each TILE_LOOP row's un-prefixed ``mean(...)``/``std(...)`` wall-clock
    columns by ``loop_factor * tile_cnt`` (run-type-prefixed ``*_pct`` metric
    columns are deliberately left untouched). Pure ``DataFrame -> DataFrame``, no
    hardware — so it is the canonical way to turn the RAW stored table (a CSV or a
    Parquet batch) into per-tile values downstream. Non-TILE_LOOP rows pass through
    unchanged.
    """
    if frame.empty:
        return pd.DataFrame()

    mask = frame[MARKER] == TILE_LOOP_MARKER

    if not mask.any():
        return frame

    # Ensure columns exist and default missing values only for masked rows
    for col in [LOOP_FACTOR_COLUMN, TILE_CNT_COLUMN]:
        if col not in frame.columns:
            col_idx = frame.columns.get_loc(MARKER)
            frame.insert(col_idx, col, 1)
        frame[col] = frame[col].fillna(1)

    # Compute divisor as Series aligned with masked rows
    divisor = frame.loc[mask, LOOP_FACTOR_COLUMN] * frame.loc[mask, TILE_CNT_COLUMN]

    # Select only the un-prefixed wall-clock mean/std columns. The startswith is
    # prefix-anchored on purpose: run-type-prefixed metric columns from
    # export_metrics (e.g. "L1_TO_L1_mean(fpu_utilization_pct)") are bounded
    # percentages that must NOT be divided by loop_factor*tile_cnt — they escape
    # only because metric_column puts the run type first.
    mean_columns = [c for c in frame.columns if c.startswith(stat_prefix(MEAN))]
    std_columns = [c for c in frame.columns if c.startswith(stat_prefix(STD))]

    # Apply division
    for cols in (mean_columns, std_columns):
        if cols:
            frame.loc[mask, cols] = frame.loc[mask, cols].div(divisor, axis=0)

    return frame


class PerfReport:
    """
    Lazy evaluation container for performance benchmark data.

    Allows for lazy evaluated query and append operation to the report.

    """

    def __init__(
        self,
        frames: list[pd.DataFrame] | None = None,
        masks: list[pd.Series] | None = None,
    ):
        self._frames = frames or [pd.DataFrame()]
        self._masks = masks or [pd.Series()]
        # signature (frozenset of columns) -> {label, columns, sample} for the
        # FIRST frame seen with that schema. Populated on append() and never
        # cleared by frame()/post_process(), so the homogeneity check survives
        # the lazy frame collapsing.
        self._schema_registry: dict[frozenset, dict] = {}

    def append(self, frame: pd.DataFrame, label: str | None = None):
        # Gate: a report must never carry two columns with the same header. We
        # check here, at the single funnel every report row passes through
        # A duplicate raises PerfSchemaError, so the contaminated CSV never ships.
        assert_unique_columns(frame.columns, context=label or "report")
        self._frames.append(frame)
        self._masks.append(pd.Series(True, index=frame.index))
        self._register_schema(frame, label)

    def _register_schema(self, frame: pd.DataFrame, label: str | None):
        if frame.empty:
            return
        sig = frozenset(frame.columns)
        if sig in self._schema_registry:
            return
        # Identify a frame by its sweep-parameter columns (everything before the
        # marker column) so the error can point the author at the offending test.
        if MARKER in frame.columns:
            sweep_cols = list(frame.columns[: frame.columns.get_loc(MARKER)])
        else:
            sweep_cols = list(frame.columns)
        sample = frame.iloc[0][sweep_cols].to_dict() if sweep_cols else {}
        self._schema_registry[sig] = {
            "label": label,
            "columns": list(frame.columns),
            "sample": sample,
        }

    def assert_single_schema(self, context: str = ""):
        """
        Fail loud if this report mixes more than one column schema.

        A sound perf CSV has exactly one homogeneous column set. More than one
        means either (a) a single test emits different columns across its sweep,
        or (b) two unrelated ops/families share the file. Both are actionable by
        the test author; we refuse to write the contaminated artifact.
        """
        schemas = self._schema_registry
        if len(schemas) <= 1:
            return

        sigs = list(schemas.keys())
        common = sigs[0]
        for s in sigs[1:]:
            common = common & s

        lines = [
            f"Perf report schema contamination in {context or 'report'}: "
            f"{len(schemas)} incompatible column schemas were appended to a single CSV.",
            "",
            "Every perf CSV must have ONE homogeneous column set. Stacking rows with "
            "different columns NaN-fills the gaps, yielding a ragged artifact that "
            "breaks strict-JSON dashboards and the compare feature.",
            "",
        ]
        for i, info in enumerate(schemas.values(), 1):
            unique = sorted(frozenset(info["columns"]) - common)
            lines.append(f"  Schema #{i} (source: {info['label']}):")
            lines.append(
                "    distinguishing columns: "
                + (
                    str(unique)
                    if unique
                    else "<none — differs only by stat/metric columns>"
                )
            )
            lines.append(f"    example params: {info['sample']}")
        lines += [
            "",
            "Fix one of two ways:",
            "  (a) One test emitting different columns across parametrizations — usually a "
            "template/runtime param that is None for some sweep values and set for others "
            "(e.g. MATH_OP's pool_type). Make the param set consistent across the sweep.",
            "  (b) Two genuinely different ops/families share the same py file — split them "
            "into separate test files, one schema per file.",
        ]
        raise PerfSchemaError("\n".join(lines))

    def frame(self) -> pd.DataFrame:
        # merge
        frame = pd.concat(self._frames, ignore_index=True)
        mask = pd.concat(self._masks, ignore_index=True)

        # apply masks
        frame = frame[mask]

        # save
        self._frames = [frame]
        self._masks = [pd.Series(True, index=frame.index)]

        return frame

    def filter(self, column: str, value: Any) -> "PerfReport":
        """Filter: Generic column filter"""
        mask_chain = [
            mask & (frame[column] == value)
            for frame, mask in zip(self._frames, self._masks)
        ]
        return PerfReport(frames=self._frames, masks=mask_chain)

    def marker(self, marker: str) -> "PerfReport":
        """Filter: Marker"""
        return self.filter(MARKER, marker)

    def post_process(self):
        frame = pd.concat(self._frames, ignore_index=True)
        mask = pd.concat(self._masks, ignore_index=True)

        frame = postprocess_tile_loop(frame[mask])

        self._frames = [pd.DataFrame(), frame]
        self._masks = [pd.Series(), pd.Series(True, index=frame.index)]

    def dump_csv(self, filename: str):
        if not TestConfig.PERF_DATA_DIR.exists():
            TestConfig.PERF_DATA_DIR.mkdir(parents=True, exist_ok=True)

        frame = pd.concat(self._frames, ignore_index=True)
        mask = pd.concat(self._masks, ignore_index=True)

        # apply masks
        frame[mask].to_csv(TestConfig.PERF_DATA_DIR / filename, index=False)


def get_unique_base_names(input_dir: Path):
    """
    Extract unique base filenames from files matching *.gw*.csv pattern.
    For example: perf_pack_untilize.gw0.csv -> perf_pack_untilize
    """

    csv_files = list(input_dir.glob("*.gw*.csv")) + list(
        input_dir.glob("*.master*.csv")
    )

    # Extract base names with regex that handles all patterns (.csv, .post.csv, .counters.csv)
    unique_bases = {
        re.sub(
            r"\.(?:gw\d+|master)(?:-\d+)?(?:\.post|\.counters)?\.csv$",
            "",
            report_file.name,
        )
        for report_file in csv_files
    }

    return sorted(unique_bases)


def _reject_duplicate_keys(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    """Fail the session if any rows share the same (sweep-params, marker) key."""
    if frame.empty or MARKER not in frame.columns:
        return frame

    try:
        marker_pos = frame.columns.get_loc(MARKER)
        key_cols = list(frame.columns[: marker_pos + 1])
        value_cols = [c for c in frame.columns if c not in key_cols]

        # dropna=False: NaN-valued sweep columns are legitimate keys (pandas would
        # otherwise drop those groups entirely).
        group_sizes = frame.groupby(key_cols, dropna=False, sort=False).size()
        dup_groups = group_sizes[group_sizes > 1]
        if dup_groups.empty:
            return frame

        numeric_cols = [
            c for c in value_cols if pd.api.types.is_numeric_dtype(frame[c])
        ]
        differing = 0
        if numeric_cols:
            nunique = frame.groupby(key_cols, dropna=False, sort=False)[
                numeric_cols
            ].nunique()
            differing = int((nunique > 1).any(axis=1).sum())

        examples = [
            dict(zip(key_cols, key if isinstance(key, tuple) else (key,)))
            for key in list(dup_groups.index[:3])
        ]
        raise PerfSchemaError(
            f"{label}: {int(len(dup_groups))} duplicate (sweep-params, marker) "
            f"key(s) spanning {int(dup_groups.sum())} rows; {differing} key(s) "
            "disagreed on a metric value. A key must identify one measurement. "
            "Either the sweep varies something that is not recorded as a column, "
            "or two sweep points normalize onto the same recorded value (e.g. "
            "dest_acc promoted from No to Yes for an outlier format combo). "
            f"First duplicate key(s): {examples}"
        )
    except PerfSchemaError:
        raise
    except Exception as e:
        raise PerfSchemaError(
            f"{label}: duplicate-key check failed: {type(e).__name__}: {e}"
        ) from e


def _assert_combined_schema(dfs: list[pd.DataFrame], label: str):
    """
    Fail loud if per-worker files for one test disagree on columns.

    Each worker file already passed the per-report schema guard, so each is
    internally homogeneous — but pytest-xdist can split one test's sweep across
    workers, and if that test emits inconsistent columns (e.g. a param that is
    None for some sweep values) the workers diverge only here. Stacking them
    would NaN-fill the gaps, so we refuse instead of shipping a ragged CSV.
    """
    schemas = {}
    for df in dfs:
        if df.empty:
            continue
        schemas.setdefault(frozenset(df.columns), list(df.columns))
    if len(schemas) <= 1:
        return

    sigs = list(schemas.keys())
    common = sigs[0]
    for s in sigs[1:]:
        common = common & s
    detail = "; ".join(
        f"schema #{i}: +{sorted(frozenset(cols) - common) or '<none>'}"
        for i, cols in enumerate(schemas.values(), 1)
    )
    raise PerfSchemaError(
        f"Perf report schema contamination in combined '{label}': "
        f"{len(schemas)} different column schemas across worker files ({detail}). "
        "A single test is emitting inconsistent columns across its sweep, or two "
        "tests with different schemas share this file — split them into separate "
        "files (one schema per file)."
    )


# Run mode, not a test parameter: identical for every test, and carried by the CSV
# and DB_SCHEMA but deliberately not by the per-test catalog.
ACCOUNTING_VERSION_COLUMN = "accounting_version"
NON_CATALOG_KEY_COLUMNS = frozenset({"speed_of_light", ACCOUNTING_VERSION_COLUMN})


def _assert_matches_catalog(frame: pd.DataFrame, base_name: str, label: str):
    """Fail unless the CSV a run wrote carries exactly its catalog columns.

    test_perf_header_gate.py checks the catalog against the test *source*, using
    the reader that generated the catalog, so a blind spot makes both sides agree.
    This reads what the run actually produced instead.

    The catalog-column-absent direction is safe under pytest-split because
    _assert_combined_schema already refuses a test whose cases emit different
    columns, so any shard's CSV carries the test's full column set.
    """
    if frame.empty or MARKER not in frame.columns:
        return

    # getattr: CHIP_ARCH is set by TestConfig.setup_arch(), which a unit test
    # exercising this function directly has no reason to have run.
    quasar = getattr(TestConfig, "CHIP_ARCH", None) == ChipArchitecture.QUASAR
    catalog = PERF_TEST_SCHEMAS_QSR if quasar else PERF_TEST_SCHEMAS
    # A base name with no entry is already a merge-gate failure (the static gate
    # reports "found in source but missing from the catalog"), and combine globs
    # whatever CSVs are on disk, so skip rather than fail a partial local run.
    entry = catalog.get(base_name)
    if entry is None:
        return

    produced = set(frame.columns[: frame.columns.get_loc(MARKER) + 1])
    produced -= NON_CATALOG_KEY_COLUMNS
    unrecorded = sorted(produced - set(entry["columns"]))
    absent = sorted(set(entry["columns"]) - produced)
    if not (unrecorded or absent):
        return
    raise PerfSchemaError(
        f"{label}: the CSV this run produced does not match catalog entry "
        f"'{base_name}' (version {entry['version']})."
        + (f" In the CSV but not the catalog: {unrecorded}." if unrecorded else "")
        + (f" In the catalog but not the CSV: {absent}." if absent else "")
        + " Update PERF_TEST_SCHEMAS in helpers/perf/test_schemas.py and raise its "
        "version. If test_perf_header_gate.py still passes, its source reader "
        "cannot see the construct that produced the column — fix the reader too."
    )


def _run_id() -> str:
    """The ROW_KEY component that identifies one published Parquet file.

    One file is one run: the warehouse loader deletes every row already
    carrying the incoming file's RUN_ID, then inserts the file, so two files
    sharing a run_id do not merge. A workflow publishes one file per shard, and
    the run tag already identifies the shard. The attempt is appended from
    attempt 2 on, because the workflow builds the tag without it.
    """
    attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1").strip() or "1"
    tag = TestConfig.perf_run_tag()
    return tag if attempt == "1" else f"{tag}-{attempt}"


VALID_PIPELINES = ("pr", "nightly", "baseline", "merge_baseline")


def _pipeline(event: str) -> str:
    """Which pipeline produced this run: one of ``VALID_PIPELINES``.

    Read from PIPELINE when the workflow says so; otherwise inferred from the
    GitHub event, which can only tell a PR from everything else.
    """
    explicit = os.environ.get("PIPELINE", "").strip()
    if explicit:
        if explicit not in VALID_PIPELINES:
            raise ValueError(
                f"PIPELINE must be one of {VALID_PIPELINES}, got {explicit!r}"
            )
        return explicit
    return "pr" if event == "pull_request" else "nightly"


def _ci_provenance() -> dict:
    """Run-context provenance for a published Parquet batch, read from the CI
    environment (best-effort defaults when run off-CI)."""
    event = os.environ.get("GITHUB_EVENT_NAME", "")
    return {
        "commit_sha": os.environ.get("GITHUB_SHA", "unknown"),
        "arch": os.environ.get("CHIP_ARCH", "unknown"),
        "run_id": _run_id(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        # Lowercase, as the warehouse's RUNS.PIPELINE stores them.
        "pipeline": _pipeline(event),
        "pr_number": os.environ.get("PR_NUMBER") or None,
    }


def _refresh_latest(run_dir: Path) -> None:
    """Point ``perf_data/latest`` at this run, so callers keep a stable path.

    Best-effort: a report that exists but is not linked is still a usable report.
    """
    link = run_dir.parent.parent / "latest"
    if link.exists() and not link.is_symlink():
        # A real directory here is somebody's data, not our link. Leave it.
        logger.warning(f"perf_data/latest exists and is not a symlink: {link}")
        return
    # Swap through a temporary name: Path.replace is one rename, so a reader that
    # opens the link mid-update sees the old run or the new one, never nothing.
    # The pid keeps two concurrent runs from fighting over the temporary.
    tmp = link.with_name(f".latest.tmp.{os.getpid()}")
    try:
        tmp.unlink(missing_ok=True)  # debris from a crashed run with this pid
        tmp.symlink_to(run_dir.relative_to(link.parent), target_is_directory=True)
        tmp.replace(link)
    except OSError as exc:  # noqa: BLE001 — the link is a convenience, not the report
        logger.warning(f"perf_data/latest not updated: {exc}")
        tmp.unlink(missing_ok=True)


def _keep_runs() -> int:
    """How many run directories to retain locally (``PERF_KEEP_RUNS``, default 10).

    The archive is the published Parquet, not this directory, so local history is
    a debugging convenience and wants a bound. 0 or less disables pruning.
    """
    raw = os.environ.get("PERF_KEEP_RUNS", "10")
    try:
        return int(raw)
    except ValueError:
        logger.warning(f"PERF_KEEP_RUNS={raw!r} is not an integer; keeping 10 runs")
        return 10


def _prune_runs(runs_dir: Path, keep: int, current: Path) -> None:
    """Keep the newest ``keep`` run directories, never deleting ``current``.

    ``keep <= 0`` disables pruning. Every step is survivable on its own: one
    unreadable directory costs that directory, not the whole prune, and the run
    that just finished is protected by nfame rather than by being the newest —
    a clock that jumped backwards must not be able to delete it.
    """
    if keep <= 0:
        return
    run_dirs: list[tuple[float, Path]] = []
    try:
        entries = list(runs_dir.iterdir())
    except OSError as exc:
        logger.warning(f"perf_data runs not pruned ({runs_dir}): {exc}")
        return
    for d in entries:
        try:
            if not d.is_dir() or d.is_symlink():
                continue
            run_dirs.append((d.stat().st_mtime, d))
        except OSError as exc:
            logger.warning(f"skipping run directory {d}: {exc}")
    run_dirs.sort(key=lambda pair: pair[0], reverse=True)
    survivors = {d for _, d in run_dirs[:keep]}
    survivors.add(current)
    for _, stale in run_dirs:
        if stale in survivors:
            continue
        try:
            shutil.rmtree(stale)
        except OSError as exc:
            logger.warning(f"failed to prune run directory {stale}: {exc}")


def _write_run_parquet(raw_csv_paths, out_dir) -> None:
    """Publish the run's raw per-test CSVs as one Parquet batch beside them, so a
    nightly/PR run emits both CSV and Parquet from the same data.

    Raw is the canonical stored form (matching the historical migration): the
    per-tile figures are derivable downstream (TILE_LOOP mean/std divided by
    ``loop_factor * tile_cnt``, both present as columns), so storing raw keeps the
    table lossless without a redundant per-tile copy.

    Schema drift (unknown columns, or values that would coerce to NULL) raises
    ``PerfSchemaError`` so the session fails instead of writing a lossy batch.
    Other Parquet write failures (missing pyarrow, I/O) are logged and do not
    break the CSV report, which is already on disk.
    """
    if not raw_csv_paths:
        return
    try:
        from .parquet import convert_csvs_to_parquet

        prov = _ci_provenance()
        # Named from the run tag, not run_id. run_id is a ROW_KEY column and is
        # shared by every shard of one CI workflow by design, so naming files
        # after it gives all ten shards the same filename -- fine while each
        # stays in its own directory, wrong the moment they are collected into
        # one archive. The tag is the filesystem-unique name; use it here.
        parquet_path = Path(out_dir) / f"{TestConfig.perf_run_tag()}.parquet"
        convert_csvs_to_parquet(
            sorted(raw_csv_paths), parquet_path, strict=True, **prov
        )
        logger.info(f"Wrote run Parquet batch: {parquet_path}")
    except ValueError as exc:
        raise PerfSchemaError(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 — Parquet is additive; CSV is primary
        logger.warning(f"perf Parquet batch not written: {type(exc).__name__}: {exc}")


def combine_perf_reports():
    """
    Combine performance report CSV files into two files per base name:
    - One for regular files (without .post.csv)
    - One for post files (with .post.csv)

    Output goes to this run's own directory, ``perf_data/runs/<tag>/``, and
    ``perf_data/latest`` is pointed at it. Writing every run into one shared
    directory used to overwrite the previous run's reports and — worse — a
    narrower second run left the first run's test directories untouched, so the
    tree read as complete while holding a blend of two runs.

    Also publishes the run's raw combined CSVs as one Parquet batch
    (runs/<tag>/<tag>.parquet) so a run emits both CSV and Parquet.
    Unknown Parquet columns raise ``PerfSchemaError`` (CSV is already written).
    """

    unique_module_names = get_unique_base_names(TestConfig.PERF_DATA_DIR)
    if not unique_module_names:
        return

    output_dir = TestConfig.perf_run_dir()

    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)

    raw_outputs = []  # combined raw per-test CSVs, published together as Parquet
    for base_name in unique_module_names:
        csv_files = glob.glob(
            os.path.join(TestConfig.PERF_DATA_DIR, f"{base_name}.gw*.csv")
        )
        csv_files += glob.glob(
            os.path.join(TestConfig.PERF_DATA_DIR, f"{base_name}.master*.csv")
        )

        temp_output_dir = output_dir / base_name
        if not temp_output_dir.exists():
            temp_output_dir.mkdir(parents=True, exist_ok=True)

        regular_files, post_files, counter_files = [], [], []

        for f in csv_files:
            if f.endswith(".counters.csv"):
                counter_files.append(f)
            elif f.endswith(".post.csv"):
                post_files.append(f)
            else:
                regular_files.append(f)

        if regular_files:
            dfs_regular = []
            for file in sorted(regular_files):
                logger.info(f"Raw appending: {file}")
                try:
                    df = pd.read_csv(file)
                except:
                    continue
                dfs_regular.append(df)

            if len(dfs_regular) == 0:
                continue

            _assert_combined_schema(dfs_regular, f"{base_name}.csv")
            combined_regular = pd.concat(dfs_regular, ignore_index=True)
            combined_regular = _reject_duplicate_keys(
                combined_regular, f"{base_name}.csv"
            )
            _assert_matches_catalog(combined_regular, base_name, f"{base_name}.csv")
            combined_regular = combined_regular.sort_values(
                by=combined_regular.columns.tolist()
            ).reset_index(drop=True)
            output_regular = os.path.join(temp_output_dir, f"{base_name}.csv")
            combined_regular.to_csv(output_regular, index=False)
            raw_outputs.append(output_regular)

        if post_files:
            dfs_post = []
            for file in sorted(post_files):
                logger.info(f"Post appending: {file}")
                try:
                    df = pd.read_csv(file)
                except:
                    continue
                dfs_post.append(df)

            if len(dfs_post) == 0:
                continue

            _assert_combined_schema(dfs_post, f"{base_name}.post.csv")
            combined_post = pd.concat(dfs_post, ignore_index=True)
            combined_post = _reject_duplicate_keys(
                combined_post, f"{base_name}.post.csv"
            )
            combined_post = combined_post.sort_values(
                by=combined_post.columns.tolist()
            ).reset_index(drop=True)
            output_post = os.path.join(temp_output_dir, f"{base_name}.post.csv")
            combined_post.to_csv(output_post, index=False)

        if counter_files:
            dfs_counters = []
            for file in sorted(counter_files):
                if os.path.getsize(file) <= 1:
                    continue
                df = pd.read_csv(file)
                dfs_counters.append(df)

            if dfs_counters:
                combined_counters = pd.concat(dfs_counters, ignore_index=True)
                combined_counters = _reject_duplicate_keys(
                    combined_counters, f"{base_name}.counters.csv"
                )
                combined_counters = combined_counters.sort_values(
                    by=combined_counters.columns.tolist()
                ).reset_index(drop=True)
                output_counters = os.path.join(
                    temp_output_dir, f"{base_name}.counters.csv"
                )
                combined_counters.to_csv(output_counters, index=False)

        for file in regular_files + post_files + counter_files:
            Path(file).unlink()

    _write_run_parquet(raw_outputs, output_dir)
    _refresh_latest(output_dir)
    _prune_runs(output_dir.parent, _keep_runs(), output_dir)


def assert_zones_dont_overlap(profiler_data: ProfilerData) -> None:
    """No thread may open a phase before every thread has closed the previous one.

    Perf kernels open every zone through START_PERF_MEASURE, whose entry rendezvous lines the
    phases (INIT, TILE_LOOP) up across threads; a zone opened with bare ZONE_SCOPED skips it and
    its window then covers time that belongs to the neighbouring phase. This is a property of
    how the perf kernels are written, not of the profiler, so it lives here and runs once per run.

    Within a thread a zone that contains another is a wrapper (trisc.cpp's KERNEL), not a phase.
    """
    raw = profiler_data.zones().raw()
    starts = raw[raw["type"] == "ZONE_START"]
    if starts.empty:
        return
    begins = starts["timestamp"].to_numpy()
    ends = raw[raw["type"] == "ZONE_END"]["timestamp"].to_numpy()
    # Identity is the name: marker_id is a per-callsite hash, different on every thread.
    span = {}
    for key, begin, finish in zip(zip(starts[MARKER], starts["thread"]), begins, ends):
        b, f = span.get(key, (begin, finish))
        span[key] = (min(b, begin), max(f, finish))
    wrappers = {
        a
        for (a, ta), (ba, fa) in span.items()
        for (b, tb), (bb, fb) in span.items()
        if ta == tb and a != b and ba <= bb <= fb <= fa
    }
    phases = {}
    for (marker, _), (begin, finish) in span.items():
        if marker not in wrappers:
            b, f = phases.get(marker, (begin, finish))
            phases[marker] = (min(b, begin), max(f, finish))
    prev = None
    for marker, (first_open, last_close) in sorted(
        phases.items(), key=lambda p: (p[1][0], p[0])
    ):
        if (
            prev is not None
            and marker not in NON_RENDEZVOUS_MARKERS
            and prev[1] > first_open
        ):
            raise AssertionError(
                f"Zones overlap across threads: the last {prev[0]} closed at "
                f"{prev[1]} but the first {marker} opened at {first_open}, "
                f"{prev[1] - first_open} cycles earlier. Both windows therefore "
                f"cover time belonging to the other phase. The usual cause is a kernel opening "
                f"its zones with ZONE_SCOPED instead of START_PERF_MEASURE, which is what "
                f"supplies the cross-thread rendezvous at zone entry."
            )
        prev = (marker, last_close)


RUN_TYPE_PRESETS = {
    "ALL_ISOLATION_MODES": ("UNPACK_ISOLATE", "MATH_ISOLATE", "PACK_ISOLATE"),
    "ALL_MODES": ("L1_TO_L1", "UNPACK_ISOLATE", "MATH_ISOLATE", "PACK_ISOLATE"),
}


def _expand_run_types(text):
    """Run-type names from a comma list; presets expand, unknown names are an error."""
    names = set()
    for item in (n.strip() for n in text.split(",")):
        if not item:
            continue
        if item in RUN_TYPE_PRESETS:
            names.update(RUN_TYPE_PRESETS[item])
        elif item in PerfRunType.__members__:
            names.add(item)
        else:
            raise ValueError(
                f"LLK_PERF_RUN_TYPES: unknown run type {item!r}; use a PerfRunType "
                f"name or one of {sorted(RUN_TYPE_PRESETS)}"
            )
    return names


def _selected_run_types(run_types):
    """LLK_PERF_RUN_TYPES narrows what a run measures. Empty means all of them."""
    wanted = os.environ.get("LLK_PERF_RUN_TYPES", "").strip()
    if not wanted:
        return list(run_types)
    names = _expand_run_types(wanted)
    return [rt for rt in run_types if rt.name in names]


# Template parameters a main-form cell keeps (a main-form cell of the closed-off tables): the shape of the block, nothing that changes the code.
_TRUE_MAIN_KEEP = (
    "MATH_FIDELITY",
    "DEST_SYNC",
    "THROTTLE_LEVEL",
    "MATMUL_L1_ACC",
    "PACK_SRC_FROM_OUTPUT",
    "MATMUL_FORM_KEYS",
    "MATMUL_PACK_BLOCK",
    "_D",
    "MATMUL_NB",
    "MATMUL_OPERAND_SIZES",
    # main's own row MOP is main's code for a row_mop cell, not a harness opt-in
    "MATMUL_MAIN_ROW_MOP",
    "MATMUL_MATH_HARNESS",
    # matmul_test.cpp's kernel parameters that are templates, not keyed by the block
    "LOOP_FACTOR",
    "UNPACK_TRANS_FACES",
    "NUM_FACES",
    "DEST_INDEX",
    "PARTIAL_FACE",
    "IN_TILE_DIMS",
    "NUM_BLOCKS",
)


def _true_main_templates(test_name, formats, dest_acc, l1_acc, templates, runtimes):
    """The templates of a cell the table keeps on main (matmul_grid_main_cells): main's unpack, math and per-tile pack with none of the harness opt-ins (ttsync, row MOP, row end fold, stream z and narrow, reuse direction, phase elide, k loop, flip and fused post)."""
    if not str(test_name).startswith(
        ("sources/matmul", "sources/math_matmul")
    ) or not hasattr(formats, "input_format_B"):
        return templates
    from ..chip_architecture import get_chip_architecture
    from ..llk_params import DestSync
    from ..matmul_prod_keys import grid_main_cell, reinit_keyed_cell, tiny_main_cell
    from ..test_variant_parameters import MATMUL_TRUE_MAIN

    if get_chip_architecture() != ChipArchitecture.BLACKHOLE:
        return templates
    by = {type(t).__name__: t for t in templates}
    dims = next((r for r in runtimes if type(r).__name__ == "CRK_TILE_DIMM"), None)
    if (
        dims is None
        or "MATH_FIDELITY" not in by
        or "DEST_SYNC" not in by
        or "MATMUL_FORM_KEYS" not in by
    ):
        return templates
    throttle = by["THROTTLE_LEVEL"].throttle_level if "THROTTLE_LEVEL" in by else 0
    l1 = bool(l1_acc == L1Accumulation.Yes) or (
        "MATMUL_L1_ACC" in by
        and by["MATMUL_L1_ACC"].matmul_l1_acc == L1Accumulation.Yes
    )
    nbk = next((r for r in runtimes if type(r).__name__ == "NUM_BLOCKS"), None)
    nb = (
        nbk.num_blocks
        if nbk is not None
        else (by["MATMUL_NB"].matmul_nb if "MATMUL_NB" in by else 1)
    )
    tile = next((r for r in runtimes if type(r).__name__ == "IN_TILE_DIMS"), None)
    r0 = tile.in0_r_dim if tile is not None else 32
    c1 = tile.in1_c_dim if tile is not None else 32
    half = by["DEST_SYNC"].dest_sync == DestSync.Half
    fid = by["MATH_FIDELITY"].math_fidelity
    acc = dest_acc == DestAccumulation.Yes
    reinit = bool(os.environ.get("LLK_REINIT")) or any(
        repr(t) == "DYN(4)" for t in templates
    )
    # init before every call: the cell re-inits on main's form unless the table names a keyed re-init form for it
    reinit_main = reinit and not reinit_keyed_cell(
        fid,
        half,
        acc,
        formats.input_format,
        formats.input_format_B,
        formats.output_format,
        dims.r_dimm,
        dims.c_dimm,
        dims.k_dimm,
        throttle,
        l1,
        nb,
    )
    if not (
        reinit_main
        or grid_main_cell(
            fid,
            half,
            acc,
            formats.input_format,
            formats.input_format_B,
            formats.output_format,
            dims.r_dimm,
            dims.c_dimm,
            dims.k_dimm,
            throttle,
            l1,
            nb,
        )
        or tiny_main_cell(
            fid,
            half,
            acc,
            formats.input_format,
            formats.input_format_B,
            formats.output_format,
            r0,
            c1,
            dims.r_dimm,
            dims.c_dimm,
            dims.k_dimm,
        )
    ):
        return templates
    out = []
    for t in templates:
        name = type(t).__name__
        if name not in _TRUE_MAIN_KEEP:
            continue
        if name == "MATMUL_FORM_KEYS":
            t.keep_flip = False
            t.unfused_post = False
            t.force_form = ""
            t.with_block(
                dims.c_dimm,
                dims.r_dimm,
                dims.k_dimm,
                dest_acc,
                throttle,
                l1,
                nb,
                r0,
                c1,
            )
        if name == "MATMUL_PACK_BLOCK":
            t = type(t)(0)
        out.append(t)
    out.append(MATMUL_TRUE_MAIN())
    return out


class PerfConfig(TestConfig):
    # === STATIC VARIABLES ===
    TEST_COUNTER: ClassVar[int] = 0
    SHIFT_REPORTS: ClassVar[dict] = {}
    COUNTER_REPORT: ClassVar[Any] = None  # Set by counter_report fixture

    def __init__(
        self,
        test_name: str,
        formats: FormatConfig = None,
        run_types: list[PerfRunType] = [],
        templates: list[TemplateParameter] = [],
        runtimes: list[RuntimeParameter] = [],
        variant_stimuli: StimuliConfig = None,
        unpack_to_dest=False,
        unpack_to_srcs=False,
        disable_format_inference=False,
        dest_acc=DestAccumulation.No,
        l1_acc=L1Accumulation.No,
        skip_build_header: bool = False,
        compile_time_formats: bool = False,
        requires_vector_ext: bool = False,
        kernel_flags: list = None,
        include_dirs: list = None,
        uses_pack_api_shim: bool = False,
    ):

        # the report keeps the columns of the templates the module passed, so a main row of the table does not change the CSV schema
        reported_templates = templates
        templates = _true_main_templates(
            test_name, formats, dest_acc, l1_acc, templates, runtimes
        )
        # Initialize passed templates and runtimes here so we don't get variant hash issues
        # when we reasign them in run method of PerfConfig
        self.passed_templates = reported_templates.copy()
        self.passed_runtimes = runtimes.copy()
        if os.path.basename(str(test_name)) == "matmul_test.cpp":
            # LOOP_FACTOR, NUM_FACES ... are templates of the kernel; the report columns above stay those the module passed
            templates, runtimes = TestConfig._matmul_test_params(templates, runtimes)
        self.current_run_type = None

        # TODO Add check here for all selected runs, to see if the profiler/counter supports them
        self.run_configs = [
            (
                templates.copy() + [PERF_RUN_TYPE(run_type)],
                runtimes.copy(),
                run_type,
            )
            for run_type in _selected_run_types(run_types)
        ]

        super().__init__(
            test_name,
            formats,
            templates,
            runtimes,
            variant_stimuli,
            BootMode.DEFAULT,
            ProfilerBuild.Yes,
            1,  # L1_2_L1s
            unpack_to_dest,
            unpack_to_srcs,
            disable_format_inference,
            dest_acc,
            l1_acc,
            skip_build_header,
            compile_time_formats,
            requires_vector_ext=requires_vector_ext,
            kernel_flags=kernel_flags,
            include_dirs=include_dirs,
            uses_pack_api_shim=uses_pack_api_shim,
        )

    @staticmethod
    def _dataclass_name_and_values(obj):
        """Return (name, value) pairs for dataclass fields, used as columns for the report."""
        if getattr(obj, "perf_report_compile_only", False):
            return []
        return [(f.name, getattr(obj, f.name)) for f in fields(obj)]

    @staticmethod
    def _build_sweep_frame(
        code_sizes,
        formats_config,
        unpack_to_dest,
        dest_acc,
        passed_templates,
        passed_runtimes,
    ):
        """Single-row frame of the sweep columns (formats, flags, non-None params,
        code sizes) cross-joined onto every per-run-type result. Shared by the main
        report and the counter report so both carry the same sweep columns.
        """
        # Setting header fields that are always there
        names = list(FORMAT_HEADERS) if formats_config else []
        values = (
            [
                formats_config[0].unpack_A_src,
                formats_config[0].unpack_B_src,
                formats_config[0].unpack_A_dst,
                formats_config[0].unpack_B_dst,
                formats_config[0].output_format,
                formats_config[0].sfpu_src,
                formats_config[0].sfpu_dst,
            ]
            if formats_config and formats_config[0]
            else []
        )

        names += list(FLAG_HEADERS)
        values += [unpack_to_dest, dest_acc]

        # Run mode: whether this run compiled everything as speed-of-light. Kept in
        # the report so SoL and non-SoL measurements are never compared together.
        names.append("speed_of_light")
        values.append(TestConfig.SPEED_OF_LIGHT)

        # Quasar only (its published table is separate). Other architectures never carried it.
        if getattr(TestConfig, "CHIP_ARCH", None) == ChipArchitecture.QUASAR:
            names.append(ACCOUNTING_VERSION_COLUMN)
            values.append(QUASAR_ACCOUNTING_VERSION)

        for param in passed_templates + passed_runtimes:
            for name, value in PerfConfig._dataclass_name_and_values(param):
                if value is not None:
                    names.append(name)
                    values.append(value)

        for run_type, size in code_sizes.items():
            names.append(text_size_column(run_type.name))
            values.append(size)

        return pd.DataFrame([values], columns=names)

    @staticmethod
    def build_report_frame(
        results,
        code_sizes,
        formats_config,
        unpack_to_dest,
        dest_acc,
        passed_templates,
        passed_runtimes,
    ):
        """Merge the per-run-type results and cross-join the sweep columns onto them.

        Pure (no hardware): takes the stat/metric frames, ELF code sizes and the
        config's parameters. Called by run(); also driven directly by the
        hardware-free report test.
        """
        run_results = reduce(
            lambda left, right: pd.merge(
                left, right, on=MARKER, how="outer", validate="1:1"
            ),
            results,
        )

        sweep = PerfConfig._build_sweep_frame(
            code_sizes,
            formats_config,
            unpack_to_dest,
            dest_acc,
            passed_templates,
            passed_runtimes,
        )
        combined = sweep.merge(run_results, how="cross")

        text_size_cols = [c for c in combined.columns if c.startswith(TEXT_SIZE_PREFIX)]
        other_cols = [c for c in combined.columns if not c.startswith(TEXT_SIZE_PREFIX)]
        return combined[other_cols + text_size_cols]

    @staticmethod
    def _validate_profiler_stats(stats_df: pd.DataFrame, run_type: PerfRunType) -> None:
        """Reject missing or invalid wall-clock output for a requested run type."""
        if stats_df.empty:
            raise ValueError(
                f"Profiler produced no timing statistics for requested run type "
                f"{run_type.name}. Check profiler zone coverage and handshakes."
            )

        expected_mean_prefix = f"{stat_prefix(MEAN)}{run_type.name}"
        mean_columns = [
            column
            for column in stats_df.columns
            if column.startswith(expected_mean_prefix)
        ]
        if not mean_columns:
            raise ValueError(
                f"Profiler statistics for requested run type {run_type.name} "
                f"contain no mean timing column with prefix "
                f"{expected_mean_prefix!r}: {list(stats_df.columns)}"
            )

        negative_values = {
            column: stats_df.loc[stats_df[column] < 0, column].tolist()
            for column in mean_columns
            if (stats_df[column] < 0).any()
        }
        if negative_values:
            raise ValueError(
                f"Profiler produced negative mean timing values for requested "
                f"run type {run_type.name}: {negative_values}. Check profiler "
                f"zone handshakes."
            )

    def _read_counters_of_launch(
        self, variant_counter_results, run_index, variant_family_results
    ):
        # A counted zone without its readout raises (counters.py) and fails the test instead of leaving a blank window.
        if TestConfig.counted_zones_address() is None:
            return  # ttsim: no launch word, nothing counts
        counter_results = read_counters(
            location=TestConfig.TENSIX_LOCATION,
            zones=self.counted_zones,
            token=self.launch_token,
        )
        counter_results["run_index"] = run_index
        variant_counter_results.append(counter_results)
        # The RISC-V monitor and tile counters take no part in the Tensix metrics: they only reach the raw counters CSV.
        family_results = read_family_counters(
            location=TestConfig.TENSIX_LOCATION,
            zones=self.counted_zones,
            token=self.launch_token,
            run_type=self.current_run_type,
            # The launch rows are read once per run, in the TILE_LOOP launch the timing comes from.
            tile_counters=bool(self.counted_zones & COUNT_TILE_LOOP),
        )
        if not family_results.empty:
            family_results["run_index"] = run_index
            variant_family_results.append(family_results)

    def run(self, perf_report: PerfReport, run_count=1):
        if not self.run_configs:
            pytest.skip("LLK_PERF_RUN_TYPES selects none of this test's run types")
        if not CODE_SHIFTS:
            self._run_at_position(perf_report, run_count, first=True, last=True)
            return
        try:
            for i, shift in enumerate(CODE_SHIFTS):
                TestConfig.CODE_SHIFT = shift
                self._run_at_position(
                    perf_report if i == 0 else PerfConfig.SHIFT_REPORTS[shift],
                    run_count,
                    first=i == 0,
                    last=i == len(CODE_SHIFTS) - 1,
                )
        finally:
            TestConfig.CODE_SHIFT = LLK_CODE_SHIFT

    def _run_at_position(self, perf_report: PerfReport, run_count, first, last):
        results = []
        counter_results_list = []
        code_sizes = {}
        window_rows = []

        if TestConfig.BUILD_MODE in [BuildMode.PRODUCE, BuildMode.DEFAULT]:
            for templates, runtimes, run_type in self.run_configs:
                self.current_run_type = run_type
                # We need to manually assign different modified templates here if the speed of light is set,
                # because we run TestConfig constructor only once
                if TestConfig.SPEED_OF_LIGHT:
                    self.templates = templates + runtimes
                    self.runtimes = []
                    self.compile_time_formats = True
                else:
                    self.templates = templates
                    self.runtimes = runtimes
                self.generate_variant_hash()
                self.build_elfs()

        if TestConfig.BUILD_MODE == BuildMode.PRODUCE:
            if last:
                pytest.skip(TestConfig.SKIP_JUST_FOR_COMPILE_MARKER)
            return

        PerfConfig.TEST_COUNTER += 1

        if self.variant_stimuli:
            self.variant_stimuli.write(TestConfig.TENSIX_LOCATION)

        for templates, runtimes, run_type in self.run_configs:
            self.current_run_type = run_type
            # We need to manually assign different modified templates here if the speed of light is set,
            # because we run TestConfig constructor only once
            if TestConfig.SPEED_OF_LIGHT:
                self.templates = templates + runtimes
                self.runtimes = []
                self.compile_time_formats = True
            else:
                self.templates = templates
                self.runtimes = runtimes
            self.generate_variant_hash()

            elf_dir = (
                TestConfig.ARTEFACTS_DIR / self.test_name / self.variant_id / "elf"
            )
            if TestConfig.BUILD_MODE == BuildMode.CONSUME and not elf_dir.is_dir():
                pytest.skip("no ELFs: the compile session did not reach this test")
            components = _CODE_SIZE_COMPONENTS.get(run_type)
            # 4-TRISC tests include SFPU_ISOLATE; L1_TO_L1 code size must count sfpu.elf too.
            if run_type == PerfRunType.L1_TO_L1 and any(
                rt == PerfRunType.SFPU_ISOLATE for _, _, rt in self.run_configs
            ):
                components = ["unpack", "math", "pack", "sfpu"]
            if components is not None:
                code_sizes[run_type] = sum(
                    TestConfig.get_elf_text_size(elf_dir / f"{c}.elf")
                    for c in components
                )
                window_rows += [
                    (
                        run_type.name,
                        c,
                        (
                            window_hash.fingerprint(
                                TestConfig.OBJDUMP, elf_dir / f"{c}.elf"
                            )
                            if window_hash.enabled() and first
                            else ""
                        ),
                    )
                    for c in components
                ]

            variant_raw_data = []
            variant_counter_results = []
            variant_family_results = []
            # The measured launches count TILE_LOOP only: INIT's readout would sit between INIT and TILE_LOOP.
            self.counted_zones = (
                COUNT_TILE_LOOP if TestConfig.ENABLE_PERF_COUNTERS else 0
            )
            for run_index in range(run_count):
                self.write_runtimes_to_L1()
                self.run_elf_files()
                self.wait_for_tensix_operations_finished()

                profiler_data = Profiler.get_data(
                    self.test_name, self.variant_id, TestConfig.TENSIX_LOCATION
                )
                assert_zones_dont_overlap(profiler_data)

                if TestConfig.ENABLE_PERF_COUNTERS:
                    self._read_counters_of_launch(
                        variant_counter_results, run_index, variant_family_results
                    )

                # Tag profiler data with run index for proper L1-to-L1 pairing
                profiler_data.df["run_index"] = run_index
                variant_raw_data.append(profiler_data)

            if TestConfig.ENABLE_PERF_COUNTERS:
                # INIT counts in launches of its own, the same code up to INIT's end; their timing is not used.
                self.counted_zones = COUNT_INIT
                for run_index in range(run_count):
                    self.write_runtimes_to_L1()
                    self.run_elf_files()
                    self.wait_for_tensix_operations_finished()
                    self._read_counters_of_launch(
                        variant_counter_results, run_index, variant_family_results
                    )
            self.counted_zones = 0

            get_stats = Profiler.STATS_FUNCTION[run_type]
            stats_df = get_stats(ProfilerData.concat(variant_raw_data))
            # Both builds record the zones' wall clock; a run without it fails, counters on included.
            PerfConfig._validate_profiler_stats(stats_df, run_type)
            results.append(stats_df)

            if variant_counter_results:
                all_counters = pd.concat(variant_counter_results, ignore_index=True)

                # Read zone names from ELF .perf_counter_meta section
                zone_names = read_perf_zone_names_from_elf(
                    TestConfig.ARTEFACTS_DIR / self.test_name / self.variant_id / "elf"
                )

                computed = compute_metrics(all_counters)

                # Export efficiency metrics (percentages only) to the main CSV
                csv_df = export_metrics(
                    computed,
                    run_type_name=run_type.name,
                    zone_names=zone_names,
                )
                if not csv_df.empty:
                    results.append(csv_df)

                # Export raw counter values to the separate counters CSV
                if (
                    TestConfig.DUMP_PERF_COUNTERS
                    and PerfConfig.COUNTER_REPORT is not None
                ):
                    counter_csv_df = export_counters(
                        pd.concat(
                            [all_counters, *variant_family_results], ignore_index=True
                        ),
                        run_type_name=run_type.name,
                        zone_names=zone_names,
                    )
                    if not counter_csv_df.empty:
                        counter_results_list.append(counter_csv_df)

        # Assemble the per-test report frame (pure — see build_report_frame).
        combined = PerfConfig.build_report_frame(
            results,
            code_sizes,
            self.formats_config,
            self.unpack_to_dest,
            self.dest_acc,
            self.passed_templates,
            self.passed_runtimes,
        )
        perf_report.append(combined, label=self.test_name)
        if first:
            window_hash.write_rows(
                TestConfig.perf_run_dir(),
                self.test_name,
                PerfConfig._build_sweep_frame(
                    code_sizes,
                    self.formats_config,
                    self.unpack_to_dest,
                    self.dest_acc,
                    self.passed_templates,
                    self.passed_runtimes,
                ),
                window_rows,
            )

        # Append raw counter data to the separate counter report
        if counter_results_list and PerfConfig.COUNTER_REPORT is not None:
            counter_run_results = reduce(
                lambda left, right: pd.merge(
                    left, right, on=MARKER, how="outer", validate="1:1"
                ),
                counter_results_list,
            )
            sweep = PerfConfig._build_sweep_frame(
                code_sizes,
                self.formats_config,
                self.unpack_to_dest,
                self.dest_acc,
                self.passed_templates,
                self.passed_runtimes,
            )
            counter_combined = sweep.merge(counter_run_results, how="cross")
            PerfConfig.COUNTER_REPORT.append(counter_combined, label=self.test_name)


def create_test_or_perf_config(
    *,
    is_perf: bool,
    run_types: list[PerfRunType],
    test_config_kwargs: dict,
    boot_mode: BootMode | None = None,
) -> TestConfig:
    """Create the common functional or performance configuration.

    The configuration is returned without running it so callers can apply
    operation-specific format adjustments before execution. ``boot_mode`` is
    functional-only because ``PerfConfig`` owns its fixed performance boot mode.
    """
    if is_perf:
        return PerfConfig(run_types=list(run_types), **test_config_kwargs)

    functional_kwargs = {
        **test_config_kwargs,
        "templates": test_config_kwargs["templates"]
        + [PERF_RUN_TYPE(PerfRunType.L1_TO_L1)],
    }
    if boot_mode is not None:
        functional_kwargs["boot_mode"] = boot_mode

    return TestConfig(**functional_kwargs)


#  Merging a run's shards into one file per architecture.
#  The warehouse loader is one file per run: it replays by RUN_ID, and RUNS
#  carries a single ARCH and RUN_TS. CI produces ten shards on ten machines.

RUN_ID_TEMPLATE = "{pipeline}-{date}-{workflow_run_id}-{arch}"

# The architectures a run Parquet may claim. Anything else is a corrupt or
# hand-edited file, which must not reach the warehouse.
MERGE_ARCHES = ("wormhole", "blackhole", "quasar")


def merged_run_id(*, pipeline, timestamp, workflow_run_id, arch):
    """The run_id one merged file carries. Derived only from the rows.

    No re-run attempt: one workflow run is one run whatever it took to finish,
    so re-running failed shards and re-uploading replays over the partial night
    instead of adding a second one beside it.
    """
    return RUN_ID_TEMPLATE.format(
        pipeline=pipeline,
        date=_date_of(timestamp),
        workflow_run_id=workflow_run_id,
        arch=arch,
    )


def _date_of(timestamp):
    """``2026-09-01T03:53:29+00:00`` -> ``20260901``.

    Falls back to the leading 10 characters if the value is not ISO-8601, so a
    producer that changes format degrades to a readable id instead of raising.
    """
    try:
        return datetime.fromisoformat(timestamp).strftime("%Y%m%d")
    except (TypeError, ValueError):
        return str(timestamp)[:10].replace("-", "")


def workflow_run_id_of(run_id):
    """The workflow run id inside a per-shard run_id.

    ``core._run_id`` writes the run tag, whose first component is
    ``github.run_id`` (``33465181016-wormhole-4`` -> ``33465181016``). Nights
    archived before that change carry the bare workflow id, which is its own
    first component, so one rule covers both.
    """
    return run_id.split("-", 1)[0]


def group_by_arch(paths):
    """Map arch -> its shard paths, reading arch from the rows, not the name.

    The name is a filesystem convention and has been three different things
    across the archive; the column is the same in every file ever written.
    """
    import pyarrow.parquet as pq

    groups = {}
    for path in sorted(paths):
        values = set(pq.read_table(path, columns=["arch"]).column("arch").to_pylist())
        if len(values) != 1:
            raise ValueError(f"{path}: arch is not constant: {sorted(values)}")
        arch = values.pop()
        if arch not in MERGE_ARCHES:
            raise ValueError(
                f"{path}: unknown arch {arch!r}; expected one of {MERGE_ARCHES}"
            )
        groups.setdefault(arch, []).append(path)
    return groups


def merge_run(paths, out_dir, *, prefix="llk_perf_"):
    """Merge shards into one Parquet per arch under ``out_dir``.

    Returns a list of ``{"file", "run_id", "arch", "shards", "rows"}``, one per
    architecture. Raises ValueError if a group's rows disagree on a run column
    that merging does not unify.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    os.makedirs(out_dir, exist_ok=True)
    merged = []
    for arch, group in sorted(group_by_arch(paths).items()):
        tables = [pq.read_table(p) for p in group]
        table = pa.concat_tables(tables, promote_options="permissive")

        constant = {}
        for column in ("commit_sha", "pipeline", "pr_number"):
            values = {v for v in table.column(column).to_pylist() if v is not None}
            if len(values) > 1:
                raise ValueError(
                    f"{arch}: {column} is not constant across shards: "
                    f"{sorted(values)[:5]}"
                )
            constant[column] = values.pop() if values else None

        # Every shard must come from the same workflow run. Two runs of one
        # commit -- a scheduled night and a manual dispatch -- would otherwise
        # merge under whichever shard happened to come first.
        workflow_run_ids = {
            workflow_run_id_of(r) for r in table.column("run_id").to_pylist()
        }
        if len(workflow_run_ids) > 1:
            raise ValueError(
                f"{arch}: shards come from {len(workflow_run_ids)} workflow runs: "
                f"{sorted(workflow_run_ids)[:5]}"
            )

        earliest = min(t for t in table.column("timestamp").to_pylist() if t)
        run_id = merged_run_id(
            pipeline=constant["pipeline"],
            timestamp=earliest,
            workflow_run_id=workflow_run_ids.pop(),
            arch=arch,
        )

        for column, value in (("run_id", run_id), ("timestamp", earliest)):
            table = table.set_column(
                table.schema.get_field_index(column),
                column,
                pa.array([value] * table.num_rows, type=pa.string()),
            )

        name = f"{prefix}{run_id}.parquet"
        pq.write_table(table, os.path.join(out_dir, name), compression="zstd")
        merged.append(
            {
                "file": name,
                "run_id": run_id,
                "arch": arch,
                "shards": len(group),
                "rows": table.num_rows,
            }
        )
    return merged


def merge_main(argv=None):
    """CLI: merge every Parquet under --in-dir into one file per arch in --out-dir."""
    import argparse
    import sys

    ap = argparse.ArgumentParser(description=merge_main.__doc__)
    ap.add_argument(
        "--in-dir", required=True, help="dir of downloaded per-shard artefacts"
    )
    ap.add_argument("--out-dir", required=True, help="dir to write the merged files to")
    ap.add_argument("--prefix", default="llk_perf_", help="uploaded object name prefix")
    a = ap.parse_args(argv)

    paths = sorted(glob.glob(os.path.join(a.in_dir, "**", "*.parquet"), recursive=True))
    if not paths:
        print(f"merge: no Parquet under {a.in_dir!r}", file=sys.stderr)
        return 1
    try:
        merged = merge_run(paths, a.out_dir, prefix=a.prefix)
    except ValueError as e:
        print(f"merge: {e}", file=sys.stderr)
        return 1
    for row in merged:
        print(f"merge: {row['file']} <- {row['shards']} shard(s), {row['rows']} row(s)")
    print(f"merge: {len(paths)} shard file(s) -> {len(merged)} run file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(merge_main())
