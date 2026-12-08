# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import functools
import re
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar

import numpy as np
import pandas as pd
from ttexalens.tt_exalens_lib import read_words_from_device

from .chip_architecture import ChipArchitecture, get_chip_architecture
from .llk_params import PerfRunType
from .perf.schema import (
    MARKER,
    MEAN,
    NON_RENDEZVOUS_MARKERS,
    STD,
    stat_column,
    stat_prefix,
)
from .test_config import TestConfig


@dataclass
class ProfilerFullMarker:
    marker: str
    file: str
    line: int
    id: int


class ProfilerData:
    """
    Used to query the underlying Pandas DataFrame

    All queries are applied to the underlying DataFrame lazily, when the user requests the DataFrame

    There are two views of the underlying DataFrame:
    - The raw event view (self.raw()), which is meant to make manipulation in code easier
    - The profiler view (self.frame()), which is meant to improve readability when manually reviewing the data

    The underlying data is stored in the raw event view, so requesting the profiler view has slight overhead

    The raw event view:
    - Has three entry types: TIMESTAMP, ZONE_START, ZONE_END
    - Data from each thead is concatenated together (all UNPACK -> MATH -> PACK)
    - Each ZONE_START entry is immediately followed by its corresponding ZONE_END entry.
    - There is no "duration" column included.

    The profiler view:
    - Has two entry types: TIMESTAMP, ZONE
    - Entries are ordered by timestamp, even across threads
    - There is a "duration" column included.
    - The TIMESTAMP entries have duration = pd.NA
    - The ZONE entries have duration = ZONE_END - ZONE_START
    - The ZONE entries have timestamp = ZONE_START
    """

    @staticmethod
    def concat(runs: list["ProfilerData"]) -> "ProfilerData":
        raw_data = [run.raw() for run in runs]
        return ProfilerData(pd.concat(raw_data, ignore_index=True))

    def __init__(self, df: pd.DataFrame, mask: pd.Series | None = None):
        self.df = df
        self.mask = mask if mask is not None else pd.Series(True, index=df.index)

    def _apply_mask(self):
        self.df = self.df[self.mask]
        self.mask = pd.Series(True, index=self.df.index)

    def _assert_zones_valid(
        self, start_entries: pd.DataFrame, end_entries: pd.DataFrame
    ) -> None:
        """
        Verify that the start and end entries are in the correct order
        """

        if len(start_entries) != len(end_entries):
            raise AssertionError("Number of start and end entries do not match")

        start_entries = start_entries[["thread", "marker_id"]].reset_index(drop=True)
        end_entries = end_entries[["thread", "marker_id"]].reset_index(drop=True)

        if not start_entries.equals(end_entries):
            raise AssertionError("Zone START and END entries don't match")

    def raw(self) -> pd.DataFrame:
        """Returns the raw event view of the underlying data"""

        # Apply the mask to the underlying DataFrame
        self._apply_mask()

        start_entries = self.df[self.df["type"] == "ZONE_START"]
        end_entries = self.df[self.df["type"] == "ZONE_END"]

        self._assert_zones_valid(start_entries, end_entries)

        return self.df

    def _post_profiler_view(self) -> pd.DataFrame:
        """
        Returns the profiler view of the underlying data

        This view consists of TIMESTAMP and ZONE entries
        """

        timestamp_entries = self.df[self.df["type"] == "TIMESTAMP"].copy()
        timestamp_entries["duration"] = pd.NA

        start_entries = self.df[self.df["type"] == "ZONE_START"].reset_index(drop=True)
        end_entries = self.df[self.df["type"] == "ZONE_END"].reset_index(drop=True)

        self._assert_zones_valid(start_entries, end_entries)

        zone_entries = start_entries.copy()

        zone_entries["type"] = "ZONE"
        zone_entries["duration"] = end_entries["timestamp"] - start_entries["timestamp"]

        result = (
            pd.concat([timestamp_entries, zone_entries], ignore_index=True)
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

        return result[
            [
                "thread",
                "type",
                MARKER,
                "timestamp",
                "duration",
                "data",
                "marker_id",
                "file",
                "line",
            ]
        ]

    def frame(self) -> pd.DataFrame:
        """Return the underlying DataFrame while"""

        # Apply the mask to the underlying DataFrame
        self._apply_mask()

        return self._post_profiler_view()

    # Filter by thread
    def unpack(self) -> "ProfilerData":
        """Filter: Unpack thread data"""
        return ProfilerData(self.df, self.mask & (self.df["thread"] == "unpack"))

    def math(self) -> "ProfilerData":
        """Filter: Math thread data"""
        return ProfilerData(self.df, self.mask & (self.df["thread"] == "math"))

    def pack(self) -> "ProfilerData":
        """Filter: Pack thread data"""
        return ProfilerData(self.df, self.mask & (self.df["thread"] == "pack"))

    def sfpu(self) -> "ProfilerData":
        """Filter: SFPU thread data"""
        return ProfilerData(self.df, self.mask & (self.df["thread"] == "sfpu"))

    # Filter by type
    def zones(self) -> "ProfilerData":
        """Filter: Profiler zones"""
        zone_filter = (self.df["type"] == "ZONE_START") | (
            self.df["type"] == "ZONE_END"
        )
        return ProfilerData(self.df, self.mask & zone_filter)

    def timestamps(self) -> "ProfilerData":
        """Filter: Profiler timestamps"""
        return ProfilerData(self.df, self.mask & (self.df["type"] == "TIMESTAMP"))

    # Filter by marker
    def marker(self, marker: str) -> "ProfilerData":
        """Filter: Marker"""
        return ProfilerData(self.df, self.mask & (self.df[MARKER] == marker))

    def __str__(self):
        return f"{self.raw()}"


def _stats_timings(perf_data: pd.DataFrame) -> pd.DataFrame:
    # don't aggregate marker column
    timings = perf_data.columns.drop(MARKER)
    result = perf_data.groupby(MARKER, as_index=False)[timings].agg(["mean", "std"])

    columns = [MARKER]
    columns += [stat_column(col, stat) for col in timings for stat in (MEAN, STD)]

    result.columns = columns

    # std is undefined for a single sample, so with the default run_count=1 every
    # marker has one observation and the std(...) columns come back entirely NaN.
    # Drop those all-empty std(...) columns so single-run reports don't carry
    # structurally empty data; tests that repeat measurements (run_count>=2) keep
    # their populated std columns untouched.
    empty_std_columns = [
        col
        for col in result.columns
        if col.startswith(stat_prefix(STD)) and result[col].isna().all()
    ]
    if empty_std_columns:
        result = result.drop(columns=empty_std_columns)

    return result


def _sfpu_has_compute_zones(raw_data: pd.DataFrame) -> bool:
    # Real 4-TRISC kernels and sfpu_stub.h emit INIT/TILE_LOOP on SFPU
    # (trisc.cpp still emits KERNEL, which alone must not switch aggregation).
    return bool(
        (
            (raw_data["thread"] == "sfpu")
            & raw_data[MARKER].isin(("INIT", "TILE_LOOP"))
        ).any()
    )


FPU_THREADS = ("unpack", "math", "pack")

# Bump when a Quasar timing definition changes. Reports carry it, so runs that measured the
# zones differently are never compared. Reports without the column count as version 1.
QUASAR_ACCOUNTING_VERSION = 2

SFPU_STUB_FILE = "sfpu_stub.h"


def _sfpu_is_stub(raw_data: pd.DataFrame) -> bool:
    # sfpu_stub.h only mirrors the other threads' zones; its thread does none of the op's work.
    return bool(
        (
            (raw_data["thread"] == "sfpu")
            & raw_data["file"].astype(str).str.endswith(SFPU_STUB_FILE)
        ).any()
    )


def _work_window(begin, finish, others, marker, run_index):
    """Widen per-zone [begin, finish] to every work thread that opened the zone. ``others`` maps a
    thread to its (starts, ends) timestamps; a thread with the zone must have one per zone.
    """
    for thread, (starts, ends) in others.items():
        if len(starts) == 0 and len(ends) == 0:
            continue
        if len(starts) != len(begin) or len(ends) != len(begin):
            raise ValueError(
                f"Every thread that opens a zone must open it as often as unpack for L1_TO_L1 "
                f"(marker={marker}, run_index={run_index}, thread={thread}, "
                f"starts={len(starts)}, ends={len(ends)}, unpack_count={len(begin)})"
            )
        begin = np.minimum(begin, starts)
        finish = np.maximum(finish, ends)
    return finish - begin


def _unpaired_zone_span(
    group: pd.DataFrame, threads: tuple[str, ...], marker, run_index
) -> tuple[np.ndarray, np.ndarray] | None:
    """Earliest start and latest end, per occurrence, over the given threads that record the zone.

    A zone opened with bare ZONE_SCOPED (UNINIT) exists only on the threads that have something to
    measure, so there may be no unpack start or pack end to pair. None when none of the threads has it.
    """
    starts, ends = [], []
    # thread is categorical: observed=True skips the empty categories, which would
    # otherwise count as threads with zero entries.
    for _, zones in group[group["thread"].isin(threads)].groupby(
        "thread", observed=True
    ):
        starts.append(zones[zones["type"] == "ZONE_START"]["timestamp"].to_numpy())
        ends.append(zones[zones["type"] == "ZONE_END"]["timestamp"].to_numpy())
    if not starts:
        return None
    if len({len(entries) for entries in starts + ends}) != 1:
        raise ValueError(
            f"Zone start and end counts must match on every thread that records it "
            f"(marker={marker}, run_index={run_index})"
        )
    return np.min(starts, axis=0), np.max(ends, axis=0)


def _stats_l1_to_l1(data: ProfilerData) -> pd.DataFrame:
    raw_data = data.zones().raw()

    if raw_data.empty:
        return pd.DataFrame()

    # Validate that run_index has been explicitly set
    if raw_data["run_index"].isna().any():
        raise ValueError(
            "run_index must be explicitly set before computing L1-to-L1 stats. "
            "Set profiler_data.df['run_index'] = <run_number> after collecting data."
        )

    if _sfpu_has_compute_zones(raw_data):
        return _stats_l1_to_l1_four_trisc(raw_data)

    markers = raw_data[MARKER].to_numpy(dtype=object)
    runs = raw_data["run_index"].to_numpy(dtype=np.int64)
    threads = raw_data["thread"].to_numpy(dtype=object)
    types = raw_data["type"].to_numpy(dtype=object)
    stamps = raw_data["timestamp"].to_numpy()
    is_start = (threads == "unpack") & (types == "ZONE_START")
    is_end = (threads == "pack") & (types == "ZONE_END")
    starts = {t: (threads == t) & (types == "ZONE_START") for t in FPU_THREADS}
    ends = {t: (threads == t) & (types == "ZONE_END") for t in FPU_THREADS}
    # Quasar only. On Blackhole and Wormhole pack opens zones before unpack, so this window would add that skew,
    # and their INIT tail after pack stays uncounted.
    work_window = get_chip_architecture() == ChipArchitecture.QUASAR

    timing_markers, timing_values = [], []
    for marker, run_index in sorted(set(zip(markers, runs))):
        group = (markers == marker) & (runs == run_index)
        unpack_start = np.flatnonzero(group & is_start)
        pack_end = np.flatnonzero(group & is_end)

        if marker in NON_RENDEZVOUS_MARKERS and (
            len(unpack_start) == 0 or len(pack_end) == 0
        ):
            span = _unpaired_zone_span(
                raw_data[group], ("unpack", "math", "pack"), marker, run_index
            )
            if span is not None:
                timing_markers += [marker] * len(span[0])
                timing_values.append(span[1] - span[0])
                continue

        if len(unpack_start) == 0 or len(pack_end) == 0:
            raise ValueError(
                f"Zone must be captured on both unpack and pack for L1_TO_L1 to work properly "
                f"(marker={marker}, run_index={run_index})"
            )

        if len(unpack_start) != len(pack_end):
            raise ValueError(
                f"Unpack and pack must be paired properly for L1_TO_L1 to work properly "
                f"(marker={marker}, run_index={run_index}, "
                f"unpack_count={len(unpack_start)}, pack_count={len(pack_end)})"
            )

        timing_markers += [marker] * len(unpack_start)
        if not work_window:
            timing_values.append(stamps[pack_end] - stamps[unpack_start])
            continue

        # The zone lasts until its last thread closes it: math or unpack can close after pack.
        others = {
            t: (
                stamps[np.flatnonzero(group & starts[t])],
                stamps[np.flatnonzero(group & ends[t])],
            )
            for t in FPU_THREADS
        }
        timing_values.append(
            _work_window(
                stamps[unpack_start], stamps[pack_end], others, marker, run_index
            )
        )

    return _stats_timings(
        pd.DataFrame(
            {
                MARKER: timing_markers,
                PerfRunType.L1_TO_L1.name: np.concatenate(timing_values),
            }
        )
    )


def _parallel_zone_entries(
    group: pd.DataFrame, thread: str, entry_type: str
) -> pd.DataFrame:
    return group[
        (group["thread"] == thread) & (group["type"] == entry_type)
    ].reset_index(drop=True)


def _stats_l1_to_l1_four_trisc(raw_data: pd.DataFrame) -> pd.DataFrame:
    prefix = PerfRunType.L1_TO_L1.name
    work_threads = FPU_THREADS if _sfpu_is_stub(raw_data) else FPU_THREADS + ("sfpu",)
    timings = []
    for (marker, run_index), group in raw_data.groupby([MARKER, "run_index"]):
        fpu_start = _parallel_zone_entries(group, "unpack", "ZONE_START")
        fpu_end = _parallel_zone_entries(group, "pack", "ZONE_END")
        sfpu_start = _parallel_zone_entries(group, "sfpu", "ZONE_START")
        sfpu_end = _parallel_zone_entries(group, "sfpu", "ZONE_END")

        counts = {
            "fpu_start": len(fpu_start),
            "fpu_end": len(fpu_end),
            "sfpu_start": len(sfpu_start),
            "sfpu_end": len(sfpu_end),
        }
        if marker in NON_RENDEZVOUS_MARKERS and 0 in counts.values():
            fpu_span = _unpaired_zone_span(
                group, ("unpack", "math", "pack"), marker, run_index
            )
            sfpu_span = _unpaired_zone_span(group, ("sfpu",), marker, run_index)
            spans = [s for s in (fpu_span, sfpu_span) if s is not None]
            if spans:
                overall_start = np.min([s[0] for s in spans], axis=0)
                overall_end = np.max([s[1] for s in spans], axis=0)
                nan = np.full(len(overall_start), np.nan)
                timings.append(
                    pd.DataFrame(
                        {
                            MARKER: marker,
                            f"{prefix}[FPU]": (
                                nan if fpu_span is None else fpu_span[1] - fpu_span[0]
                            ),
                            f"{prefix}[SFPU]": (
                                nan
                                if sfpu_span is None
                                else sfpu_span[1] - sfpu_span[0]
                            ),
                            prefix: overall_end - overall_start,
                        }
                    )
                )
                continue

        if not counts["fpu_start"] or len(set(counts.values())) != 1:
            raise ValueError(
                "FPU and SFPU zones must be present and paired for "
                f"4-TRISC L1_TO_L1 (marker={marker}, run_index={run_index}, "
                f"counts={counts})"
            )

        fpu_duration = fpu_end["timestamp"] - fpu_start["timestamp"]
        sfpu_duration = sfpu_end["timestamp"] - sfpu_start["timestamp"]
        others = {
            t: (
                _parallel_zone_entries(group, t, "ZONE_START")["timestamp"].to_numpy(),
                _parallel_zone_entries(group, t, "ZONE_END")["timestamp"].to_numpy(),
            )
            for t in work_threads
        }
        overall = _work_window(
            fpu_start["timestamp"].to_numpy(),
            fpu_end["timestamp"].to_numpy(),
            others,
            marker,
            run_index,
        )

        timings.append(
            pd.DataFrame(
                {
                    MARKER: marker,
                    f"{prefix}[FPU]": fpu_duration,
                    f"{prefix}[SFPU]": sfpu_duration,
                    prefix: overall,
                }
            )
        )

    return _stats_timings(pd.concat(timings, ignore_index=True))


def _stats_thread(stat: str, raw_thread: pd.DataFrame) -> pd.DataFrame:
    if raw_thread.empty:
        return pd.DataFrame()

    types = raw_thread["type"].to_numpy(dtype=object)
    start_entries = np.flatnonzero(types == "ZONE_START")
    end_entries = np.flatnonzero(types == "ZONE_END")

    if len(start_entries) != len(end_entries):
        raise ValueError(
            f"Mismatched start/end zones: {len(start_entries)} != {len(end_entries)}"
        )

    stamps = raw_thread["timestamp"].to_numpy()
    timings = pd.DataFrame(
        {
            MARKER: raw_thread[MARKER].array[start_entries],
            stat: stamps[end_entries] - stamps[start_entries],
        }
    )

    return _stats_timings(timings)


def _stats_unpack_isolate(data: ProfilerData) -> pd.DataFrame:
    return _stats_thread(PerfRunType.UNPACK_ISOLATE.name, data.unpack().raw())


def _stats_math_isolate(data: ProfilerData) -> pd.DataFrame:
    return _stats_thread(PerfRunType.MATH_ISOLATE.name, data.math().raw())


def _stats_pack_isolate(data: ProfilerData) -> pd.DataFrame:
    return _stats_thread(PerfRunType.PACK_ISOLATE.name, data.pack().raw())


def _stats_sfpu_isolate(data: ProfilerData) -> pd.DataFrame:
    return _stats_thread(PerfRunType.SFPU_ISOLATE.name, data.sfpu().raw())


class EntryType(Enum):
    TIMESTAMP = 0b1000
    TIMESTAMP_DATA = 0b1001
    ZONE_START = 0b1010
    ZONE_END = 0b1011


class Profiler:
    # === STATIC VARIABLES ===

    TEST_COUNTER: ClassVar[int] = 0

    META_PATTERN = re.compile(
        r"(?P<full_marker>LLK_PROFILER:(?P<file>[^:]+):(?P<line>\d+):(?P<marker>[^']+))",
    )

    # === Bit masks ===
    ENTRY_TYPE_SHAMT = 28
    ENTRY_ID_SHAMT = ENTRY_TYPE_SHAMT - 16

    ENTRY_TYPE_MASK = 0xF << ENTRY_TYPE_SHAMT
    ENTRY_ID_MASK = 0xFFFF << ENTRY_ID_SHAMT
    ENTRY_TIME_HIGH_MASK = 0xFFF

    ENTRY_EXISTS_BIT = 0b1000 << ENTRY_TYPE_SHAMT

    # === Stats functions ===
    STATS_FUNCTION = {
        PerfRunType.L1_TO_L1: _stats_l1_to_l1,
        PerfRunType.UNPACK_ISOLATE: _stats_unpack_isolate,
        PerfRunType.MATH_ISOLATE: _stats_math_isolate,
        PerfRunType.PACK_ISOLATE: _stats_pack_isolate,
        PerfRunType.SFPU_ISOLATE: _stats_sfpu_isolate,
    }
    SUPPORTED_RUNS = STATS_FUNCTION.keys()

    @staticmethod
    def _hash_meta(s: str) -> int:
        hash32 = 2166136261
        for c in s.encode("ascii"):
            hash32 ^= c
            hash32 = (
                hash32 * 16777619
            ) & 0xFFFFFFFF  # simulate 32-bit unsigned overflow
        return (hash32 ^ (hash32 >> 16)) & 0xFFFF  # fold to 16 bits

    @staticmethod
    def _assert_no_collision(messages, message):
        # Two zones with the same name in the same file are one stat to the report (it groups by name and a
        # zone is paired by its id order), so the 16-bit id they share, e.g. a fused pipeline's per-stage
        # TILE_LOOP, is harmless. Different names would be merged silently, so those still fail.
        existing = messages.get(message.id)
        if existing is not None and (
            existing.marker != message.marker or existing.file != message.file
        ):
            raise AssertionError(f'Hash collision between "{message}" and "{existing}"')

    @staticmethod
    def _parse_meta(meta: str):
        if expr := Profiler.META_PATTERN.search(meta):
            groups = expr.groupdict()
            return ProfilerFullMarker(
                marker=groups["marker"],
                file=groups["file"],
                line=int(groups["line"]),
                id=Profiler._hash_meta(groups["full_marker"]),
            )
        else:
            return None

    @staticmethod
    @functools.cache
    def _get_meta(testname: str, variant_id: str) -> dict[id, ProfilerFullMarker]:
        profiler_data_dir = TestConfig.PROFILER_META / testname / variant_id
        metadata = {}
        for thread in TestConfig.KERNEL_COMPONENTS:
            file = profiler_data_dir / f"{thread}.meta.bin"
            if not file.exists():
                continue
            with open(file, "rb") as f:
                binary = f.read()
                strings = [s.decode("ascii") for s in binary.split(b"\0")]
                for s in strings:
                    if marker := Profiler._parse_meta(s):
                        Profiler._assert_no_collision(metadata, marker)
                        metadata.setdefault(marker.id, marker)

        return metadata

    @staticmethod
    def _get_marker_id(
        metadata: dict, marker_name: str, file_suffix: str, line: int
    ) -> int:
        """Look up marker ID from metadata by marker name, file suffix, and line number.
        This provides stable marker ID lookup regardless of build environment paths."""
        for marker in metadata.values():
            if (
                marker.marker == marker_name
                and marker.file.endswith(file_suffix)
                and marker.line == line
            ):
                return marker.id
        raise ValueError(
            f"Marker '{marker_name}' not found in metadata (file ending with '{file_suffix}', line {line})"
        )

    @staticmethod
    def _dataframe(rows: list[dict] | None = None) -> pd.DataFrame:
        # Define the schema
        schema = {
            "run_index": "Int32",  # nullable int for multi-run L1-to-L1 pairing
            "thread": pd.CategoricalDtype(categories=TestConfig.KERNEL_COMPONENTS),
            "type": pd.CategoricalDtype(
                categories=["TIMESTAMP", "ZONE_START", "ZONE_END"]
            ),
            MARKER: "string",
            "timestamp": "int64",
            "data": "Int64",  # nullable
            "marker_id": "int32",
            "file": "string",
            "line": "int32",
        }

        return pd.DataFrame(rows or [], columns=schema.keys()).astype(schema)

    @staticmethod
    def _parse_buffers(buffers: list, profiler_meta: dict) -> pd.DataFrame:
        marker_rows = []
        # Parse each thread and append to the DataFrame
        for thread, buffer in zip(TestConfig.KERNEL_COMPONENTS, buffers):
            marker_rows.extend(Profiler._parse_thread(thread, buffer, profiler_meta))

        df = Profiler._dataframe(marker_rows)
        return ProfilerData(df)

    @staticmethod
    def _parse_thread(thread, words, profiler_meta) -> list[dict]:
        rows = []
        # A zone writes its ZONE_START and ZONE_END together at scope exit, so a start is always closed by the next entry.
        open_zone = None

        word_stream = iter(words)
        for word in word_stream:
            if not (word & Profiler.ENTRY_EXISTS_BIT):
                break

            type = (word & Profiler.ENTRY_TYPE_MASK) >> Profiler.ENTRY_TYPE_SHAMT
            marker_id = (word & Profiler.ENTRY_ID_MASK) >> Profiler.ENTRY_ID_SHAMT

            try:
                marker = profiler_meta[marker_id]
            except KeyError:
                raise AssertionError(
                    f"Marker with ID {marker_id} not found in profiler metadata"
                )

            timestamp_high = word & Profiler.ENTRY_TIME_HIGH_MASK
            timestamp_low = next(word_stream)
            timestamp = (timestamp_high << 32) | timestamp_low

            match EntryType(type):
                case EntryType.TIMESTAMP:
                    rows.append(
                        Profiler._row(thread, "TIMESTAMP", marker, timestamp, pd.NA)
                    )

                case EntryType.TIMESTAMP_DATA:
                    data_high = next(word_stream)
                    data_low = next(word_stream)
                    data = (data_high << 32) | data_low
                    rows.append(
                        Profiler._row(thread, "TIMESTAMP", marker, timestamp, data)
                    )

                case EntryType.ZONE_START:
                    if open_zone is not None:
                        raise ValueError(
                            f"ZONE_START for marker '{marker.marker}' (id={marker_id}) "
                            f"on thread '{thread}' follows ZONE_START '{open_zone[MARKER]}' "
                            f"(id={open_zone['marker_id']}) with no ZONE_END between them. "
                            f"Possible buffer corruption."
                        )
                    open_zone = Profiler._row(
                        thread, "ZONE_START", marker, timestamp, pd.NA
                    )

                case EntryType.ZONE_END:
                    if open_zone is None:
                        raise ValueError(
                            f"ZONE_END for marker '{marker.marker}' (id={marker_id}) "
                            f"on thread '{thread}' at timestamp {timestamp} has no "
                            f"matching ZONE_START. Possible buffer corruption."
                        )
                    if open_zone["marker_id"] != marker.id:
                        raise ValueError(
                            f"ZONE_END marker '{marker.marker}' (id={marker.id}) "
                            f"does not match ZONE_START marker "
                            f"'{open_zone[MARKER]}' (id={open_zone['marker_id']}) "
                            f"on thread '{thread}'. Possible buffer corruption."
                        )
                    rows.append(open_zone)
                    rows.append(
                        Profiler._row(thread, "ZONE_END", marker, timestamp, pd.NA)
                    )
                    open_zone = None

        return rows

    @staticmethod
    def _row(thread, type, marker, timestamp, data) -> dict:
        return {
            "thread": thread,
            "type": type,
            MARKER: marker.marker,
            "timestamp": timestamp,
            "data": data,
            "marker_id": marker.id,
            "file": marker.file,
            "line": marker.line,
        }

    @staticmethod
    def get_data(
        test_name: str, variant_id: str, location: str = "0,0"
    ) -> pd.DataFrame:
        meta = Profiler._get_meta(test_name, variant_id)
        buffer_data = [
            read_words_from_device(
                addr=buffer_address,
                word_count=TestConfig.THREAD_PERFORMANCE_DATA_BUFFER_LENGTH,
                location=location,
            )
            for buffer_address in TestConfig.THREAD_PERFORMANCE_DATA_BUFFER
        ]

        return Profiler._parse_buffers(buffer_data, meta)
