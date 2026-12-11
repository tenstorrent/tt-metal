# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device time of Kimi-K3.1's traced media splice on a forward with no images.

Issue #68826 step 1, on the traced path after #69380 (``MediaSpliceBuffers`` / ``splice_media``). One Blackhole p150,
one chip, at the per-chip shape of ``kimi_k3_1_media.json``. Not part of models-unit CI: the file is not in that
list, the test is marked ``perf``, and it skips unless ``-m perf`` is selected.

What is captured, matching ``TtKimiK3Transformer.forward_packed`` (transformer.py, the traced branch that calls
``ttnn.unsqueeze_to_4D(self.embed(token_ids))`` then ``splice_media`` and deallocates the embedding):

* ``embed`` — token embedding alone
* ``embed+splice`` — that embedding plus ``splice_media``, then deallocate the embedding
* ``splice`` — ``splice_media`` alone, reading an embedding already on device

No images are in the measured forward. The buffers are first filled by a packed forward whose every position is an
image (four chunks), then ``stage()`` with no refs, which is ``MediaSpliceBuffers.clear()``. ``clear()`` writes
``is_img`` to zeros and leaves lookup and the table. ``_spliced`` is then false, so another text-only ``stage()``
does not write. Replays do not call ``stage()``. That is the steady state of a text-only replay after a forward
with images. It is not the never-imaged state: lookup stays 1..2560, so the gather does not read row 0.

Nothing on device skips that work. The traced branch calls ``splice_media`` whenever ``traced_media`` is set, and
``splice_media`` always runs ``ttnn.embedding``, ``ttnn.to_layout`` of ``is_img``, and ``ttnn.where``.

Shapes (derived, also checked against the allocated table). ``enable_traced_media`` is called with
``forward_chunks * chunk_size`` (runtime.py). The manifest's budget 10240 and chunk 2560 give 4 chunks and
``s_total`` 10240. SP 4 and TP 4 with ``KimiK3Config.EMB_SIZE`` 7168 put 2560 positions and 1792 columns on each
chip. ``MediaSpliceBuffers`` pads ``s_total // sp + 1`` up to ``ttnn.TILE_SIZE`` (splice.py), which is 2592 rows.
A 1x1 mesh cannot claim SP 4 (the buffers require ``mesh_shape[sp_axis] == sp``), so this test builds those
per-chip tensors directly: ``sp=1``, ``tp=1``, ``hidden=1792``, ``s_total=2560``. The four chunks set that length.
``forward_packed`` splices once over all of it, not once per chunk.

Per-op device time is the realtime profiler (``tt_py_test_utils_common.realtime_profiler_utils``), the same one
``test_mla_perf.py`` uses for a traced forward. It is in a normal build. Do not rebuild with Tracy and do not run
under ``python -m tracy`` or ``run_safe_pytest.sh --profile``: this test does not read that CSV, and
``TT_METAL_STREAMING_PROFILER`` turns the realtime profiler off. Trace replays share a runtime id, so each replay
is its own profiler window (otherwise every replay of an op collapses to one max).

Spread is max minus min. The device sum is the sum of those program durations, not the gaps between them. Host
time is ``execute_trace`` plus ``synchronize_device`` on the same replay. N is 200 after 20 unprofiled warm-ups.
One earlier replay per trace is the bit-exact check, and two profiled replays are discarded so a record still in
flight cannot join the first sample. Neither is in N.

From a checkout built at this commit, with the usual Python env active (``source python_env/bin/activate`` when
that is how this host runs pytest). IOMMU has to be on (Blackhole's realtime profiler needs it). Dispatch stays
on worker cores, the default. Fabric tensix datamover stays off (this test opens the chip with no fabric).

    unset TT_METAL_STREAMING_PROFILER TT_METAL_DEVICE_PROFILER TT_METAL_GTEST_ETH_DISPATCH
    unset TT_METAL_WATCHER TT_METAL_LIGHTWEIGHT_KERNEL_ASSERTS TT_METAL_LLK_ASSERTS
    pytest models/demos/deepseek_v3_d_p/tests/kimi_k3/test_media_splice_text_only_perf.py -m perf -s -v

The pasteable table is between ``BEGIN issue-68826-step1`` and ``END issue-68826-step1``. Bit-exact failure
(embed, embed+splice, and splice must match the token rows) raises before any timing.
"""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import time
from pathlib import Path

import pytest
import torch
from loguru import logger
from ttnn.tools import trace_allocation_tracker

import ttnn
from models.common.utility_functions import is_blackhole, skip_with_llk_assert, skip_with_watcher
from models.demos.common.prefill.media.splice import splice_media
from models.demos.common.prefill.media.stub_keys import stub_media_key
from models.demos.common.prefill.prefill_chunk import MediaRef, PrefillChunk
from models.demos.common.prefill.runners.runner_utils import SP_AXIS, TP_AXIS
from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import KimiK3Config
from models.demos.deepseek_v3_d_p.tests.sparse_mla.sparse_mla_plugin import is_marker_explicitly_selected
from models.demos.deepseek_v3_d_p.tt.kimi_k3.media_splice import KimiMediaSplice
from models.demos.deepseek_v3_d_p.tt.kimi_k3.media_stub_reader import StubEmbeddingReader
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import mesh_shard_dims
from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding
from tt_py_test_utils_common.realtime_profiler_utils import profile_realtime_program, require_realtime_profiler

pytestmark = pytest.mark.perf

WARMUPS = 20
REPLAYS = 200
# Profiled and discarded. Unprofiled warm-ups can still deliver realtime-profiler records into the next window.
DRAIN = 2
RT_TIMEOUT_S = 5.0
# Three live outputs are ~9.2 MB each. embed+splice also holds the gather and the where output together, and the
# earlier captures' outputs are still allocated. 128 MB is that peak with headroom; the vocab table is allocated
# before any capture, so it is not in the trace region.
TRACE_REGION_SIZE = 128 * 1024 * 1024
MANIFEST = Path(__file__).resolve().parents[2] / "tt" / "runners" / "manifests" / "kimi_k3_1_media.json"
REPO = Path(__file__).resolve().parents[5]


@pytest.fixture(autouse=True, scope="module")
def _require_explicit_perf_marker(request):
    if is_marker_explicitly_selected(request.config, "perf"):
        return
    pytest.skip("text-only splice benchmark is opt-in: pytest -m perf (not part of models-unit CI)")


def _production_shape(tile_size: int) -> dict:
    """Per-chip shape of kimi_k3_1_media.json, from the manifest, KimiK3Config, and splice.py's height formula."""
    env = json.loads(MANIFEST.read_text())["env"]
    chunk = int(env["PREFILL_CHUNK_SIZE"])
    budget = int(env["PREFILL_FORWARD_TOKENS_BUDGET"])
    sp = int(env["PREFILL_SP"])
    tp = int(env["PREFILL_TP"])
    forward_chunks = budget // chunk
    s_total = forward_chunks * chunk  # enable_traced_media(forward_chunks * chunk_size)
    s_local = s_total // sp
    hidden = KimiK3Config.EMB_SIZE
    cols = hidden // tp
    # MediaSpliceBuffers: ceil((s_total // sp + 1) / TILE_SIZE) * TILE_SIZE, columns hidden // tp.
    height = math.ceil((s_local + 1) / tile_size) * tile_size
    if (chunk, budget, sp, tp, forward_chunks, s_local, hidden, cols) != (2560, 10240, 4, 4, 4, 2560, 7168, 1792):
        raise AssertionError(
            f"manifest/config no longer match the #68826 per-chip shape "
            f"(chunk={chunk}, budget={budget}, sp={sp}, tp={tp}, chunks={forward_chunks}, "
            f"s_local={s_local}, hidden={hidden}, cols={cols})"
        )
    if height != 2592:
        raise AssertionError(
            f"table height from splice.py is {height} (s_local={s_local}, TILE_SIZE={tile_size}); "
            f"#68826 derived 2592"
        )
    if KimiK3Config.VOCAB_SIZE != 163840:
        raise AssertionError(f"KimiK3Config.VOCAB_SIZE is {KimiK3Config.VOCAB_SIZE}, expected 163840")
    if s_local % tile_size:
        raise AssertionError(f"s_local {s_local} is not a multiple of TILE_SIZE {tile_size}")
    return {
        "chunk": chunk,
        "forward_chunks": forward_chunks,
        "s_total": s_total,
        "s_local": s_local,
        "hidden": hidden,
        "cols": cols,
        "height": height,
        "vocab": KimiK3Config.VOCAB_SIZE,
        "tile_size": tile_size,
        "chunk_local": s_local // forward_chunks,
    }


def _kernel_label(sources) -> str:
    names = []
    for source in sources:
        base = str(source).replace("\\", "/").rsplit("/", 1)[-1]
        if base not in names:
            names.append(base)
    return "+".join(names) if names else "unknown"


def _programs(records) -> list[dict]:
    """One entry per program, first-seen order, duration maxed across chips (one chip here)."""
    order = []
    by_id = {}
    for record in records:
        runtime_id = record["runtime_id"]
        if not runtime_id:
            continue
        slot = by_id.get(runtime_id)
        if slot is None:
            by_id[runtime_id] = len(order)
            order.append({"ns": float(record["duration_ns"]), "kernels": record["kernel_sources"]})
        else:
            order[slot]["ns"] = max(order[slot]["ns"], float(record["duration_ns"]))
    if not order:
        raise AssertionError("realtime profiler returned no programs for a trace replay")
    return order


def _stats(samples_ns: list[float]) -> tuple[float, float, float, float, int]:
    lo, hi = min(samples_ns), max(samples_ns)
    return statistics.median(samples_ns), lo, hi, hi - lo, len(samples_ns)


def _emit(text: str) -> None:
    print(text)
    logger.info(text)


def _assert_bits(name: str, got: torch.Tensor, want: torch.Tensor) -> None:
    if got.shape != want.shape:
        raise AssertionError(f"{name}: shape {tuple(got.shape)} != {tuple(want.shape)}")
    got_bits = got.view(torch.int16).reshape(-1)
    want_bits = want.view(torch.int16).reshape(-1)
    if torch.equal(got_bits, want_bits):
        return
    bad = (got_bits != want_bits).nonzero().flatten()
    index = int(bad[0])
    cols = got.shape[1]
    raise AssertionError(
        f"{name}: {int(bad.numel())} of {int(got_bits.numel())} bf16 values differ; "
        f"first flat index {index} (row {index // cols}, col {index % cols})"
    )


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class _Bench:
    """One chip, production per-chip tensors, three traces, post-clear buffer state."""

    def __init__(self, mesh_device):
        shape = tuple(mesh_device.shape)
        if shape != (1, 1):
            raise AssertionError(f"benchmark is one chip, mesh is {shape}")
        self.mesh = mesh_device
        self.spec = _production_shape(ttnn.TILE_SIZE)
        self.s_local = self.spec["s_local"]
        self.cols = self.spec["cols"]
        self.height = self.spec["height"]
        self.tids: list = []
        self.outs: dict[str, ttnn.Tensor] = {}
        self.ids = None
        self.precomputed = None
        self.embed = None
        self.splice = None
        self.reader = None
        self.programs = None
        self.lookup_min = None
        self.lookup_max = None
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        for tid in self.tids:
            ttnn.release_trace(self.mesh, tid)
        if self.splice is not None and self.splice.buffers is not None:
            self.splice.release()
        for tensor in list(self.outs.values()):
            ttnn.deallocate(tensor)
        for tensor in (self.precomputed, self.ids):
            if tensor is not None:
                ttnn.deallocate(tensor)
        if self.embed is not None:
            ttnn.deallocate(self.embed.weight)
        if self.reader is not None:
            self.reader.close()

    def _read_bf16(self, tensor) -> torch.Tensor:
        got = ttnn.to_torch(tensor, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0))
        if got.numel() != self.s_local * self.cols:
            raise AssertionError(f"readback numel {got.numel()} shape {tuple(got.shape)}")
        return got.reshape(self.s_local, self.cols).to(torch.bfloat16)

    def _read_int(self, tensor) -> torch.Tensor:
        got = ttnn.to_torch(tensor, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0))
        return got.reshape(-1).to(torch.int64)

    def _embed(self):
        # forward_packed: ttnn.unsqueeze_to_4D(self.embed(token_ids))
        return ttnn.unsqueeze_to_4D(self.embed(self.ids))

    def _embed_and_splice(self):
        hidden = self._embed()
        embedded, hidden = hidden, splice_media(hidden, self.splice.buffers)
        ttnn.deallocate(embedded)
        return hidden

    def _splice(self):
        return splice_media(self.precomputed, self.splice.buffers)

    def _capture_fns(self):
        return (
            ("embed", self._embed),
            ("embed+splice", self._embed_and_splice),
            ("splice", self._splice),
        )

    def prepare(self, want: torch.Tensor) -> None:
        """Stage a full-image forward, clear(), compile, and keep the token rows for splice-alone.

        The caller enables the program cache before any device op, so this compile is cached.
        """
        if self.ids is None or self.embed is None:
            raise AssertionError("set ids and embed before prepare()")
        n = self.spec["forward_chunks"]
        chunk_local = self.spec["chunk_local"]
        chunks = [PrefillChunk(0, k * chunk_local, (k + 1) * chunk_local) for k in range(n)]
        refs = [MediaRef(k, k * chunk_local, (k + 1) * chunk_local, stub_media_key(chunk_local, k)) for k in range(n)]
        self.reader = StubEmbeddingReader(self.cols)
        self.splice = KimiMediaSplice(
            self.mesh,
            hidden=self.cols,
            sp=1,
            mesh_shape=(1, 1),
            sp_axis=SP_AXIS,
            tp_axis=TP_AXIS,
            reader=self.reader,
            s_total=self.s_local,
        )
        table = self.splice.buffers.table
        table_shape = tuple(int(v) for v in table.shape)
        if table_shape != (1, self.height, self.cols):
            raise AssertionError(f"table shape {table_shape} != (1, {self.height}, {self.cols})")

        self.splice.stage(chunks, refs)
        ttnn.synchronize_device(self.mesh)
        is_img = self._read_int(self.splice.buffers.is_img)
        lookup_before = self._read_int(self.splice.buffers.lookup)
        if int((is_img != 0).sum()) != self.s_local or lookup_before.numel() != self.s_local:
            raise AssertionError(
                f"image stage: is_img nonzero {int((is_img != 0).sum())}, lookup numel {lookup_before.numel()}, "
                f"expected {self.s_local}"
            )
        self.splice.stage(chunks, ())  # text-only: clear()
        ttnn.synchronize_device(self.mesh)
        is_img = self._read_int(self.splice.buffers.is_img)
        lookup = self._read_int(self.splice.buffers.lookup)
        if int((is_img != 0).sum()) != 0:
            raise AssertionError(f"clear() left {(is_img != 0).sum().item()} nonzero is_img values")
        if not torch.equal(lookup, lookup_before):
            raise AssertionError("clear() rewrote lookup; #69380 leaves the previous image's lookup in place")
        if int(lookup.min()) != 1 or int(lookup.max()) != self.s_local:
            raise AssertionError(
                f"lookup after clear() is min {int(lookup.min())} max {int(lookup.max())}, "
                f"expected 1..{self.s_local} (every position still names an image slot, not row 0)"
            )
        if self.splice.buffers._spliced:
            raise AssertionError("clear() left _spliced set, so the next text-only stage() would write is_img again")
        self.lookup_min, self.lookup_max = int(lookup.min()), int(lookup.max())

        self.precomputed = self._embed()
        ttnn.synchronize_device(self.mesh)
        _assert_bits("token embedding (eager, before capture)", self._read_bf16(self.precomputed), want)
        for name, fn in self._capture_fns():
            if name == "embed":
                continue  # already compiled above; its output is precomputed
            ttnn.deallocate(fn())
        ttnn.synchronize_device(self.mesh)
        self.programs = self.mesh.num_program_cache_entries()

    def capture(self) -> None:
        # Later captures allocate while earlier traces are live. Replays can overwrite those outputs.
        # Each bit-exact read is taken immediately after its own replay. Inputs were allocated before this.
        with trace_allocation_tracker.corruptible_allocation_scope(self.mesh):
            for name, fn in self._capture_fns():
                tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
                try:
                    out = fn()
                finally:
                    ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
                self.tids.append(tid)
                self.outs[name] = out
        ttnn.synchronize_device(self.mesh)
        got = self.mesh.num_program_cache_entries()
        if got != self.programs:
            raise AssertionError(f"a capture compiled a program ({self.programs} -> {got})")

    def _replay(self, tid) -> int:
        t0 = time.perf_counter_ns()
        ttnn.execute_trace(self.mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(self.mesh)
        return time.perf_counter_ns() - t0

    def check_bits(self, want: torch.Tensor) -> None:
        """Replay each trace once and require its output to match the token rows bit for bit."""
        _assert_bits("precomputed embedding still matches before replays", self._read_bf16(self.precomputed), want)
        for tid, (name, _fn) in zip(self.tids, self._capture_fns(), strict=True):
            self._replay(tid)
            _assert_bits(f"{name} replay", self._read_bf16(self.outs[name]), want)

    def _profile_once(self, tid):
        host_ns, records = profile_realtime_program(
            self.mesh, lambda: self._replay(tid), collect_all=True, record_timeout_seconds=RT_TIMEOUT_S
        )
        return host_ns, _programs(records)

    def measure(self) -> dict[str, dict]:
        require_realtime_profiler(
            "this benchmark. Needs Blackhole with IOMMU on, WORKER dispatch "
            "(TT_METAL_GTEST_ETH_DISPATCH unset), fabric tensix datamover off, and "
            "TT_METAL_STREAMING_PROFILER / TT_METAL_DEVICE_PROFILER unset. "
            "The device log line 'Real-time profiler disabled' names which check failed"
        )
        measured = {}
        for tid, (name, _fn) in zip(self.tids, self._capture_fns(), strict=True):
            for _ in range(WARMUPS):
                self._replay(tid)
            for _ in range(DRAIN):
                self._profile_once(tid)
            if self.mesh.num_program_cache_entries() != self.programs:
                raise AssertionError("a warm-up compiled a program")
            labels = None
            hosts: list[int] = []
            columns: list[list[float]] = []
            for i in range(REPLAYS):
                host_ns, programs = self._profile_once(tid)
                labs = [_kernel_label(p["kernels"]) for p in programs]
                if labels is None:
                    labels = labs
                    columns = [[] for _ in labs]
                elif labs != labels:
                    raise AssertionError(f"{name} replay {i} programs {labs} != first replay {labels}")
                hosts.append(host_ns)
                for column, program in zip(columns, programs, strict=True):
                    column.append(program["ns"])
            # One duration per replay: the sum of that replay's programs. A single program must not go through
            # sum() on the bare float zip would yield.
            sums = [sum(column[i] for column in columns) for i in range(REPLAYS)]
            measured[name] = {"labels": labels, "hosts": hosts, "columns": columns, "sums": sums}
        if self.mesh.num_program_cache_entries() != self.programs:
            raise AssertionError("a measured replay compiled a program")
        return measured


def _row(trace: str, seq: str, program: str, samples_ns: list[float]) -> str:
    med, lo, hi, spread, n = _stats(samples_ns)
    return (
        f"{trace:<14}{seq:>5}  {program:<56}{n:>6}"
        f"{med / 1e3:12.1f}{lo / 1e3:11.1f}{hi / 1e3:11.1f}{spread / 1e3:12.1f}"
    )


def _report(spec: dict, bench: _Bench, measured: dict[str, dict], head: str) -> str:
    act = spec["s_local"] * spec["cols"] * 2
    table = spec["height"] * spec["cols"] * 2
    lines = [
        "BEGIN issue-68826-step1",
        f"commit {head}  mesh 1x1  Blackhole  realtime profiler  N={REPLAYS} after {WARMUPS} unprofiled warm-ups",
        (
            f"per chip: {spec['s_local']} x {spec['cols']} bf16  table {spec['height']} x {spec['cols']} "
            f"({table / 1e6:.2f} MB)  activation {act / 1e6:.2f} MB  vocab {spec['vocab']}  "
            f"TILE_SIZE {spec['tile_size']}"
        ),
        (
            f"production: {spec['forward_chunks']} chunks x {spec['chunk']} tokens, s_total {spec['s_total']}, "
            f"SP4 TP4 hidden {spec['hidden']} -> {spec['s_local']} positions x {spec['cols']} cols on one chip. "
            "One splice over that whole forward, not one per chunk."
        ),
        (
            "state: full-image forward (every position, four chunks) then stage() with no refs -> clear(). "
            f"is_img all zeros. lookup still {bench.lookup_min}..{bench.lookup_max} (not row 0); "
            "table still holds those rows. _spliced is false, so a later text-only stage() does not write. "
            "Replays do not call stage() or copy new token ids."
        ),
        (
            "still runs per replay: splice_media's ttnn.embedding(lookup, table), ttnn.to_layout(is_img), "
            "ttnn.where. The embed traces also run the token embedding (ttnn.minimum + ttnn.embedding). "
            "No device op returns early when is_img is zero. clear() is not in the trace."
        ),
        "spread_us = max_us - min_us. device sum = sum of program kernel times, excluding gaps between programs.",
        "host = execute_trace + synchronize_device on that replay (includes a little profiler-callback time).",
        f"{'trace':<14}{'seq':>5}  {'program':<56}{'N':>6}{'median_us':>12}{'min_us':>11}{'max_us':>11}{'spread_us':>12}",
    ]
    for name, data in measured.items():
        for seq, (label, column) in enumerate(zip(data["labels"], data["columns"], strict=True)):
            lines.append(_row(name, str(seq), label, column))
        lines.append(_row(name, "-", "device sum", data["sums"]))
        lines.append(_row(name, "-", "host wall", [float(v) for v in data["hosts"]]))
    lines.append("summary median ms (device sum is kernel time only; host is the replay wall clock):")
    for name, data in measured.items():
        dev = statistics.median(data["sums"]) / 1e6
        host = statistics.median(data["hosts"]) / 1e6
        lines.append(f"  {name:<14} device-sum {dev:8.3f}   host {host:8.3f}")
    lines.append("END issue-68826-step1")
    return "\n".join(lines)


def _token_rows(spec: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Token ids 0..s_local-1, the vocab table, and the bf16 rows the embedding must return. Other rows stay zero.

    The full ``[vocab, cols]`` table is still allocated, so the on-device weight matches the per-chip
    production tensor. Each looked-up row is the constant bf16(position + 1), which is not an image row.
    """
    s_local, cols, vocab = spec["s_local"], spec["cols"], spec["vocab"]
    ids = torch.arange(s_local, dtype=torch.int32)
    weight = torch.zeros(vocab, cols, dtype=torch.bfloat16)
    weight[:s_local] = torch.arange(1, s_local + 1, dtype=torch.float32).to(torch.bfloat16).unsqueeze(1)
    want = weight[:s_local].contiguous()
    if not bool((want.view(torch.int16) != 0).any()):
        raise AssertionError("host embedding reference is all zeros")
    return ids, weight, want


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": None, "trace_region_size": TRACE_REGION_SIZE}],
    indirect=True,
)
@skip_with_watcher("Unset TT_METAL_WATCHER and TT_METAL_LIGHTWEIGHT_KERNEL_ASSERTS; they perturb kernel time.")
@skip_with_llk_assert("Unset TT_METAL_LLK_ASSERTS; it perturbs kernel time.")
@pytest.mark.timeout(0)
def test_traced_splice_text_only_device_time(mesh_device):
    if not is_blackhole():
        pytest.skip("issue #68826 step 1 measures a Blackhole p150")
    mesh_device.enable_program_cache()
    ids, weight, want = _token_rows(_production_shape(ttnn.TILE_SIZE))
    bench = _Bench(mesh_device)
    try:
        bench.ids = ttnn.from_torch(
            ids.reshape(1, 1, -1),
            device=mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(1, 1), dims=mesh_shard_dims(0, SP_AXIS)),
        )
        bench.embed = TtParallelEmbedding(
            mesh_device,
            vocab_size=bench.spec["vocab"],
            emb_dim=bench.cols,
            torch_weight=weight,
            sp_axis=SP_AXIS,
            tp_axis=TP_AXIS,
        )
        del weight
        bench.prepare(want)
        bench.capture()
        bench.check_bits(want)
        _emit(
            f"bit-exact ok: embed, embed+splice, and splice match the token rows. "
            f"lookup after clear() is {bench.lookup_min}..{bench.lookup_max}, is_img is zero, "
            f"table {bench.height}x{bench.cols}"
        )
        measured = bench.measure()
        _emit(_report(bench.spec, bench, measured, _git_head()))
    finally:
        bench.release()
