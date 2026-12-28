# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 prefill of all 78 layers over two Wormhole Galaxies, real weights and real text: time and accuracy against
prompt length. The two hosts are the ranks of one tt-run job:

    PEER_IP=... models/experimental/glm53/demo/run_multihost_decode.sh --prefill

The model is a pipeline of stages, each with a run of layers, and a prompt goes through it in chunks: stage s is on chunk
n while stage s - 1 is on chunk n + 1. GLM53_PREFILL_STAGES picks the layout:

* 8: a stage is one 8-chip column (TP8). Every chip holds all of a chunk's tokens and an eighth of their hidden size, and
  32 of the 256 experts, so no token moves between chips to reach an expert. Four stages a Galaxy, in column order on
  rank 0 and in reverse on rank 1: the stages on either side of the Galaxies' boundary are on the same column, which is
  what the cables join.
* 2: a stage is a Galaxy (SP8 x TP4).

A chunk's activation goes to the next stage chip to chip. When that stage starts on a layer that reuses an earlier
layer's indexer top-k, those indices follow. A prompt's time runs from a barrier, with the tokens still on the host, to
the last stage's chips going idle after the last chunk: no final norm or LM head.

Then GLM53_PIPELINE_PROMPTS prompts of the longest length run back to back, and the real-time profiler splits each
stage's device time (ACTIVITY lines) into the model's programs, waiting in the send or receive for another stage, and
gaps with no program running.

With 8 stages, every stage's chunk is recorded once, its receive and send included, and replayed for each chunk, so the
host does not dispatch the ops one by one. GLM53_PREFILL_TRACE=0 turns that off (1 turns it on for 2 stages, untested).

In one process, without tt-run, only the first Galaxy's stages run: a check that needs no second host.
"""

import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_wormhole_b0
from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_y_device_params
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import mesh_shard_dims
from models.demos.deepseek_v3_d_p.utils.sub_device_trace import CapturedCall
from models.demos.deepseek_v3_d_p.utils.test_utils import WH_WORKER_L1_SIZE
from models.experimental.glm53.tests.prefill.test_prefill_lengths import (
    CACHE_LEN,
    CHUNK,
    LENGTHS,
    MESH,
    REPEATS,
    prompt,
    score,
)

LAYERS = GLM53Config.NUM_LAYERS
STAGES = int(os.environ.get("GLM53_PREFILL_STAGES", 8))
STARTS = os.environ.get("GLM53_PREFILL_STARTS")  # every stage's first layer, "0,40"; the default balances the stages
PROMPTS = int(os.environ.get("GLM53_PIPELINE_PROMPTS", 3))  # back to back, for the activity of the stages
SAVE = os.environ.get("GLM53_LENGTHS_DIR")  # the last rank writes each prompt's last hidden states here, on its host
TEXT_ROWS = 5120  # tokens an accuracy line covers, whatever the chunk (GLM53_PREFILL_CHUNK)
TRACE = os.environ.get("GLM53_PREFILL_TRACE", "1" if STAGES == 8 else "0") == "1"
TRACE_REGION = int(os.environ.get("GLM53_PREFILL_TRACE_MB", 32)) << 20 if TRACE else 0
SOCKET_BYTES = 2048  # send_direct_async writes the pages straight to the output; the FIFO carries only its handshake
assert STAGES in (2, 8)
# fabric links a direction: with 8 stages no token moves between chips to an expert, and dispatch has cores for 2 of the 4
LINKS = int(os.environ.get("GLM53_PREFILL_LINKS", 4 if STAGES == 8 else 2))
STAGE_MESH, SP_AXIS, DIMS = ((8, 1), 1, (3, 2)) if STAGES == 8 else (MESH, 0, (2, 3))
# ms a layer at TP8, halfway through a 64k-token prompt (profile_prefill_layers.py): with its own indexer, whose top-k
# grows with the context, or reusing one
DENSE_MS, OWN_INDEXER_MS, SHARED_MS = 54, 71, 51


def balanced_starts():
    """First layers of STAGES runs of layers that minimize the slowest run."""
    kinds = GLM53Config.indexer_types()
    cost = [
        DENSE_MS if i < GLM53Config.NUM_DENSE_LAYERS else OWN_INDEXER_MS if kinds[i] == "full" else SHARED_MS
        for i in range(LAYERS)
    ]
    best = {LAYERS: (0, ())}  # first layer -> (slowest stage from here on, their starts)
    for _ in range(STAGES):
        best = {
            a: min((max(sum(cost[a:b]), slowest), (a, *starts)) for b, (slowest, starts) in best.items() if b > a)
            for a in range(LAYERS)
            if any(b > a for b in best)
        }
    return list(best[0][1])


def boundary_config(ranks=None):
    """The socket between two stages, chip c to chip c."""
    cores = ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1)
    connections = [
        ttnn.SocketConnection(*(ttnn.MeshCoreCoord(c, core) for core in cores))
        for c in ttnn.MeshCoordinateRange(ttnn.MeshShape(*STAGE_MESH))
    ]
    memory = ttnn.SocketMemoryConfig(ttnn.BufferType.L1, SOCKET_BYTES)
    if ranks is None:
        return ttnn.SocketConfig(connections, memory)
    return ttnn.SocketConfig(connections, memory, sender_rank=ranks[0], receiver_rank=ranks[1])


def activity(records):
    """Per chip, ms from its first program to its last: {"total", "model", "transfer", "gap"} averaged over the chips,
    and the transfers' own durations on chip 0. records: (chip, is a send or receive, start, end, GHz)."""
    chips = {}
    for chip, transfer, start, end, ghz in records:
        chips.setdefault(chip, []).append((start / ghz / 1e6, end / ghz / 1e6, transfer))
    parts, transfers = [], []
    for chip, programs in sorted(chips.items()):
        programs.sort()
        model = moved = gap = 0.0
        last = programs[0][0]
        for start, end, transfer in programs:
            gap += max(0.0, start - last)
            took = max(0.0, end - max(start, last))
            if transfer:
                moved += took
                if chip == min(chips):
                    transfers.append(took)
            else:
                model += took
            last = max(last, end)
        parts.append((last - programs[0][0], model, moved, gap))
    return dict(zip(("total", "model", "transfer", "gap"), (statistics.mean(p) for p in zip(*parts)))), transfers


class Stage:
    """One stage: its mesh, its layers, and its ends of the sockets to its neighbours (None at the pipeline's ends)."""

    def __init__(self, index, mesh, first_layer, layers, last):
        self.index, self.mesh, self.first_layer, self.layers = index, mesh, first_layer, layers
        self.first, self.last = index == 0, last
        kinds = GLM53Config.indexer_types()
        self.takes_indices = kinds[first_layer] == "shared"
        self.gives_indices = not last and kinds[first_layer + layers] == "shared"
        self.rx = self.tx = None
        self.composer = ttnn.ConcatMesh2dToTensor(mesh, dims=DIMS, mesh_shape=STAGE_MESH)
        self.mapper = ttnn.ShardTensor2dMesh(mesh, dims=DIMS, mesh_shape=STAGE_MESH)
        tp = STAGE_MESH[1 - SP_AXIS]
        self.activation = (
            ttnn.Shape([1, 1, CHUNK // STAGE_MESH[SP_AXIS], GLM53Config.EMB_SIZE // tp]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
        )
        self.indices = (
            ttnn.Shape([1, 1, CHUNK // mesh.get_num_devices(), GLM53Config.INDEX_TOPK]),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
        )

    def receive(self, spec, x=None):
        x = ttnn.empty(*spec, self.mesh, ttnn.DRAM_MEMORY_CONFIG) if x is None else x
        ttnn.experimental.recv_direct_async(x, self.rx)
        return x

    def send(self, x):
        ttnn.experimental.send_direct_async(x, self.tx)

    def host_rows(self, spec, seed):
        """Seeded rows for the link check: the same on every rank."""
        shape = [n * m for n, m in zip(spec[0], (1, 1, STAGE_MESH[DIMS.index(2)], STAGE_MESH[DIMS.index(3)]))]
        g = torch.Generator().manual_seed(seed)
        if spec[1] == ttnn.uint32:
            return torch.randint(0, CACHE_LEN, shape, generator=g)
        return torch.randn(shape, generator=g).to(torch.bfloat16)

    def build(self, adapter, hf_config):
        params = PrefillRunParams(
            mesh_shape=STAGE_MESH,
            sp_axis=SP_AXIS,
            tp_axis=1 - SP_AXIS,
            num_layers=self.layers,
            first_layer_idx=self.first_layer,
            is_first_rank=self.first,
            is_last_rank=self.last,
            max_seq_len=CACHE_LEN,
            chunk_size=CHUNK,
            num_users=1,
            capacity_factor=8,
            num_links=LINKS,
            gate_mode_name=adapter.default_gate_mode,
            kv_only_last_layer=False,
            weight_cache_path=adapter.weight_cache_path(STAGE_MESH, SP_AXIS),
            tp_shard_kv=True,
            overlap_shared_expert_with_dispatch=False,
            use_trace=TRACE,
        )
        self.caches = adapter.allocate_kv_cache(mesh_device=self.mesh, hf_config=hf_config, params=params)
        self.runtime = adapter.build_runtime(mesh_device=self.mesh, hf_config=hf_config, params=params)
        assert self.runtime.receives_indexer_indices == self.takes_indices
        if not self.last:
            assert self.runtime.forwards_indexer_indices == self.gives_indices
        if self.takes_indices:
            assert tuple(self.runtime.indexer_indices_shape()) == tuple(self.indices[0])

    def compile_trace(self):
        """Allocates what the trace reads and writes at fixed addresses, and compiles the stage's programs."""
        if self.last:  # the forward returns nothing here: keep the last layer's output for the accuracy
            self.hidden = ttnn.empty(*self.activation, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
            last_layer = self.first_layer + self.layers - 1
            self.runtime._on_layer_hidden = lambda i, h: ttnn.copy(h, self.hidden) if i == last_layer else None
        self.runtime.compile(self.caches)
        self.input, self.input_indices = self.runtime.claim_persistent_input(), None
        if self.takes_indices:
            like = ttnn.empty(*self.indices, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
            (self.input_indices,) = self.runtime.claim_persistent_extras([like])
            ttnn.deallocate(like)

    def receive_inputs(self):
        self.receive(self.activation, self.input)
        if self.takes_indices:
            self.receive(self.indices, self.input_indices)

    def send_outputs(self, out):
        self.send(out)
        if self.gives_indices:  # they stay in a buffer of the model's
            self.send(self.runtime.outbound_indexer_indices)

    def warm_links(self):
        """The transfers on the trace's own buffers, once: a capture cannot compile a program."""
        if self.tx is not None:
            out, metadata = self.runtime.send_warmup_inputs((0, 0, CHUNK))
            self.send_outputs(out)
            ttnn.deallocate(out)
            ttnn.deallocate(metadata)
        if self.rx is not None:
            self.receive_inputs()

    def capture(self):
        self.runtime.capture_trace(self.caches)
        self.receive_trace, self.send_trace = CapturedCall(self.mesh), CapturedCall(self.mesh)
        if self.rx is not None:
            self.receive_trace.capture(self.receive_inputs)
        if not self.last:
            self.hidden = self.runtime.trace_output
        if self.tx is not None:
            self.send_trace.capture(lambda: self.send_outputs(self.hidden))

    def release(self):
        self.receive_trace.release()
        self.send_trace.release()
        self.runtime.release_trace()

    def to_host(self, hidden):
        return ttnn.to_torch(hidden, mesh_composer=self.composer)[0, 0].to(torch.bfloat16)

    def chunk(self, ids, start, end, capture=None):
        """Enqueues one chunk: receive, this stage's layers, send. Its hidden states are appended to capture."""
        tokens = ids[start:end] + [0] * (start + CHUNK - end) if self.first else None
        if TRACE:
            if self.first:
                rows = torch.tensor(tokens).reshape(STAGE_MESH[SP_AXIS], 1, -1)
                mapper = ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=STAGE_MESH, dims=mesh_shard_dims(0, SP_AXIS))
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(rows, dtype=ttnn.uint32, mesh_mapper=mapper), self.input
                )
            else:
                self.receive_trace.replay()
            self.runtime.prefill_chunk(
                self.input,
                self.caches,
                slot_id=0,
                actual_start=start,
                actual_end=end,
                indexer_indices=self.input_indices,
                sync=False,
            )
            if self.tx is not None:
                self.send_trace.replay()
            if capture is not None:
                capture.append(self.to_host(self.hidden))
            return
        x = self.runtime.make_chunk_input(tokens) if self.first else self.receive(self.activation)
        indices = self.receive(self.indices) if self.takes_indices else None
        out = self.runtime.prefill_chunk(
            x, self.caches, slot_id=0, actual_start=start, actual_end=end, indexer_indices=indices
        )
        if self.tx is not None:
            self.send_outputs(out)
        if out is not None:
            if capture is not None:
                capture.append(self.to_host(out))
            ttnn.deallocate(out)
        if indices is not None and indices.is_allocated():
            ttnn.deallocate(indices)


def build_stages(mesh_device, rank, ranks):
    """This rank's stages, joined to each other and to the other rank's."""
    starts = [int(n) for n in STARTS.split(",")] if STARTS else balanced_starts()
    assert len(starts) == STAGES and starts[0] == 0 and starts == sorted(set(starts))
    ends = starts[1:] + [LAYERS]
    if STAGES == 8:
        meshes = mesh_device.create_submeshes(ttnn.MeshShape(*STAGE_MESH))
        meshes = meshes[::-1] if rank % 2 else meshes
    else:
        meshes = [mesh_device]
    base = rank * len(meshes)
    stages = [
        Stage(base + i, m, starts[base + i], ends[base + i] - starts[base + i], base + i == STAGES - 1)
        for i, m in enumerate(meshes)
    ]
    for a, b in zip(stages, stages[1:]):
        a.tx, b.rx = ttnn.create_socket_pair(a.mesh, b.mesh, boundary_config())
    if rank > 0:
        stages[0].rx = ttnn.MeshSocket(stages[0].mesh, boundary_config((rank - 1, rank)))
    if rank < ranks - 1:
        stages[-1].tx = ttnn.MeshSocket(stages[-1].mesh, boundary_config((rank, rank + 1)))
    return stages


def check_links(stages):
    """Seeded rows must cross every boundary exactly."""
    for seed, name in enumerate(("activation", "indices")):
        for _ in range(2):  # the first compiles
            ttnn.distributed_context_barrier() if ttnn.using_distributed_env() else None
            t0 = time.perf_counter()
            got = []
            for s in stages:
                spec = getattr(s, name)
                if s.tx is not None:
                    rows = s.host_rows(spec, seed)
                    x = ttnn.from_torch(rows, dtype=spec[1], layout=spec[2], device=s.mesh, mesh_mapper=s.mapper)
                    s.send(x)
                    ttnn.deallocate(x)
                if s.rx is not None:
                    got.append((s, s.receive(spec)))
            for s, x in got:
                back = ttnn.to_torch(x, mesh_composer=s.composer)
                want = s.host_rows(getattr(s, name), seed)
                assert torch.equal(back.to(want.dtype), want), f"stage {s.index}: the {name} changed on the way"
                ttnn.deallocate(x)
            for s in stages:
                ttnn.synchronize_device(s.mesh)
        logger.info(f"LINK stages {[s.index for s in stages]}: {name} ok, {(time.perf_counter() - t0) * 1000:.0f} ms")


@pytest.mark.skipif(not is_wormhole_b0(), reason="the glm_5_3_wh adapter")
@pytest.mark.timeout(0)
@pytest.mark.parametrize("mesh_device", [MESH], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [
        # Rings on the 8-chip axis only: the Galaxies' 4-chip axis has no wrap cables. (The single-Galaxy tests ask for
        # both, and the control plane falls back to this one; a two-mesh descriptor has no fallback.)
        torus_y_device_params(
            fabric_payload_size=GLM53Config.FABRIC_PAYLOAD_SIZE,
            worker_l1_size=WH_WORKER_L1_SIZE,
            l1_small_size=GLM53Config.L1_SMALL_SIZE,
            trace_region_size=TRACE_REGION,
        )
    ],
    indirect=True,
)
def test_prefill_pipeline(mesh_device):
    distributed = ttnn.using_distributed_env()
    rank, ranks = (
        (int(ttnn.distributed_context_get_rank()), int(ttnn.distributed_context_get_size())) if distributed else (0, 1)
    )
    assert not distributed or ranks == 2
    stages = build_stages(mesh_device, rank, ranks)
    check_links(stages)

    ids = prompt(max(LENGTHS))
    adapter = get_adapter("glm_5_3_wh")
    hf_config = adapter.load_hf_config()
    hf_config.max_seq_len = CACHE_LEN
    hf_config.mla_row_attention = os.environ.get("GLM53_PREFILL_ROW_ATTENTION", "1" if STAGES == 8 else "0") == "1"
    hf_config.mla_ccl_num_links = LINKS
    for s in stages:
        s.build(adapter, hf_config)
        logger.info(f"READY rank {rank} stage {s.index}: layers {s.first_layer}-{s.first_layer + s.layers - 1}")
    if TRACE:
        for step in (Stage.compile_trace, Stage.warm_links, Stage.capture):
            for s in stages:
                step(s)
    try:
        measure(stages, rank, distributed, ids)
    finally:
        if TRACE:
            for s in stages:
                s.release()


def measure(stages, rank, distributed, ids):
    last = stages[-1].last
    last_layer = stages[-1].first_layer + stages[-1].layers - 1

    def synchronize():
        for s in stages:
            ttnn.synchronize_device(s.mesh)

    def run(length, capture=None, prompts=1):
        """Prompts of one length back to back; returns ms from the barrier to this rank's chips going idle, and to its
        last program being enqueued."""

        def tap(layer, h):
            if layer == last_layer:
                capture.append(stages[-1].to_host(h))

        if last and not TRACE:  # the last stage's forward returns nothing
            stages[-1].runtime._on_layer_hidden = tap if capture is not None else None
        chunks = [(start, min(start + CHUNK, length)) for start in range(0, length, CHUNK)] * prompts
        synchronize()
        if distributed:
            ttnn.distributed_context_barrier()
        t0 = time.perf_counter()
        # One thread feeds all of this rank's stages, in the order they run: a stage's chunk is enqueued with the later
        # chunks that the stages before it work on meanwhile, so a full queue never holds up a stage that has room.
        for step in range(len(chunks) + len(stages) - 1):
            for i, s in enumerate(stages):
                if 0 <= step - i < len(chunks):
                    s.chunk(ids, *chunks[step - i], capture=capture if s is stages[-1] else None)
        enqueued = (time.perf_counter() - t0) * 1000
        synchronize()
        return (time.perf_counter() - t0) * 1000, enqueued

    def programs():
        return sum(s.mesh.num_program_cache_entries() for s in stages)

    final = {}
    for length in sorted(LENGTHS, reverse=True):
        captured = []
        run(length, captured)  # also compiles
        if last or not distributed:
            final[length] = torch.cat(captured)[:length]
            assert torch.isfinite(final[length].float()).all(), f"{length} tokens: non-finite output"
            if SAVE:
                os.makedirs(SAVE, exist_ok=True)
                torch.save(final[length].clone(), f"{SAVE}/pipeline_{last_layer}_{length}.pt")
        compiled = programs()
        times, enqueued = zip(*(run(length) for _ in range(REPEATS)))
        assert programs() == compiled, "a timed pass compiled programs"
        ms = statistics.median(times)
        logger.info(
            f"PIPELINE rank {rank} {length}: {ms:.0f} ms ({min(times):.0f}-{max(times):.0f}), "
            f"{length / ms * 1000:.0f} tokens/s; enqueued in {statistics.median(enqueued):.0f} ms"
        )

    records, dropped = [], 0

    def on_batch(batch):
        nonlocal dropped
        dropped += batch.dropped
        for r in batch.records:
            transfer = any("send_recv_async" in s for s in r.kernel_sources)
            records.append((r.chip_id, transfer, r.start_timestamp, r.end_timestamp, r.frequency))

    if PROMPTS:
        length = max(LENGTHS)
        handle = ttnn.device.RegisterProgramRealtimeProfilerCallback(on_batch)
        ms, _ = run(length, prompts=PROMPTS)
        n = -1
        while n != len(records):  # drain
            n = len(records)
            time.sleep(1)
        ttnn.device.UnregisterProgramRealtimeProfilerCallback(handle)
        logger.info(
            f"BACK-TO-BACK rank {rank}: {PROMPTS} x {length} tokens in {ms:.0f} ms, "
            f"{PROMPTS * length / ms * 1000:.0f} tokens/s; dropped {dropped}"
        )
        for s in stages:
            chips = set(s.mesh.get_device_ids())
            parts, transfers = activity([r for r in records if r[0] in chips])
            logger.info(
                f"ACTIVITY stage {s.index}: device ms "
                + ", ".join(f"{k} {v:.0f}" for k, v in parts.items())
                + f"; transfers {[round(t) for t in transfers]}"
            )

    if last:
        torch.set_num_threads(os.cpu_count() // 2)  # MPI leaves a rank one thread
        picks, logprobs = score(final[max(LENGTHS)], ids)
        right = (picks[:-1] == torch.tensor(ids[1:])).float()
        for start in range(0, max(LENGTHS) - 1, TEXT_ROWS):
            s = slice(start, start + TEXT_ROWS)
            logger.info(
                f"TEXT {start}-{min(start + TEXT_ROWS, max(LENGTHS))}: next-token accuracy {right[s].mean():.4f} "
                f"loss {-logprobs[:-1][s].mean():.4f}"
            )
        for length, h in sorted(final.items()):
            got, _ = score(h, ids[:length])
            same = (got == picks[:length]).float().mean()
            logger.info(
                f"TOKENS {length}: {same:.4f} agree with the longest run, last {got[-1]} vs {picks[length - 1]}"
            )
    if distributed:
        ttnn.distributed_context_barrier()
