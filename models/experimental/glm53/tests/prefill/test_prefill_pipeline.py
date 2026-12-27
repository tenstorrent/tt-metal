# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 prefill of all 78 layers over two Wormhole Galaxies, real weights and real text: time and accuracy against
prompt length. The two hosts are the ranks of one tt-run job:

    PEER_IP=... models/experimental/glm53/demo/run_multihost_decode.sh --prefill

Rank 0 runs layers 0-39 and sends each chunk's activation, chip to chip, to rank 1, which runs layers 40-77. The ranks
overlap: rank 0 is on chunk n + 1 while rank 1 is on chunk n. When rank 1's first layer reuses an earlier layer's
indexer top-k (GLM53_PREFILL_SPLIT), those indices follow the activation. A prompt's time runs from a barrier, with the tokens still
on the host, to rank 1's device going idle after the last chunk: no final norm or LM head.

Then GLM53_PIPELINE_PROMPTS prompts of the longest length run back to back, and the real-time profiler splits each
rank's device time (ACTIVITY lines) into the model's programs, waiting in the send or receive for the other rank, and
gaps with no program running.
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
from models.demos.deepseek_v3_d_p.utils.test_utils import WH_WORKER_L1_SIZE
from models.experimental.glm53.tests.prefill.test_prefill_lengths import (
    CACHE_LEN,
    CHUNK,
    LENGTHS,
    LINKS,
    MESH,
    REPEATS,
    prompt,
    score,
)

SPLIT = int(os.environ.get("GLM53_PREFILL_SPLIT", 40))  # rank 1's first layer
LAYERS = int(os.environ.get("GLM53_PREFILL_LAYERS", GLM53Config.NUM_LAYERS))
PROMPTS = int(os.environ.get("GLM53_PIPELINE_PROMPTS", 3))  # back to back, for the activity of the two ranks
SAVE = os.environ.get("GLM53_LENGTHS_DIR")  # rank 1 writes each prompt's last hidden states here, on its host
SOCKET_BYTES = 2048  # send_direct_async writes the pages straight to the output; the FIFO carries only its handshake


def activation_socket(mesh):
    """This rank's end of the socket from rank 0 to rank 1, chip c to chip c."""
    cores = ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1)
    connections = [
        ttnn.SocketConnection(*(ttnn.MeshCoreCoord(c, core) for core in cores))
        for c in ttnn.MeshCoordinateRange(mesh.shape)
    ]
    memory = ttnn.SocketMemoryConfig(ttnn.BufferType.L1, SOCKET_BYTES)
    return ttnn.MeshSocket(mesh, ttnn.SocketConfig(connections, memory, sender_rank=0, receiver_rank=1))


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


@pytest.mark.skipif(not is_wormhole_b0(), reason="the glm_5_3_wh adapter")
@pytest.mark.skipif(not ttnn.using_distributed_env(), reason="needs a two-rank tt-run job")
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
        )
    ],
    indirect=True,
)
def test_prefill_pipeline(mesh_device):
    rank = int(ttnn.distributed_context_get_rank())
    assert int(ttnn.distributed_context_get_size()) == 2
    first = rank == 0
    socket = activation_socket(mesh_device)

    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=(2, 3), mesh_shape=MESH)
    hidden_size = GLM53Config.EMB_SIZE
    shape = ttnn.Shape([1, 1, CHUNK // MESH[0], hidden_size // MESH[1]])

    indices_shape = ttnn.Shape([1, 1, CHUNK // mesh_device.get_num_devices(), GLM53Config.INDEX_TOPK])
    pass_indices = GLM53Config.indexer_types()[SPLIT] == "shared"

    def receive(shape=shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
        x = ttnn.empty(shape, dtype, layout, mesh_device, ttnn.DRAM_MEMORY_CONFIG)
        ttnn.experimental.recv_direct_async(x, socket)
        return x

    # The link by itself first: seeded rows must arrive exactly
    rows = torch.randn(1, 1, CHUNK, hidden_size, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    if first:
        mapper = ttnn.ShardTensor2dMesh(mesh_device, dims=(2, 3), mesh_shape=MESH)
        x = ttnn.from_torch(rows, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device, mesh_mapper=mapper)
    for i in range(3):
        ttnn.distributed_context_barrier()
        t0 = time.perf_counter()
        if first:
            ttnn.experimental.send_direct_async(x, socket)
        else:
            x = receive()
        ttnn.synchronize_device(mesh_device)
        logger.info(f"LINK rank {rank}: one chunk's activation in {(time.perf_counter() - t0) * 1000:.1f} ms")
        if not first:
            assert torch.equal(ttnn.to_torch(x, mesh_composer=composer), rows), "the activation changed on the way"
            ttnn.deallocate(x)
    if first:
        ttnn.deallocate(x)
    if pass_indices:
        rows = torch.randint(
            0,
            CACHE_LEN,
            (1, 1, CHUNK // MESH[1], MESH[1] * GLM53Config.INDEX_TOPK),
            generator=torch.Generator().manual_seed(1),
        )
        if first:
            x = ttnn.from_torch(
                rows, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, mesh_mapper=mapper
            )
            ttnn.experimental.send_direct_async(x, socket)
            ttnn.synchronize_device(mesh_device)
        else:
            x = receive(indices_shape, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            got = ttnn.to_torch(x, mesh_composer=composer).long()
            assert torch.equal(got, rows), "the indices changed on the way"
        ttnn.deallocate(x)
        logger.info(f"LINK rank {rank}: indices ok")

    ids = prompt(max(LENGTHS))
    adapter = get_adapter("glm_5_3_wh")
    hf_config = adapter.load_hf_config()
    hf_config.max_seq_len = CACHE_LEN
    hf_config.mla_ccl_num_links = LINKS
    params = PrefillRunParams(
        mesh_shape=MESH,
        num_layers=SPLIT if first else LAYERS - SPLIT,
        first_layer_idx=0 if first else SPLIT,
        is_first_rank=first,
        is_last_rank=not first,
        max_seq_len=CACHE_LEN,
        chunk_size=CHUNK,
        num_users=1,
        capacity_factor=8,
        num_links=LINKS,
        gate_mode_name=adapter.default_gate_mode,
        kv_only_last_layer=False,
        weight_cache_path=adapter.weight_cache_path(MESH),
        tp_shard_kv=True,
        overlap_shared_expert_with_dispatch=False,
    )
    caches = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)
    runtime = adapter.build_runtime(mesh_device=mesh_device, hf_config=hf_config, params=params)
    if pass_indices:
        assert runtime.forwards_indexer_indices if first else runtime.receives_indexer_indices
        assert tuple(runtime.indexer_indices_shape()) == tuple(indices_shape)
    logger.info(f"READY rank {rank}")

    def run(length, capture=None, prompts=1):
        """Prompts of one length back to back on this rank; returns ms from the barrier to this rank's device going idle."""

        def tap(layer, h):
            if layer == LAYERS - 1:
                capture.append(ttnn.to_torch(h, mesh_composer=composer)[0, 0].to(torch.bfloat16))

        runtime._on_layer_hidden = tap if capture is not None else None
        ttnn.synchronize_device(mesh_device)
        ttnn.distributed_context_barrier()
        t0 = time.perf_counter()
        for start in list(range(0, length, CHUNK)) * prompts:
            end = min(start + CHUNK, length)
            x = runtime.make_chunk_input(ids[start:end] + [0] * (start + CHUNK - end)) if first else receive()
            indices = None
            if pass_indices and not first:
                indices = receive(indices_shape, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            out = runtime.prefill_chunk(
                x, caches, slot_id=0, actual_start=start, actual_end=end, indexer_indices=indices
            )
            if first:
                ttnn.experimental.send_direct_async(out, socket)
                ttnn.deallocate(out)
                if pass_indices:  # they stay in a buffer of the model's
                    ttnn.experimental.send_direct_async(runtime.outbound_indexer_indices, socket)
            elif indices is not None and indices.is_allocated():
                ttnn.deallocate(indices)
        ttnn.synchronize_device(mesh_device)
        return (time.perf_counter() - t0) * 1000

    final = {}
    for length in sorted(LENGTHS, reverse=True):
        captured = []
        run(length, captured)  # also compiles
        if not first:
            final[length] = torch.cat(captured)[:length]
            assert torch.isfinite(final[length].float()).all(), f"{length} tokens: non-finite output"
            if SAVE:
                os.makedirs(SAVE, exist_ok=True)
                torch.save(final[length].clone(), f"{SAVE}/pipeline_{LAYERS - 1}_{length}.pt")
        programs = mesh_device.num_program_cache_entries()
        times = [run(length) for _ in range(REPEATS)]
        assert mesh_device.num_program_cache_entries() == programs, "a timed pass compiled programs"
        ms = statistics.median(times)
        logger.info(
            f"PIPELINE rank {rank} {length}: {ms:.0f} ms ({min(times):.0f}-{max(times):.0f}), "
            f"{length / ms * 1000:.0f} tokens/s"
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
        ms = run(length, prompts=PROMPTS)
        n = -1
        while n != len(records):  # drain
            n = len(records)
            time.sleep(1)
        ttnn.device.UnregisterProgramRealtimeProfilerCallback(handle)
        parts, transfers = activity(records)
        logger.info(
            f"ACTIVITY rank {rank}: {PROMPTS} x {length} tokens in {ms:.0f} ms, {PROMPTS * length / ms * 1000:.0f} "
            f"tokens/s; device ms " + ", ".join(f"{k} {v:.0f}" for k, v in parts.items()) + f"; dropped {dropped}"
        )
        logger.info(f"TRANSFERS rank {rank}: {[round(t) for t in transfers]}")

    if not first and LAYERS == GLM53Config.NUM_LAYERS:
        torch.set_num_threads(os.cpu_count() // 2)  # MPI leaves a rank one thread
        picks, logprobs = score(final[max(LENGTHS)], ids)
        right = (picks[:-1] == torch.tensor(ids[1:])).float()
        for start in range(0, max(LENGTHS) - 1, CHUNK):
            s = slice(start, start + CHUNK)
            logger.info(
                f"TEXT {start}-{min(start + CHUNK, max(LENGTHS))}: next-token accuracy {right[s].mean():.4f} "
                f"loss {-logprobs[:-1][s].mean():.4f}"
            )
        for length, h in sorted(final.items()):
            got, _ = score(h, ids[:length])
            same = (got == picks[:length]).float().mean()
            logger.info(
                f"TOKENS {length}: {same:.4f} agree with the longest run, last {got[-1]} vs {picks[length - 1]}"
            )
    ttnn.distributed_context_barrier()
