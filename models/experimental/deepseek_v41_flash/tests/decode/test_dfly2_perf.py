# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The traced DFly2 draft on its own, without the decode model: replay time, a per-part breakdown and tracy signposts.

The drafter is built as ``DeepSeekV41Model.prepare_spec_decode`` builds it with ``drafter_on_stage``: on the
persistent stage's 1x4 row (row 4 of the 8x4 Galaxy), its three MoE FFNs served as layers 40-42 by a persistent MoE
on the 3x4 rows below (the server holds those and target layer 0, which the op is launched around). The target model is stood in for by what the draft
reads of it: random rings of layers 28 / 32 / 36, random block selections (``sel_tile_rows``), random verify-block
hidden rows, the checkpoint's token table and decode ``lm_head`` (bfloat4_b).

* Timing: the median of ``DFLY2_PERF_REPLAYS`` replays of the full draft trace (``set_block`` + replay + ids read
  too), and with ``DFLY2_PERF_PARTS=1`` the drafter's own cumulative-prefix profile (:meth:`DeepSeekV41DFly2.profile`).
* Profiling: the timed replays sit behind tracy signposts (``draft_compile``, ``draft_replay``), e.g.

      python -m tracy -r -p -v --no-web-server -o <dir> -m pytest <this file> -s

  ``DFLY2_PERF_PROFILE_REPLAYS`` (default 3) replays run between the ``draft_replay`` signposts, each followed by a
  device-profiler read so the buffers do not overflow.
"""

import contextlib
import os
import statistics
import time
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.deepseek_v41_flash.tests.decode.test_full_model_decode_demo import _build_rope
from models.experimental.deepseek_v41_flash.tt.config import (
    CACHE_DIR,
    DEFAULT_MODEL_DIR,
    DFly2Loader,
    dequantized,
    load_config,
)
from models.experimental.deepseek_v41_flash.tt.decode.decode_prefetch import make_prefetch_buffers
from models.experimental.deepseek_v41_flash.tt.decode.dfly2 import (
    DFLY2_TARGET_CORR,
    DFLY2_TARGET_LAYERS,
    DFLY2_TARGET_PATH,
    DeepSeekV41DFly2,
)
from models.experimental.deepseek_v41_flash.tt.decode.dspark import host_to_device
from models.experimental.deepseek_v41_flash.tt.decode.persistent_moe import (
    DSPARK_LAYER_BASE,
    DSparkServerMoE,
    PersistentMoE,
    build_moe_layers,
    default_socket_core,
)
from models.experimental.deepseek_v41_flash.tt.lm_head import DeepSeekV41LMHead
from models.experimental.deepseek_v4_flash.tt.common import _trace_capture_guard
from models.experimental.deepseek_v4_flash.tt.embedding import DeepSeekV4Embedding
from models.experimental.deepseek_v4_flash.tt.weight_cache import WeightCache
from models.experimental.deepseek_v4_flash.tt.weight_loader import DeepseekV4WeightLoader, resolve_snapshot_dir
from tt_py_test_utils_common.tensor_prefetcher import tensor_prefetcher_session

try:
    from tracy import signpost
except ImportError:  # pragma: no cover - tracy is optional

    def signpost(*_args, **_kwargs):
        pass


PARENT_MESH = (8, 4)
STAGE_ROW = 4  # the persistent stage's row: the drafter runs beside it
MOE_SUBMESH, MOE_OFFSET = (3, 4), (5, 0)
TP_SIZE = 4
VERIFY_ROWS = 4
MAX_SEQ = 4096
FRONTIER = int(os.environ.get("DFLY2_PERF_FRONTIER", "2000"))  # past index_topk: the sparse (selected keys) draft
DENSE = os.environ.get("DFLY2_PERF_DENSE") == "1"  # the dense variant (frontiers before index_topk)
REPLAYS = int(os.environ.get("DFLY2_PERF_REPLAYS", "50"))
PARTS = os.environ.get("DFLY2_PERF_PARTS", "1") == "1"
PROFILE = os.environ.get("TT_METAL_DEVICE_PROFILER", "0") == "1"
PROFILE_REPLAYS = int(os.environ.get("DFLY2_PERF_PROFILE_REPLAYS", "3"))
# Saves the eager draft's ids and final hidden rows here when the file is missing, else compares against them (e.g.
# the DFly2Stage path's against DFly2Layer's: DEEPSEEK_V41_DFLY2_TARGET_PATH=0 then 1).
DUMP = os.environ.get("DFLY2_PERF_DUMP", "")


def _snapshot():
    try:
        return resolve_snapshot_dir(DEFAULT_MODEL_DIR)
    except FileNotFoundError:
        return None


def _time_head(stage, lm_head, config, tag: str) -> None:
    """The head matmul on its own (host-timed trace replays of 10 matmuls)."""
    xh = ttnn.from_torch(
        torch.randn(1, 1, VERIFY_ROWS, config.hidden_size),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=stage,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(stage),
    )
    w = lm_head.linear.weight
    logger.info(
        f"HEAD weight {w.dtype} {w.layout} {list(w.shape)} padded {list(w.padded_shape)} {w.memory_config()} tile {w.tile}"
    )
    lm_head.linear(xh)
    tid = ttnn.begin_trace_capture(stage, cq_id=0)
    for _ in range(10):
        lm_head.linear(xh)
    ttnn.end_trace_capture(stage, tid, cq_id=0)
    ttnn.execute_trace(stage, tid, cq_id=0, blocking=True)
    a = time.perf_counter()
    for _ in range(5):
        ttnn.execute_trace(stage, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(stage)
    logger.info(f"HEAD alone ({tag}): {1e6 * (time.perf_counter() - a) / 50:.1f} us per matmul")
    ttnn.release_trace(stage, tid)


def _flush(device) -> None:
    if PROFILE:
        ttnn.synchronize_device(device)
        ttnn.ReadDeviceProfiler(device)


def _rand(shape, device, layout=ttnn.TILE_LAYOUT, scale=1.0):
    return ttnn.from_torch(
        torch.randn(shape) * scale,
        dtype=ttnn.bfloat16,
        layout=layout,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(device),
    )


def _stand_in_model(config, loader, device, cache):
    """What DeepSeekV41DFly2 reads of the decode model: config, loader, verify_rows, embed_tokens and the target
    layers' caches (ring ``kv``, block selections ``sel_tile_rows``, ``dense_kv``) on the stage's submesh."""
    window, topk, dh = config.sliding_window, config.index_topk, config.head_dim
    scaches = {
        li: SimpleNamespace(
            kv=_rand((1, 1, window, dh), device),
            sel_tile_rows=_rand((1, 1, VERIFY_ROWS * (window + topk), dh), device),
            dense_kv=_rand((1, 1, topk, dh), device),
        )
        for li in DFLY2_TARGET_LAYERS
    }
    return SimpleNamespace(
        config=config,
        loader=loader,
        verify_rows=VERIFY_ROWS,
        embed_tokens=DeepSeekV4Embedding(loader, device, cache=cache),
        submeshes_io=[{"device": device, "scaches": scaches}],
    )


def _server(moe_mesh, stage_mesh, config, loader):
    t0 = time.perf_counter()
    # The op is launched around the target's 384-expert layers: serve target layer 0 too (never requested here).
    served = build_moe_layers(config, loader, moe_mesh, WeightCache(CACHE_DIR), range(1))
    cache = WeightCache(CACHE_DIR).sub("dfly2").require(False)
    served.update(
        {
            DSPARK_LAYER_BASE + s: DSparkServerMoE(config, DFly2Loader(), s, moe_mesh, cache)
            for s in range(config.num_nextn_predict_layers)
        }
    )
    logger.info(f"DFly2 server layers loaded in {time.perf_counter() - t0:.0f}s")
    core = default_socket_core(moe_mesh)
    # One requester, the row right above the MoE: one of its chips multicasts each request to the MoE chips.
    return PersistentMoE(moe_mesh, [stage_mesh], served, core, core, [True], rows=VERIFY_ROWS)


@pytest.mark.skipif(_snapshot() is None, reason=f"V4.1-Flash config not found under {DEFAULT_MODEL_DIR}")
@pytest.mark.timeout(7200)
@pytest.mark.parametrize(
    "device_params",
    [
        {
            "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
            "trace_region_size": 64 << 20,
            "l1_small_size": int(os.environ.get("DEEPSEEK_V4_L1_SMALL_SIZE", "16384")),
        }
    ],
    indirect=True,
)
@pytest.mark.parametrize("mesh_device", [PARENT_MESH], indirect=True, ids=["8x4"])
@torch.no_grad()
def test_dfly2_draft_perf(mesh_device):
    if tuple(mesh_device.shape) != PARENT_MESH:
        pytest.skip(f"needs an {PARENT_MESH[0]}x{PARENT_MESH[1]} mesh")
    snapshot = _snapshot()
    config = load_config(snapshot)
    loader = DeepseekV4WeightLoader(snapshot)
    cache = WeightCache(CACHE_DIR)
    stage = mesh_device.create_submesh(ttnn.MeshShape(1, TP_SIZE), ttnn.MeshCoordinate(STAGE_ROW, 0))
    moe_mesh = mesh_device.create_submesh(ttnn.MeshShape(*MOE_SUBMESH), ttnn.MeshCoordinate(*MOE_OFFSET))

    torch.manual_seed(0)
    model = _stand_in_model(config, loader, stage, cache)
    lm_head = DeepSeekV41LMHead(
        dequantized(loader, "lm_head.weight", translate=True), stage, cache.file("lm_head"), dtype=ttnn.bfloat4_b
    )
    rope = _build_rope(config, snapshot, MAX_SEQ)
    if os.environ.get("DFLY2_PERF_HEAD"):
        _time_head(stage, lm_head, config, "before the server")
    server = _server(moe_mesh, stage, config, loader)
    # The layers' weights on the stage's prefetcher rings, as the decode model's (DFly2Layer only).
    prefetched = DFLY2_TARGET_PATH or DFLY2_TARGET_CORR
    prefetch_buffers = make_prefetch_buffers(stage, ttnn.bfloat8_b, tp_size=TP_SIZE) if prefetched else None
    session = tensor_prefetcher_session(stage) if prefetched else contextlib.nullcontext()
    try:
        with session:
            t0 = time.perf_counter()
            drafter = DeepSeekV41DFly2(
                model,
                stage,
                lm_head,
                rope["compress"],
                cache=cache,
                tp_size=TP_SIZE,
                moe_server=server,
                moe_requester=0,
                prefetch_buffers=prefetch_buffers,
            )
            logger.info(f"DFly2 drafter built in {time.perf_counter() - t0:.0f}s (drafts {drafter.greedy_drafts})")
            host_to_device(torch.randn(1, 1, VERIFY_ROWS, config.hidden_size) * 0.5, drafter.target_hidden)

            if os.environ.get("DFLY2_PERF_L1"):
                bufs = sorted(
                    {
                        (b.address, b.max_size_per_bank, str(b.buffer_layout))
                        for b in ttnn._ttnn.reports.get_buffers(stage)
                        if "L1" in str(b.buffer_type)
                    }
                )
                logger.info("L1 buffers (address, bytes per bank, layout):\n" + "\n".join(map(str, bufs)))
            token, prev, row = 1234, 4321, 1
            drafter.set_block(token, FRONTIER, prev, row, dense=DENSE)
            signpost("draft_compile")
            drafter.draft(greedy=True, dense=DENSE)
            ttnn.synchronize_device(stage)
            eager_ids = ttnn.to_torch(ttnn.get_device_tensors(drafter.out["ids"])[0]).flatten().tolist()
            logger.info(f"eager draft ids {eager_ids}")
            if DUMP:
                taps = {"ids": eager_ids}
                for part in ("layer0.attn", "layer1.attn", "layer2.attn", "hidden", "sweep0.corr"):
                    x = ttnn.to_torch(ttnn.get_device_tensors(drafter.draft(greedy=True, dense=DENSE, stop=part))[0])
                    taps[part] = x.float().reshape(-1, config.hidden_size)[:VERIFY_ROWS]
                # q after RoPE, as [position, head, head_dim] (the old path's rows are position-major, the new head-major).
                x = ttnn.to_torch(
                    ttnn.get_device_tensors(drafter.draft(greedy=True, dense=DENSE, stop="layer0.a.q"))[0]
                )
                x = x.float().reshape(-1, config.head_dim)
                lh = config.num_attention_heads // TP_SIZE
                x = (
                    x[: VERIFY_ROWS * lh].reshape(VERIFY_ROWS, lh, -1)
                    if not DFLY2_TARGET_PATH
                    else x[: VERIFY_ROWS * lh].reshape(lh, VERIFY_ROWS, -1).transpose(0, 1)
                )
                taps["layer0.a.q"] = x.reshape(VERIFY_ROWS, -1)
                x = ttnn.to_torch(
                    ttnn.get_device_tensors(drafter.draft(greedy=True, dense=DENSE, stop="layer0.a.kv"))[0]
                )
                taps["layer0.a.kv"] = x.float().reshape(-1, config.head_dim)[:VERIFY_ROWS]
                x = ttnn.to_torch(
                    ttnn.get_device_tensors(drafter.draft(greedy=True, dense=DENSE, stop="layer0.a.flash"))[0]
                )
                taps["layer0.a.flash"] = x.float().reshape(-1, lh * config.head_dim)[:VERIFY_ROWS]
                x = ttnn.to_torch(
                    ttnn.get_device_tensors(drafter.draft(greedy=True, dense=DENSE, stop="layer0.ffn_hc"))[0]
                )
                taps["layer0.ffn_hc"] = x.float().reshape(VERIFY_ROWS, -1)
                ttnn.synchronize_device(stage)
                if not os.path.exists(DUMP):
                    torch.save(taps, DUMP)
                    logger.info(f"saved the draft's taps to {DUMP}")
                else:
                    ref = torch.load(DUMP)
                    torch.save(taps, DUMP + ".new")
                    logger.info(f"vs {DUMP}: ids {ref['ids']} -> {eager_ids}")
                    for part in (
                        "layer0.a.q",
                        "layer0.a.kv",
                        "layer0.a.flash",
                        "layer0.attn",
                        "layer0.ffn_hc",
                        "layer1.attn",
                        "layer2.attn",
                        "hidden",
                        "sweep0.corr",
                    ):
                        a, b = ref[part], taps[part]
                        pcc = torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1].item()
                        logger.info(
                            f"  {part}: PCC {pcc:.6f}, max |diff| {(a - b).abs().max().item():.4f}, "
                            f"|ref| {a.abs().max().item():.3f}, row PCCs "
                            + " ".join(
                                f"{torch.corrcoef(torch.stack([a[r], b[r]]))[0, 1].item():.4f}"
                                for r in range(a.shape[0])
                            )
                        )
            _flush(stage)

            tid = ttnn.begin_trace_capture(stage, cq_id=0)
            with _trace_capture_guard():
                drafter.draft(greedy=True, dense=DENSE)
            ttnn.end_trace_capture(stage, tid, cq_id=0)
            ttnn.execute_trace(stage, tid, cq_id=0, blocking=True)
            traced_ids = ttnn.to_torch(ttnn.get_device_tensors(drafter.out["ids"])[0]).flatten().tolist()
            assert traced_ids == eager_ids, f"traced draft {traced_ids} != eager {eager_ids}"
            _flush(stage)

            signpost("draft_replay")
            for _ in range(PROFILE_REPLAYS if PROFILE else 0):
                ttnn.execute_trace(stage, tid, cq_id=0, blocking=True)
                _flush(stage)
            signpost("draft_replay_end")

            replay, roundtrip = [], []
            for _ in range(REPLAYS):
                ttnn.synchronize_device(stage)
                a = time.perf_counter()
                ttnn.execute_trace(stage, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(stage)
                replay.append(time.perf_counter() - a)
            for _ in range(REPLAYS):
                ttnn.synchronize_device(stage)
                a = time.perf_counter()
                drafter.set_block(token, FRONTIER, prev, row, dense=DENSE)
                ttnn.execute_trace(stage, tid, cq_id=0, blocking=False)
                ttnn.to_torch(ttnn.get_device_tensors(drafter.out["ids"])[0])
                roundtrip.append(time.perf_counter() - a)
            ttnn.release_trace(stage, tid)
            logger.info(
                f"DFly2 draft: replay {1e3 * statistics.median(replay):.3f} ms, "
                f"set_block + replay + ids read {1e3 * statistics.median(roundtrip):.3f} ms (median of {REPLAYS})"
            )
            if os.environ.get("DFLY2_PERF_HEAD"):
                _time_head(stage, lm_head, config, "with the server, prefetcher and drafter")
            if PARTS and not PROFILE:
                parts = drafter.profile()
                prev_ms, lines = 0.0, []
                for name, ms in parts.items():
                    lines.append(f"  {name:16s} {ms:7.3f} ms  (+{ms - prev_ms:6.3f})")
                    prev_ms = ms
                logger.info("DFly2 draft parts (cumulative prefixes):\n" + "\n".join(lines))
    finally:
        server.stop()
