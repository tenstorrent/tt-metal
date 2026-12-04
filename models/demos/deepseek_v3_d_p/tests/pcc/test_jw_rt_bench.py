# JW (jerrywang, local): time a prompt through Saurabh's SERVING runtime (tt/v41/runtime.py V41PrefillRuntime: prefix reuse,
# KV export to the ring's layout, marked last-chunk decoder), the way his prefill runner drives it: compile, on_services_ready
# (island capture + warm replay), then one prefill_chunk call per chunk with tt-d-gen's marked slot words.
#   JW_N tokens of JW_IDS_PT ({"eval": ids}), chunks of the runtime's chunk size (JW_CHUNK), JW_MAXSEQ capacity, JW_RUNS
#   requests; request r is the prompt rolled by 7*r tokens, so prefix reuse (H1 / H2) can never skip a chunk (a new prompt
#   every time, as in serving). No H2D socket / KV Manager: the export is written on device but nobody reads it.
import os
import time

import pytest
import torch
from loguru import logger

import ttnn

if os.environ.get("JW_MM_TUNED", "0") == "1":
    # the bench module patches ttnn.linear with the tuned attention matmul configs at import
    import models.demos.deepseek_v3_d_p.tests.pcc.test_jw_pf_bench as _jw_bench  # noqa: F401

from models.demos.common.prefill.prefix_reuse import DECODER_CHUNK_FLAG, LAST_CHUNK_FLAG, MARKED_FLAG
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import create_fabric_router_config, get_max_payload_size
from models.demos.deepseek_v3_d_p.tt.v41.config import V41Config
from models.demos.deepseek_v3_d_p.tt.v41.runtime import DECODER_CONE, V41PrefillRuntime
from models.demos.deepseek_v3_d_p.tt.v41.weights import checkpoint

N = int(os.environ.get("JW_N", "32768"))
CHUNK = int(os.environ.get("JW_CHUNK", "4096"))
MAXSEQ = int(os.environ.get("JW_MAXSEQ", "1048576"))
RUNS = int(os.environ.get("JW_RUNS", "3"))
IDS_PT = os.environ["JW_IDS_PT"]
CACHE = os.environ.get("V41_WEIGHT_CACHE")


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 4),
            {
                "fabric_config": {"2d": ttnn.FabricConfig.FABRIC_2D, "2d_torus_y": ttnn.FabricConfig.FABRIC_2D_TORUS_Y,
                                  "2d_torus_xy": ttnn.FabricConfig.FABRIC_2D_TORUS_XY}[os.environ.get("JW_FABRIC", "2d_torus_y")],
                "fabric_router_config": create_fabric_router_config(max_payload_size=get_max_payload_size()),
                "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
            },
            id="fabric2d-mesh-8x4",
        )
    ],
    indirect=["mesh_device", "device_params"],
)
def test_jw_rt_bench(mesh_device, device_params):
    cfg = V41Config.load()
    base = [int(v) for v in torch.load(IDS_PT)["eval"].tolist()][:N]
    S = len(base)
    t0 = time.time()
    rt = V41PrefillRuntime(mesh_device, cfg, checkpoint(), chunk_size=CHUNK, max_seq_len=MAXSEQ, num_users=1,
                           weight_cache_path=CACHE)
    kv = rt.allocate_kv_cache()
    t1 = time.time()
    rt.compile(kv)
    t2 = time.time()
    rt.on_services_ready(kv)
    t3 = time.time()
    logger.info(f"[JW-RT] built {t1 - t0:.1f} s, compile {t2 - t1:.1f} s, services_ready {t3 - t2:.1f} s; chunk {CHUNK} "
                f"maxseq {MAXSEQ} decoder cone {DECODER_CONE}; expert dtype {os.environ.get('V41_PREFILL_EXPERT_DTYPE', 'bfp8')}")
    starts = list(range(0, S, CHUNK))
    # tt-d-gen pd_decoder_cone: the decoder runs on the chunk(s) holding the prompt's last DECODER_CONE tokens
    cone_start = max(0, S - DECODER_CONE)
    for r in range(RUNS):
        ids = base[7 * r:] + base[:7 * r]
        times = []
        for i, s in enumerate(starts):
            e = min(S, s + CHUNK)
            word = 0 | MARKED_FLAG
            if e == S:
                word |= LAST_CHUNK_FLAG
            if e > cone_start:
                word |= DECODER_CHUNK_FLAG
            ttnn.synchronize_device(mesh_device)
            a = time.perf_counter()
            rt.prefill_chunk(list(ids[s:e]), kv, slot_id=word, actual_start=s, actual_end=e, request_id=r + 1)
            rt.flush_acks()
            ttnn.synchronize_device(mesh_device)
            times.append(time.perf_counter() - a)
        logger.info(f"[JW-RT] run {r}: {S} tokens in {sum(times):.2f} s; chunks " +
                    " ".join(f"{s}:{t:.3f}" for s, t in zip(starts, times)))
    rt.release()
