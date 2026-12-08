# Untracked diagnostic (.2.25): realtime-profiler device time of ring_indexer_score_dsa at Mistral Large 4's 4x4-stage
# shapes, called as TtIndexer.score calls it (full-mesh ring, block-cyclic index cache over sp*tp, 160 query rows and
# 32 heads per chip, bfloat8_b q and K, 2560-token chunk), per precision arm, at a short and two long KV lengths.
# The fused program's duration (max over chips, gather included) is what a full-indexer layer pays for the score.
import statistics

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests import test_mistral_large_4_trace as T
from models.demos.deepseek_v3_d_p.tt.tt_ccl import TT_CCL, per_axis_topology
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_kvpe_cache
from tt_py_test_utils_common.realtime_profiler_utils import profile_realtime_program_merged, require_realtime_profiler

CHUNK = 2560
HEADS, DIM = 32, 128
CAPACITY = 408 * CHUNK  # 1,044,480: the 1M request's last chunk end
KV_LENS = (3 * CHUNK, 51 * CHUNK, CAPACITY)  # 7,680 / 130,560 / 1,044,480
REPLAYS = 3
ARMS = {
    "LoFi-k320": (ttnn.MathFidelity.LoFi, False, 320),
    "LoFi-k256": (ttnn.MathFidelity.LoFi, False, 256),
    "HiFi2-k320": (ttnn.MathFidelity.HiFi2, False, 320),
    "HiFi2-k256": (ttnn.MathFidelity.HiFi2, False, 256),
    "HiFi2fp32-k256": (ttnn.MathFidelity.HiFi2, True, 256),
}


def _durations_ns(programs):
    """Score-program durations in dispatch order (max over chips per program)."""
    return [
        p["duration_ns"]
        for p in programs.values()
        if any("/experimental/indexer_score/" in s.replace("\\", "/") for s in p["kernel_sources"])
    ]


@T._ML4_STAGE_4X4
@pytest.mark.parametrize("arm", list(ARMS), ids=list(ARMS))
@pytest.mark.timeout(1200)
def test_score_profile(mesh_device, device_params, arm):
    require_realtime_profiler("ring_indexer_score_dsa ML4 profile")
    fidelity, fp32, k_chunk = ARMS[arm]
    mesh_shape = list(mesh_device.shape)
    n_dev = mesh_shape[0] * mesh_shape[1]
    q_rows = CHUNK // n_dev
    tt_ccl = TT_CCL(mesh_device)
    topology = per_axis_topology(device_params["fabric_config"])[T.SP_AXIS]
    k_local = init_kvpe_cache(
        kvpe_cache_head_dim=DIM,
        mesh_device=mesh_device,
        seq_len=CAPACITY,
        mesh_shape=mesh_shape,
        sp_axis=T.SP_AXIS,
        num_kvpe_cache_layers=1,
        dtype=ttnn.bfloat8_b,
        tp_axis=T.TP_AXIS,
    )
    k_full = tt_ccl.get_indexer_ring_k_buffer(local_k=k_local, sp_axis=None)
    shard = ttnn.ShardTensorToMesh(mesh_device, dim=2)
    q = ttnn.from_torch(
        torch.randn(1, HEADS, CHUNK, DIM),
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat8_b,
        mesh_mapper=shard,
    )
    w = ttnn.from_torch(
        torch.randn(1, 1, CHUNK, HEADS),
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        mesh_mapper=shard,
    )
    cfg = ttnn.IndexerScoreProgramConfig(q_chunk_size=32, k_chunk_size=k_chunk, head_group_size=0)
    ckc = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(), math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=fp32, packer_l1_acc=False
    )

    def run(kv_len):
        out = ttnn.experimental.ring_indexer_score_dsa(
            q,
            k_full,
            w,
            k_local,
            tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=None),
            cluster_axis=None,
            topology=topology,
            num_links=2,
            program_config=cfg,
            chunk_start_idx=kv_len - CHUNK,
            kv_len=kv_len,
            cache_batch_idx=0,
            index_cache_num_layers=1,
            index_cache_layer_idx=0,
            seq_subshard_axis=None,
            block_cyclic_sp_axis=None,
            block_cyclic_chunk_local=q_rows,
            block_cyclic_cache_tp_sharded=False,
            full_mesh_outer_axis=T.SP_AXIS,
            compute_kernel_config=ckc,
        )
        return out

    results = {}
    for kv_len in KV_LENS:
        ttnn.deallocate(run(kv_len))  # compile on the first kv_len (kv_len is hash-excluded)
        ttnn.synchronize_device(mesh_device)

        def run_all():
            for _ in range(1 + REPLAYS):  # one warm replay, then REPLAYS measured, in one profiler window
                ttnn.deallocate(run(kv_len))

        _, programs = profile_realtime_program_merged(mesh_device, run_all, record_timeout_seconds=30.0)
        matched = _durations_ns(programs)
        assert len(matched) >= REPLAYS, f"expected >= {REPLAYS} score programs, found {len(matched)}"
        durations = matched[-REPLAYS:]
        results[kv_len] = statistics.median(durations)
        logger.info(
            f"SCORE_PROFILE {arm} kv_len {kv_len}: median {results[kv_len] / 1e3:.1f} us of "
            f"{[round(d / 1e3, 1) for d in durations]} ({len(matched)} score programs in the window: "
            f"{[round(d / 1e3, 1) for d in matched]})"
        )
    print(f"SCORE_PROFILE_SUMMARY {arm}: " + ", ".join(f"{k}={v / 1e3:.1f}us" for k, v in results.items()))
