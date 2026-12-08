# Untracked measurement (.2.25 review r2): which fp32-DEST key chunks fit L1 at 32 heads, bfloat8_b q/K, per q_chunk.
# Records each (q_chunk, k_chunk) as FIT or REFUSED (with the op's CB-bytes / free-L1 message); asserts nothing.
import torch
from loguru import logger

import ttnn
from tests.ttnn.nightly.unit_tests.operations.experimental.indexer_score.ring_indexer_score_test_utils import (
    CHUNK_GLOBAL,
    SP_AXIS,
    T,
    _close_ring4_ccl,
    _open_ring4_ccl,
    _persistent_buffer,
    _shard_k,
)
from tests.ttnn.nightly.unit_tests.operations.experimental.indexer_score.test_indexer_score import QB_HISTORY, to_device

POINTS = ((32, 256), (32, 288), (64, 192), (64, 224), (64, 256))


def test_fp32_fit():
    g = torch.Generator().manual_seed(1)
    q_g = torch.randn(1, 32, CHUNK_GLOBAL, 128, generator=g).bfloat16()
    k_nat = torch.randn(1, 1, T, 128, generator=g).bfloat16()
    w_g = torch.randn(1, 1, CHUNK_GLOBAL, 32, generator=g).bfloat16()
    submesh, parent, ccl_semaphores, subdevice_id, stall_group = _open_ring4_ccl()
    results = []
    try:
        shard = ttnn.ShardTensorToMesh(submesh, dim=2)
        q_dev = ttnn.from_torch(q_g, device=submesh, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b, mesh_mapper=shard)
        w_dev = to_device(w_g, submesh, mesh_mapper=shard)
        k_local = _shard_k(submesh, k_nat, dtype=ttnn.bfloat8_b)
        k_gathered = _persistent_buffer(submesh, torch.zeros_like(k_nat), dtype=ttnn.bfloat8_b)
        for qc, kc in POINTS:
            try:
                out = ttnn.experimental.ring_indexer_score_dsa(
                    q_dev,
                    k_gathered,
                    w_dev,
                    k_local,
                    ccl_semaphores,
                    cluster_axis=SP_AXIS,
                    topology=ttnn.Topology.Linear,
                    num_links=1,
                    ag_sub_device_id=subdevice_id,
                    chunk_start_idx=QB_HISTORY,
                    program_config=ttnn.IndexerScoreProgramConfig(q_chunk_size=qc, k_chunk_size=kc, head_group_size=0),
                    compute_kernel_config=ttnn.init_device_compute_kernel_config(
                        submesh.arch(),
                        math_fidelity=ttnn.MathFidelity.HiFi2,
                        math_approx_mode=False,
                        fp32_dest_acc_en=True,
                        packer_l1_acc=False,
                    ),
                )
                ttnn.synchronize_device(submesh, sub_device_ids=stall_group)
                ttnn.deallocate(out)
                results.append(f"qc{qc} kc{kc}: FIT")
            except RuntimeError as e:
                msg = next((l for l in str(e).splitlines() if "circular buffers" in l), str(e).splitlines()[0])
                results.append(f"qc{qc} kc{kc}: REFUSED {msg.strip()[:240]}")
            logger.info(f"FP32_FIT {results[-1]}")
    finally:
        _close_ring4_ccl(parent, submesh, stall_group)
    print("FP32_FIT_SUMMARY\n" + "\n".join(results))
