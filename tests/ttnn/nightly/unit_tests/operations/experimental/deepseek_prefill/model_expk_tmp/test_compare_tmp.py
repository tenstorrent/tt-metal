# Temporary (not part of the PR): the model branch's generic_op expert kernel vs per_core_routed_expert_moe vs
# unified_routed_expert_moe on the same rows, same chip.
import sys
import os

import pytest
import torch
from loguru import logger

import ttnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import expert_kernel  # noqa: E402
from test_per_core_routed_expert_perf import (  # noqa: E402
    TRACE_PARAMS, EXPERTS, D, HIDDEN, TOKENS_PER_GROUP, setup, traced_ms, per_core_call, unified_call,
)  # fmt: skip


@pytest.mark.parametrize("zipf", [1.2, 0.0], ids=["zipf1.2", "uniform"])
@pytest.mark.parametrize("mesh_device, device_params", TRACE_PARAMS, indirect=["mesh_device", "device_params"])
def test_compare(mesh_device, device_params, zipf):
    t, row_index, counts = setup(mesh_device, zipf)
    n = TOKENS_PER_GROUP
    w_gate, w_up, w_down = [ttnn.to_torch(w).bfloat16() for w in t["w"]]

    def rm(x):
        return ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip

    gu, dn = expert_kernel.prepare_weights(
        rm(w_gate.reshape(EXPERTS * D, HIDDEN)), rm(w_up.reshape(EXPERTS * D, HIDDEN)),
        rm(w_down.transpose(1, 2).reshape(EXPERTS * D, HIDDEN)), EXPERTS, D, HIDDEN)  # fmt: skip

    def model_call():
        return expert_kernel.routed_experts(
            t["x"], t["x_row_index"], t["counts"], gu, dn, n, EXPERTS, fidelity=ttnn.MathFidelity.HiFi2
        )

    res = {"rows": sum(counts), "max_rows": max(counts)}
    # outputs: model vs per-core (valid rows)
    y_model = ttnn.to_torch(model_call()).float().reshape(-1, D)
    y_pc = ttnn.to_torch(per_core_call(t, ttnn.MathFidelity.HiFi2)()).float().reshape(-1, D)
    valid = torch.zeros(EXPERTS * n, dtype=torch.bool)
    for e, c in enumerate(counts):
        valid[e * n : e * n + c] = True
    a, b = y_pc[valid].flatten(), y_model[valid].flatten()
    res["bitwise_equal"] = bool(torch.equal(a, b))
    res["max_diff"] = (a - b).abs().max().item()
    res["pcc"] = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    for rep in range(2):
        res[f"model_generic_op_hifi2_ms[{rep}]"] = traced_ms(mesh_device, model_call)
        res[f"per_core_hifi2_ms[{rep}]"] = traced_ms(mesh_device, per_core_call(t, ttnn.MathFidelity.HiFi2))
        res[f"per_core_hifi2_unblocked_ms[{rep}]"] = traced_ms(
            mesh_device, per_core_call(t, ttnn.MathFidelity.HiFi2, False))
    res["per_core_lofi_ms"] = traced_ms(mesh_device, per_core_call(t, ttnn.MathFidelity.LoFi))
    res["unified_lofi_ms"] = traced_ms(mesh_device, unified_call(t))
    logger.info(f"COMPARE zipf {zipf}: {res}")
