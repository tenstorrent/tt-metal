# Refinement 20: the planner's Wormhole plans for the PERF FOCUS cases (l1_ledger.md WH column). Interleaved DRAM
# inputs use a stand-in with the attributes plan_or_raise reads; sharded / L1 inputs are real tensors.
import torch, ttnn
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.feature_spec import _PERF_CASES
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import block_shard_memory_config
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b_program_descriptor as pd

device = ttnn.open_device(device_id=0)


class Stand:
    def __init__(self, shape, layout):
        self.shape, self.layout, self.dtype = shape, layout, ttnn.bfloat16

    def is_sharded(self):
        return False

    def device(self):
        return device


try:
    print(
        "BUDGET l1_cb_budget",
        pd.l1_cb_budget(device),
        "grid",
        device.compute_with_storage_grid_size(),
        "ring",
        ttnn.get_max_worker_l1_unreserved_size() - pd.l1_cb_budget(device),
    )
    fmt = pd.Formats(in_dtype=ttnn.bfloat16)
    for name, inputs, layout, in_place, eps in _PERF_CASES:
        shape, G = inputs[0], inputs[1]
        p = inputs[2] if len(inputs) > 2 else None
        t = None
        if p is None:
            src = Stand(shape, layout)
            out_l1 = False
        else:
            mem = (
                block_shard_memory_config(shape, p, layout=layout, dtype=ttnn.bfloat16, device=device)
                if isinstance(p, tuple)
                else ttnn.L1_MEMORY_CONFIG
            )
            t = ttnn.from_torch(
                torch.zeros(shape, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=layout,
                device=device,
                memory_config=mem,
            )
            src = t
            out_l1 = p == "L1"
        try:
            plan = pd.plan_or_raise(src, G, has_gamma=True, has_beta=True, in_place=in_place, fmt=fmt, out_l1=out_l1)
            print(
                f"PLAN {name}: gx={plan.gx} W={plan.W} h={plan.h} T={plan.T} cpi={plan.cpi} cores={len(plan.work)} K/B={plan.K_alloc}/{plan.B_max} footprint={plan.footprint} budget={plan.l1_budget} margin={plan.l1_budget - plan.footprint}"
            )
        except Exception as e:
            print(f"PLAN {name}: {type(e).__name__}: {str(e)[:150]}")
        if t is not None:
            t.deallocate()
finally:
    ttnn.close_device(device)
