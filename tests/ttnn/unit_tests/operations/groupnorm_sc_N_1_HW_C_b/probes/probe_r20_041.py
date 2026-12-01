import torch, ttnn, traceback
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b_program_descriptor as pd

device = ttnn.open_device(device_id=0)
try:
    print("arch", ttnn.get_arch_name() if hasattr(ttnn, "get_arch_name") else device.arch())
    print("grid", device.compute_with_storage_grid_size())
    print("l1_cb_budget", pd.l1_cb_budget(device))
    v = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    print("view total_bytes_per_bank", v.total_bytes_per_bank, "num_banks", v.num_banks)
    print(
        "max_worker_l1_unreserved",
        ttnn.get_max_worker_l1_unreserved_size() if hasattr(ttnn, "get_max_worker_l1_unreserved_size") else None,
    )
    for shape, G, aff in [
        ((2, 1, 1024, 2080), 1, (ttnn.bfloat8_b, ttnn.TILE_LAYOUT)),
        ((2, 1, 1024, 2080), 4, (ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)),
        ((2, 1, 4096, 2112), 1, (ttnn.bfloat8_b, ttnn.TILE_LAYOUT)),
    ]:
        N, _, HW, C = shape
        Wt = C // 32
        fmt = pd.Formats(in_dtype=ttnn.bfloat8_b, aff_dtype=aff[0], aff_tile=aff[1] == ttnn.TILE_LAYOUT)
        for h in (1,):
            T = h * Wt
            f = pd.footprint_bytes(
                W=Wt, T=T, R=1, K_alloc=0, stream=True, is_rm=False, has_gamma=True, has_beta=True, fmt=fmt
            )
            print(shape, G, aff, "W", Wt, "T", T, "f_fixed", f)
finally:
    ttnn.close_device(device)
