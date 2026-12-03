import sys, torch, ttnn

sys.path.insert(0, "tests/ttnn/unit_tests/operations/g6_indexed_fill")
import test_g6_indexed_fill_ttnn_calls as T
from ttnn.operations.g6_indexed_fill import describe_plan

device = ttnn.open_device(device_id=0)
try:
    print("PROBE stock", ttnn.indexed_fill)
    for case in [
        "dim3-tile",
        "dim2-tile",
        "dim3-rm",
        "width_sharded-rm-(8, 64, 256, 3, 2, 4)",
        "tile_layout-(25, 1, 67, 83)",
        "specless-B",
        "nd_output-dim3",
        "dram_sharded-B8",
    ]:
        torch.manual_seed(0)
        ids, a, b, kw = T.CASES[case](device)
        p = describe_plan(ids, a, b, **kw)
        ref = ttnn.indexed_fill(ids, a, b, **kw)
        ours = T.g6_indexed_fill(ids, a, b, **kw)
        ta, tr, to = ttnn.to_torch(a), ttnn.to_torch(ref), ttnn.to_torch(ours)
        print(
            "PROBE",
            case,
            p["path"],
            p.get("mode"),
            p["num_cores"],
            "changed_vs_a",
            (tr != ta).sum().item(),
            "diff",
            (tr != to).sum().item(),
        )
finally:
    ttnn.close_device(device)
