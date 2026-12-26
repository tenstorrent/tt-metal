"""c_mm / rd_mm stage zones of matmul_reduce_scatter under a variant (MRS_VARIANT), per K in MRS_PERF_CASES.
Run: MRS_VARIANT=<v.py> MRS_PERF_CASES=1792,640 scripts/run_safe_pytest.sh --no-precompile <this file> -s"""
import os, sys, runpy, subprocess

os.environ["TT_METAL_DEVICE_PROFILER"] = "1"
os.environ["MRS_ZONES"] = "1"
try:
    import pytest
except ImportError:
    pytest = None
import ttnn

T = "tests/ttnn/unit_tests/operations/matmul_reduce_scatter"
sys.path.insert(0, T)
CASES = [int(k) for k in os.environ.get("MRS_PERF_CASES", "1792,640").split(",")]


@pytest.mark.timeout(3600)
def test_zones():
    import debug_util as du
    from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter
    from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter_program_descriptor as pd

    knobs = {
        k: getattr(pd, k)
        for k in ("KB_MAX", "D_STREAM", "KERNEL_DIR", "make_plan", "_defines", "create_mesh_program_descriptor")
    }
    knobs["_mf_wrapped"] = False
    for v in [x for x in os.environ.get("MRS_VARIANTS", "").split(",") if x]:
        for k, val in knobs.items():
            setattr(pd, k, val)
        runpy.run_path(v, init_globals={"pd": pd})
        print(f"##### variant {v}")
        for K in CASES:
            m = du.mesh()
            sys.modules["ttnn.operations.matmul_reduce_scatter.matmul_reduce_scatter"]._DESC_CACHE.clear()
            _, _, ta, tw = du.inputs(m, (1, 1, 640, K), (K, 5632), ttnn.bfloat8_b, 1)
            for i in range(3):
                matmul_reduce_scatter(
                    ta,
                    tw,
                    cluster_axis=1,
                    scatter_dim=-1,
                    num_links=2,
                    compute_kernel_config=du.HIFI4,
                    output_dtype=ttnn.float32,
                )
            ttnn.synchronize_device(m)
            ttnn.ReadDeviceProfiler(m)
            del ta, tw
            import gc

            gc.collect()
            du.close()
            out = subprocess.run([sys.executable, f"{T}/tools/zones.py"], capture_output=True, text=True).stdout
            print(f"##### K={K}")
            print("\n".join(l for l in out.splitlines() if "==" in l or "c_mm" in l or "rd_mm" in l))


if __name__ == "__main__":
    test_zones.__wrapped__() if hasattr(test_zones, "__wrapped__") else test_zones()
