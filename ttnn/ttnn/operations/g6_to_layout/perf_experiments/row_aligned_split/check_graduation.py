# Host-only: the graduated descriptor (graduate/g6_to_layout_program_descriptor.py, the content of
# graduation.patch) must pick exactly the split the bench measured as "auto" (splits.split_auto) on every
# interleaved production cell and extra cell. No device.
import importlib.util
import os
import sys
from pathlib import Path

os.environ["TT_METAL_DEVICE_PROFILER"] = "0"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import splits  # noqa: E402
import test_split_bench as bench  # noqa: E402
import ttnn  # noqa: E402

spec = importlib.util.spec_from_file_location("grad_pd", HERE / "graduate" / "g6_to_layout_program_descriptor.py")
grad = importlib.util.module_from_spec(spec)
sys.modules["grad_pd"] = grad
spec.loader.exec_module(grad)


def main():
    cells = dict(bench._production_cells())
    for k in bench.EXTRA:
        cells[k] = bench._cell(k, cells)
    for fam in ("y", "v"):
        for r in (32, 64, 128, 150, 219, 240, 256, 300, 512):
            cells[f"{fam}{r}"] = bench._cell(f"{fam}{r}", cells)
    changed, same, bad = [], 0, []
    for cid, scn in cells.items():
        if scn.get("shard_spec") is not None:
            continue
        to_tile = scn["target_layout"] == bench.TILE
        in_bf8b = scn["dtype"] == bench.BF8B
        out_dtype = scn.get("out_dtype") or (bench.BF16 if not to_tile else scn["dtype"])
        dram = scn["buffer"] == bench.DRAM
        out_l1 = (
            scn.get("memory_config") or ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, scn["buffer"])
        ).buffer_type == ttnn.BufferType.L1
        plan = grad.compute_plan(
            tuple(scn["shape"]),
            (11, 10),
            output_in_l1=out_l1,
            num_l1_banks=110,
            out_alignment=16 if out_l1 else 64,
            dtype=scn["dtype"],
            in_tile_bytes=ttnn.tile_size(scn["dtype"]),
            to_tile=to_tile,
            out_dtype=out_dtype,
            out_tile_bytes=ttnn.tile_size(out_dtype),
            source_in_dram=dram,
        )
        g = grad.tensor_geometry(scn["shape"])
        splits.ORIG_TILE_SPLIT = grad._tile_split
        splits.CONTEXT.update(regime=splits.regime_of(to_tile, in_bf8b, out_dtype == bench.BF8B), source_dram=dram)
        want = splits.split_auto(11, 10, g)[2]
        tile = grad._tile_split(11, 10, g)[2]
        if plan.core_args != want:
            bad.append(cid)
        elif plan.core_args != tile:
            changed.append(f"{cid}:{plan.regime}:{plan.num_cores}c")
        else:
            same += 1
    print("GRAD_CHANGED", changed)
    print("GRAD_SAME_AS_TILE", same)
    print("GRAD_MISMATCH_VS_BENCH_AUTO", bad)
    assert not bad


if __name__ == "__main__":
    main()
