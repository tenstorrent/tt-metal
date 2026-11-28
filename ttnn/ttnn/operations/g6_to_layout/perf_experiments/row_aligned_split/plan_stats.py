# Host-only: per cell and split rule, cores / max tiles per core / max touched tile-rows / total
# tile-row segments / busiest core's cost (tiles + row reads / 4). No device.
#   python3 plan_stats.py c277,c49,... tile,rows,auto
import os
import sys
from pathlib import Path

os.environ["TT_METAL_DEVICE_PROFILER"] = "0"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import splits  # noqa: E402
import test_split_bench as bench  # noqa: E402
import ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor as pd  # noqa: E402


def main():
    cells = sys.argv[1].split(",")
    rules = sys.argv[2].split(",")
    prod = bench._production_cells()
    for cell in cells:
        scn = bench._cell(cell, prod)
        g = pd.tensor_geometry(scn["shape"])
        to_tile = scn["target_layout"] == bench.TILE
        splits.CONTEXT.update(
            regime=splits.regime_of(to_tile, scn["dtype"] == bench.BF8B, scn.get("out_dtype") == bench.BF8B),
            source_dram=scn["buffer"] == bench.DRAM,
        )
        print(
            f"{cell} {tuple(scn['shape'])} {'RM->TILE' if to_tile else 'TILE->RM'} "
            f"{'DRAM' if scn['buffer'] == bench.DRAM else 'L1'} R={g.tensor_rows_tiles} C={g.tensor_cols_tiles}"
        )
        base = splits.lookup("tile")(11, 10, g)[2]
        for rule in rules:
            n, _, args, mx = splits.lookup(rule)(11, 10, g)
            cols = g.tensor_cols_tiles
            tr = [splits.touched_rows(b, c, cols) for _, (b, c) in args]
            same = "  (= tile)" if args == base else ""
            print(
                f"   {rule:7s} cores={n:3d} max_tiles={mx:6d} max_rows={max(tr):4d} segs={sum(tr):6d} "
                f"core_cost={splits.core_cost(args, g):8.1f}{same}"
            )


if __name__ == "__main__":
    main()
