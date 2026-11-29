# nan_fixup_writes (copied from nan_scan_fast): NaN-dense exactness check of the bfloat8_b untilize regimes (R3 packer_untilize, R4
# sharded_in_place), beyond the golden suite's one bf16_specials case. Each case runs the suite's own
# runner (production placement, exact bit gate against the host's rendering) with the input generator
# swapped for one of:
#   dense      ~30% NaN (payloads 0x7FC1, 0xFFC1, 0x7F81 [-> inf in bfp8], 0xFFFF, 0x7FFF), 10% +-inf,
#              10% +-0, rest randn: almost every group is a 0xFF group, every tile-row overflows the list
#              (records fallback)
#   lanes      group g: NaN at lane (5 g) % 16, +inf at lane (5 g + 3) % 16, the rest randn: one NaN per
#              group, every lane position covered, ~64 NaN per tile (list overflow at 16 per tile)
#   sparse     ~1 NaN per 4 tiles plus infs at the same rate (list path, mostly clean tile-rows)
#   specials   the suite's bf16_specials (about 1.5 NaN per tile: the c29s statistics)
# Run with the kernel / host under test:
#   PYTHONPATH=$PWD:<this dir> G6_P4_KERNELS=<kernels> NFW_HOST=nfw scripts/run_safe_pytest.sh --run-all \
#       <this dir>/test_nan_dense.py -p nfw_plugin --import-mode=prepend
import pytest

torch = pytest.importorskip("torch")
import ttnn

from eval.golden_tests.g6_to_layout import feature_spec as spec
from eval.golden_tests.g6_to_layout import helpers

_SUITE_INPUT = helpers.make_torch_input
BF8B, TILE, RM, L1, DRAM = (
    ttnn.bfloat8_b,
    ttnn.TILE_LAYOUT,
    ttnn.ROW_MAJOR_LAYOUT,
    ttnn.BufferType.L1,
    ttnn.BufferType.DRAM,
)


def _bits(values):
    return torch.tensor([v - 0x10000 if v >= 0x8000 else v for v in values], dtype=torch.int16)


def make_input(shape, gen, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    x = torch.randn(shape, dtype=torch.bfloat16, generator=g)
    flat = x.reshape(-1).view(torch.int16)
    n = flat.numel()
    if gen == "dense":
        u = torch.rand(n, generator=g)
        nans = _bits([0x7FC1, 0xFFC1, 0x7F81, 0xFFFF, 0x7FFF])
        sel = torch.randint(0, len(nans), (n,), generator=g)
        flat[u < 0.30] = nans[sel][u < 0.30]
        infs = _bits([0x7F80, 0xFF80])
        m = (u >= 0.30) & (u < 0.40)
        flat[m] = infs[torch.randint(0, 2, (n,), generator=g)][m]
        m = (u >= 0.40) & (u < 0.50)
        flat[m] = _bits([0x0000, 0x8000])[torch.randint(0, 2, (n,), generator=g)][m]
    elif gen == "lanes":
        # Lanes in the row-major view: a 16-datum bfp8 group is 16 consecutive columns of one row.
        rows = x.reshape(-1, shape[-1]).view(torch.int16)
        r_idx = torch.arange(rows.shape[0]).unsqueeze(1)
        c_idx = torch.arange(rows.shape[1]).unsqueeze(0)
        group = r_idx * (rows.shape[1] // 16) + c_idx // 16
        lane = c_idx % 16
        rows[lane == (5 * group) % 16] = _bits([0x7FC1])[0]
        rows[lane == (5 * group + 3) % 16] = _bits([0x7F80])[0]
    elif gen == "sparse":
        count = max(1, n // 4096)
        pos = torch.randint(0, n, (count,), generator=g)
        flat[pos] = _bits([0xFFC3])[0]
        pos = torch.randint(0, n, (count,), generator=g)
        flat[pos] = _bits([0xFF80])[0]
    elif gen == "specials":
        return _SUITE_INPUT(shape, {"input_gen": "bf16_specials", "seed": seed})
    else:
        raise ValueError(gen)
    return x


def _custom(name, shape, buffer, memory_config=None, memory_layout=spec.INTERLEAVED, shard_spec=None):
    return spec._case(
        name,
        "nsf",
        shape,
        BF8B,
        TILE,
        buffer,
        RM,
        memory_config=memory_config,
        memory_layout=memory_layout,
        shard_spec=shard_spec,
    )


SCENARIOS = {
    "c29": spec.scenario_of(29),  # R3, L1 -> L1, 1- and 2-block cores
    "c43": spec.scenario_of(43),  # R3, one tile column, ~10 one-tile blocks per core
    "c20": spec.scenario_of(20),  # R4 block-sharded, one tile per core
    "c37": spec.scenario_of(37),  # R4 height-sharded, 3 x 8 tiles per core, last shard partial
    "c48": spec.scenario_of(48),  # R4 height-sharded, 3 x 4 tiles per core
    # partial tile-rows: H = 40 (each image's second tile-row has 8 live rows)
    "h40": _custom("h40", (1, 6, 40, 256), L1, memory_config=spec.L1_INTERLEAVED),
    # DRAM in, DRAM out, 16-tile rows
    "dram": _custom("dram", (1, 4, 96, 512), DRAM),
    # many tile-rows per core (one-column blocks, deep pipelines): holds settle every block
    "tall": _custom("tall", (1, 1, 32768, 32), DRAM),
    # wide rows: 64 tile columns, blocks cut in column spans
    "wide": _custom("wide", (1, 1, 64, 2048), DRAM),
}
GENS = ["dense", "lanes", "sparse", "specials"]


@pytest.mark.parametrize("gen", GENS)
@pytest.mark.parametrize("case", list(SCENARIOS))
def test_nan_dense(case, gen, device, monkeypatch):
    scenario = SCENARIOS[case]
    if scenario["shard_spec"] is not None:
        grid = device.compute_with_storage_grid_size()
        for _, (x1, y1) in scenario["shard_spec"]["grid"]:
            if x1 > grid.x - 1 or y1 > grid.y - 1:
                pytest.skip("shard grid exceeds the device grid")
    monkeypatch.setattr(helpers, "make_torch_input", lambda shape, extras: make_input(shape, gen, extras["seed"]))
    helpers.run_g6_to_layout(
        (scenario,),
        dtype=scenario["dtype"],
        layout=scenario["layout"],
        output_dtype=helpers.expected_output_dtype(scenario),
        memory_layout=scenario["memory_layout"],
        device=device,
        extras={"seed": 1000 + GENS.index(gen), "gate": "exact"},
    )
