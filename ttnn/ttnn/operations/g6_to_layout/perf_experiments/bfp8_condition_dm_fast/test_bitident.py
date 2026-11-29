# Bit identity of the bfp8_condition_dm_fast variants against the op as it is in the tree (both in one
# process), on the R6 cells (q3, c16) and synthetic R6 shapes.
#   scripts/run_safe_pytest.sh <this file> -o addopts="-vvs -ra" --import-mode=prepend [-k <variant>]
import importlib.util
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import ttnn

HERE = Path(__file__).resolve().parent
import ttnn.operations.g6_to_layout  # noqa: E402,F401

op = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]

_spec = importlib.util.spec_from_file_location("pd_bfp8dm", HERE / "pd_bfp8dm.py")
pd = importlib.util.module_from_spec(_spec)
sys.modules["pd_bfp8dm"] = pd
_spec.loader.exec_module(pd)
ORIG = (op.G6ToLayoutProgram, op.ShardPlacement, op.compute_plan)
NEW = (pd.G6ToLayoutProgram, pd.ShardPlacement, pd.compute_plan)


def _use(impl, variant=""):
    op.G6ToLayoutProgram, op.ShardPlacement, op.compute_plan = impl
    op._PLAN_CACHE.clear()
    op._PROGRAM_CACHE.clear()
    tokens = [t for t in variant.split(",") if t]
    os.environ["BFP8DM_DEFINES"] = ",".join(t for t in tokens if "=" not in t)
    os.environ["BFP8DM_HELPERS"] = "0"
    os.environ["BFP8DM_PLACE"] = "0"
    os.environ["BFP8DM_AUTO"] = "0"
    for t in tokens:
        if t.startswith("AUTO="):
            os.environ["BFP8DM_AUTO"] = t.split("=")[1]
        if t.startswith("HELPERS="):
            os.environ["BFP8DM_HELPERS"] = t.split("=")[1]
        if t.startswith("PLACE="):
            os.environ["BFP8DM_PLACE"] = t.split("=")[1]


def _gen(seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def group_scales(shape, seed=460, scale_seed=461):
    base = torch.randn(shape, generator=_gen(seed))
    groups = -(-shape[-1] // 16)
    k = torch.randint(-8, 9, (*shape[:-1], groups), generator=_gen(scale_seed))
    scale = torch.pow(2.0, k).repeat_interleave(16, dim=-1)[..., : shape[-1]]
    return (base * scale).to(torch.bfloat16)


def all_ones(shape, seed=7):
    x = torch.randn(shape, generator=_gen(seed)).to(torch.bfloat16)
    v = x.view(torch.int16)
    v |= 0x007F
    return x


def sprinkle_ones(shape, seed=9, every=5):
    x = group_scales(shape, seed, seed + 1)
    v = x.view(torch.int16).reshape(-1)
    v[::every] |= 0x007F
    return x


def specials(shape, seed=1234):
    g = _gen(seed)
    x = torch.randn(shape, dtype=torch.bfloat16, generator=g)
    flat = x.reshape(-1).view(torch.int16)
    bits = [0x8000, 0x0001, 0x8001, 0x007F, 0x7F80, 0xFF80, 0x7FC1, 0x3FFF, 0xBF7F]
    count = max(1, flat.numel() // 50)
    pos = torch.randint(0, flat.numel(), (count,), generator=g)
    table = torch.tensor([b - 0x10000 if b >= 0x8000 else b for b in bits], dtype=torch.int16)
    flat[pos] = table[torch.randint(0, len(bits), (count,), generator=g)]
    return x


DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
CASES = {
    "q3": ((1, 1, 32, 256), group_scales, DRAM),
    "c16": ((1, 1, 1, 256), lambda s: torch.randn(s, generator=_gen(0)).to(torch.bfloat16), DRAM),
    "c16_ones": ((1, 1, 1, 256), all_ones, DRAM),
    "q3_ones": ((1, 1, 32, 256), all_ones, DRAM),
    "q3_sprinkle": ((1, 1, 32, 256), sprinkle_ones, DRAM),
    "tail_w200": ((1, 1, 32, 200), sprinkle_ones, DRAM),
    "tail_h40_w72": ((1, 3, 40, 72), sprinkle_ones, DRAM),
    "tail_w24_ones": ((1, 2, 64, 24), all_ones, DRAM),
    "multi_2048x256": ((1, 1, 2048, 256), sprinkle_ones, DRAM),
    "multi_96x4096": ((1, 1, 96, 4096), sprinkle_ones, DRAM),
    "l1_256x2048": ((1, 1, 256, 2048), sprinkle_ones, L1),
    "l1_64x256": ((1, 1, 64, 256), sprinkle_ones, L1),
    "specials_64x256": ((1, 1, 64, 256), specials, DRAM),
}

VARIANTS = {
    "same": "",
    "flat": "BFP8DM_FLAT",
    "flat_dcache": "BFP8DM_FLAT,BFP8DM_DCACHE",
    "split": "BFP8DM_SPLIT",
    "split_flat_dcache": "BFP8DM_FLAT,BFP8DM_DCACHE,BFP8DM_SPLIT",
    "helpers2": "BFP8DM_FLAT,BFP8DM_DCACHE,HELPERS=2",
    "helpers4": "BFP8DM_FLAT,BFP8DM_DCACHE,HELPERS=4",
    "helpers8": "BFP8DM_FLAT,BFP8DM_DCACHE,HELPERS=8",
    "flags2": "BFP8DM_FLAT,BFP8DM_DCACHE,BFP8DM_PART_FLAGS,HELPERS=2",
    "flags4": "BFP8DM_FLAT,BFP8DM_DCACHE,BFP8DM_PART_FLAGS,HELPERS=4",
    "place_flags2": "BFP8DM_FLAT,BFP8DM_DCACHE,BFP8DM_PART_FLAGS,HELPERS=2,PLACE=1",
    "place_split": "BFP8DM_FLAT,BFP8DM_DCACHE,BFP8DM_SPLIT,PLACE=1",
    "auto": "BFP8DM_FLAT,BFP8DM_DCACHE,BFP8DM_PART_FLAGS,HELPERS=2,PLACE=1,AUTO=1",
}


@pytest.mark.parametrize("variant", ["auto", "place_flags2", "flags2", "helpers2"])
def test_stress_alternating(device, variant):
    """Flag ordering / stale-stage stress: alternate two different inputs of one shape for many launches
    on the same program; each output must equal the reference of its own input."""
    for shape in ((1, 1, 32, 256), (1, 3, 40, 72)):
        xa, xb = sprinkle_ones(shape, 11), all_ones(shape, 12)
        _use(ORIG)
        ra, rb = _run(device, xa, DRAM), _run(device, xb, DRAM)
        _use(NEW, VARIANTS[variant])
        ta = ttnn.from_torch(xa, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM)
        tb = ttnn.from_torch(xb, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=DRAM)
        bad = 0
        for i in range(40):
            t, r = (ta, ra) if i % 2 == 0 else (tb, rb)
            y = ttnn.to_torch(op.g6_to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)).float()
            bad += int(not torch.equal(y.view(torch.int32), r.view(torch.int32)))
        note = _helper_note()
        _use(ORIG)
        print(f"STRESS {variant} shape={shape} launches=40 mismatches={bad} {note}")
        assert bad == 0


def _run(device, x, mem, launches=1):
    t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem)
    outs = [ttnn.to_torch(op.g6_to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)).float() for _ in range(launches)]
    for o in outs[1:]:
        assert torch.equal(o.view(torch.int32), outs[0].view(torch.int32)), "launches differ"
    return outs[0]


def _helper_note():
    progs = list(op._PROGRAM_CACHE.values())
    rh = getattr(progs[0], "row_helpers", None) if progs else None
    return "-" if rh is None else f"helpers={len(rh[1])}cores,rows/part={rh[2]}"


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_bitident(device, variant):
    if os.environ.get("BFP8DM_EXTRA"):
        VARIANTS[variant] = VARIANTS[variant] + "," + os.environ["BFP8DM_EXTRA"]
    bad = []
    for name, (shape, gen, mem) in CASES.items():
        x = gen(shape)
        _use(ORIG)
        ref = _run(device, x, mem)
        _use(NEW, VARIANTS[variant])
        got = _run(device, x, mem, launches=3)
        note = _helper_note()
        _use(ORIG)
        same = torch.equal(ref.view(torch.int32), got.view(torch.int32))
        diff = (ref.view(torch.int32) != got.view(torch.int32)).sum().item()
        print(f"BITIDENT {variant} {name} shape={shape} {'OK' if same else 'DIFF'} ndiff={diff} {note}")
        if not same:
            bad.append(name)
    assert not bad, f"{variant}: not bit-identical on {bad}"
