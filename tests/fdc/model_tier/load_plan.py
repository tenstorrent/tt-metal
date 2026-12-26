# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Load plan of the FDC model tier, CPU only: expert and KV placement, UBB map, hot target, router bias.

Stdlib only, so the unit tests run anywhere with --noconftest. Placement follows the random-init (state-dict) path of
the MoE block: block chip n = e // epc, block coord (n // TP, n % TP), mesh coord = block coord when sp_axis is 0 and
transposed when it is 1 (moe_block.py to_mesh_order).
"""

from dataclasses import dataclass

UBB_ROWS, UBB_COLS = 4, 2  # one UBB tray = a 4x2 block of the 8x4 mesh
PATTERNS = ("average", "hot-chip", "hot-ubb")
TRAYS = range(1, 5)
ASICS = range(1, 9)


class LoadPlanError(ValueError):
    """A load request that cannot be planned; the runner exits 2 on it, before any device work."""


@dataclass(frozen=True)
class Stage:
    name: str
    rows: int
    cols: int
    sp_axis: int
    chunk: int
    whole_ubbs: bool  # False: the narrowed chips hold no complete UBB, so --hot-ubb has no meaning

    @property
    def chips(self) -> int:
        return self.rows * self.cols

    @property
    def tp(self) -> int:
        return self.cols if self.sp_axis == 0 else self.rows


@dataclass(frozen=True)
class Model:
    name: str
    experts: int
    top_k: int


STAGES = {
    "8x4": Stage("8x4", 8, 4, 0, 5120, True),
    # every prefill stage runs SP on mesh axis 0 (runner_utils.SP_AXIS); the tray half's ring carries TP
    "4x4": Stage("4x4", 4, 4, 0, 2560, True),
    # SUBTORUS_4X4_ENV keeps devices 2,3,6,7,...: part of several trays, no whole UBB
    "4x4-subtorus": Stage("4x4-subtorus", 4, 4, 0, 2560, False),
}

MODELS = {
    "glm-5.3": Model("glm-5.3", 256, 8),
    "kimi-k3.1": Model("kimi-k3.1", 896, 16),
}

TESTS = {
    "glm-5.3-l6": "glm-5.3",
    "glm-5.3-l7": "glm-5.3",
    "kimi-k3.1-l1": "kimi-k3.1",
    "kimi-k3.1-l3": "kimi-k3.1",
}


def experts_per_chip(model: Model, stage: Stage) -> int:
    if model.experts % stage.chips:
        raise LoadPlanError(f"{model.name}: {model.experts} experts do not split over {stage.chips} chips")
    return model.experts // stage.chips


def _block_of_mesh(mesh: tuple[int, int], stage: Stage) -> tuple[int, int]:
    r, c = mesh
    return (r, c) if stage.sp_axis == 0 else (c, r)


def block_chip(mesh: tuple[int, int], stage: Stage) -> int:
    """Index n of the block chip at a mesh coord."""
    s, t = _block_of_mesh(mesh, stage)
    return s * stage.tp + t


def mesh_of_block_chip(n: int, stage: Stage) -> tuple[int, int]:
    s, t = divmod(n, stage.tp)
    return (s, t) if stage.sp_axis == 0 else (t, s)


def expert_mesh(e: int, model: Model, stage: Stage) -> tuple[int, int]:
    return mesh_of_block_chip(e // experts_per_chip(model, stage), stage)


def chip_experts(mesh: tuple[int, int], model: Model, stage: Stage) -> range:
    epc = experts_per_chip(model, stage)
    n = block_chip(mesh, stage)
    return range(n * epc, (n + 1) * epc)


def kv_stripe(mesh: tuple[int, int], stage: Stage) -> int:
    """KV stripe of each chunk held by a chip: SP position s, TP position t -> s * TP + t."""
    return block_chip(mesh, stage)


def placement_rule(stage: Stage) -> str:
    tp = stage.tp
    coord = f"(n//{tp}, n%{tp})" if stage.sp_axis == 0 else f"(n%{tp}, n//{tp})"
    return f"e//epc -> mesh {coord}, sp_axis {stage.sp_axis}"


def ubb_of(mesh: tuple[int, int], stage: Stage) -> int:
    r, c = mesh
    return r // UBB_ROWS + (stage.rows // UBB_ROWS) * (c // UBB_COLS)


def ubb_count(stage: Stage) -> int:
    return (stage.rows // UBB_ROWS) * (stage.cols // UBB_COLS)


def ubb_chips(u: int, stage: Stage) -> list[tuple[int, int]]:
    return [(r, c) for c in range(stage.cols) for r in range(stage.rows) if ubb_of((r, c), stage) == u]


def ranges(values) -> list[list[int]]:
    """Sorted ints as inclusive [first, last] runs."""
    out = []
    for v in sorted(set(values)):
        if out and v == out[-1][1] + 1:
            out[-1][1] = v
        else:
            out.append([v, v])
    return out


def bias_vector(experts: int, hot_experts, hot_bias: float) -> list[float]:
    """Router score bias: hot_bias on the hot experts, 0 elsewhere; all zeros for average load."""
    hot = set(hot_experts)
    return [hot_bias if e in hot else 0.0 for e in range(experts)]


def _mesh_in_stage(mesh, stage: Stage) -> tuple[int, int]:
    r, c = mesh
    if not (0 <= r < stage.rows and 0 <= c < stage.cols):
        raise LoadPlanError(
            f"mesh ({r},{c}) is outside the {stage.name} mesh (rows 0-{stage.rows - 1}, cols 0-{stage.cols - 1})"
        )
    return (r, c)


def _from_chip_map(chip_map, stage: Stage, match, what: str) -> list[tuple[int, int]]:
    """Mesh coords of the chip-map entries that match; the map is the test's own `mesh -> bdf tray asic` lines."""
    if not chip_map:
        raise LoadPlanError(f"{what}: no chip map to resolve a physical target")
    if len(chip_map) != stage.chips:
        raise LoadPlanError(f"{what}: chip map has {len(chip_map)} chips, stage {stage.name} has {stage.chips}")
    hits = sorted(_mesh_in_stage(tuple(ch["mesh"]), stage) for ch in chip_map if match(ch))
    if not hits:
        raise LoadPlanError(f"{what} is not on the {stage.name} chips")
    return hits


def check_target(pattern: str, stage: Stage, hot_chip=None, hot_ubb=None, hot_asic=None, hot_tray=None) -> str | None:
    """hot_from of a valid pattern and target: None (average), "mesh" or "physical". Every bad combination raises.
    Whether a physical target is on the stage's chips needs a chip map: resolve_hot checks that."""
    if pattern not in PATTERNS:
        raise LoadPlanError(f"unknown load pattern {pattern!r}; one of {', '.join(PATTERNS)}")
    given = {
        k
        for k, v in (("hot_chip", hot_chip), ("hot_ubb", hot_ubb), ("hot_asic", hot_asic), ("hot_tray", hot_tray))
        if v is not None
    }
    allowed = {"average": set(), "hot-chip": {"hot_chip", "hot_asic"}, "hot-ubb": {"hot_ubb", "hot_tray"}}[pattern]
    if given - allowed:
        raise LoadPlanError(f"{', '.join(sorted(given - allowed))} does not match --load {pattern}")
    if len(given) > 1:
        raise LoadPlanError(f"give one hot target, not {' and '.join(sorted(given))}")
    if pattern == "average":
        return None
    if not given:
        raise LoadPlanError(f"--load {pattern} needs a hot target")
    if hot_chip is not None:
        _mesh_in_stage(tuple(hot_chip), stage)
        return "mesh"
    if hot_ubb is not None:
        if not stage.whole_ubbs:
            raise LoadPlanError(f"--hot-ubb: stage {stage.name} holds no whole UBB; use --hot-tray")
        if not 0 <= hot_ubb < ubb_count(stage):
            raise LoadPlanError(f"--hot-ubb {hot_ubb} is out of range 0-{ubb_count(stage) - 1} for {stage.name}")
        return "mesh"
    tray = hot_asic[0] if hot_asic is not None else hot_tray
    if tray not in TRAYS:
        raise LoadPlanError(f"tray {tray} is out of range {TRAYS[0]}-{TRAYS[-1]}")
    if hot_asic is not None and hot_asic[1] not in ASICS:
        raise LoadPlanError(f"asic {hot_asic[1]} is out of range {ASICS[0]}-{ASICS[-1]}")
    return "physical"


def resolve_hot(
    pattern: str,
    stage: Stage,
    hot_chip=None,
    hot_ubb=None,
    hot_asic=None,
    hot_tray=None,
    chip_map=None,
) -> tuple[str | None, list[tuple[int, int]]]:
    """(hot_from, hot mesh coords) for a pattern; (None, []) for average. Every bad combination raises."""
    hot_from = check_target(pattern, stage, hot_chip, hot_ubb, hot_asic, hot_tray)
    if hot_from is None:
        return None, []
    if hot_chip is not None:
        return "mesh", [tuple(hot_chip)]
    if hot_ubb is not None:
        return "mesh", ubb_chips(hot_ubb, stage)
    if hot_asic is not None:
        tray, asic = hot_asic
        return "physical", _from_chip_map(
            chip_map, stage, lambda ch: ch.get("tray") == tray and ch.get("asic") == asic, f"tray {tray} asic {asic}"
        )
    return "physical", _from_chip_map(chip_map, stage, lambda ch: ch.get("tray") == hot_tray, f"tray {hot_tray}")


def plan(
    test: str,
    stage_name: str,
    pattern: str,
    hot_bias: float,
    hot_chip=None,
    hot_ubb=None,
    hot_asic=None,
    hot_tray=None,
    chip_map=None,
    steered_indexer: bool = False,
) -> dict:
    """The requested load of one step, as written to load_plan.json and load.json `requested`."""
    if test not in TESTS:
        raise LoadPlanError(f"unknown test {test!r}; one of {', '.join(TESTS)}")
    if stage_name not in STAGES:
        raise LoadPlanError(f"unknown stage {stage_name!r}; one of {', '.join(STAGES)}")
    model, stage = MODELS[TESTS[test]], STAGES[stage_name]
    epc = experts_per_chip(model, stage)
    hot_from, hot_mesh = resolve_hot(pattern, stage, hot_chip, hot_ubb, hot_asic, hot_tray, chip_map)
    hot_experts = sorted(e for m in hot_mesh for e in chip_experts(m, model, stage))
    out = {
        "test": test,
        "model": model.name,
        "stage": stage.name,
        "mesh_shape": [stage.rows, stage.cols],
        "sp_axis": stage.sp_axis,
        "chunk": stage.chunk,
        "experts": model.experts,
        "top_k": model.top_k,
        "experts_per_chip": epc,
        "placement": placement_rule(stage),
        "pattern": pattern,
        "moe_rows_per_chunk": stage.chunk * model.top_k,
        "bias": {"hot": hot_bias if hot_mesh else 0.0, "cold": 0.0, "hot_experts": ranges(hot_experts)},
    }
    if hot_mesh:
        out["hot_from"] = hot_from
        out["hot_mesh"] = [list(m) for m in hot_mesh]
        out["requested"] = {"moe_hot_share": 1.0}
        if steered_indexer:
            out["hot_kv_stripes"] = sorted(kv_stripe(m, stage) for m in hot_mesh)
            out["requested"]["idx_hot_share"] = 1.0
    return out
