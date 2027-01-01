# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks of C2S with references (REF2VA): the reference blocks per stage, the window mask with reference
rows, the request keys, and the PDD class's two hooks. No device.

Three groups: standard library only (the row counts of four reference layouts at 5 / 10 / 15 s per stage grid for
both `ref_pool` modes, the clean plans of the four pipelines, the mask-cache budget, source claims); torch (the
layouts through `C2SReferenceBlocks`, the DCT pooling of a T-frame block and its re-insertion, the window mask
keeping the blocks dense, the request keys, the PDD contract); ttnn, under pytest in the tree (the window-mask
layout with reference rows, a stand-in run of the mixin through `__call__` with fabricated encoders, the PDD hooks).
Runs under pytest and as a plain script by path on a machine without ttnn:

    python3 -I test_c2s_references_minimax_h3.py            (tree root = four folders up, or C2S_TREE_ROOT)
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import math
import sys
import types
from pathlib import Path

try:
    import torch
except ImportError:  # no torch here: the standard-library group only
    torch = None

HERE = Path(__file__).resolve().parent


def _local_module(name: str):
    """A module of this folder: by its relative import under pytest in the tree, else by path (a plain-script run)."""
    if __package__:
        try:
            return importlib.import_module(f".{name}", __package__)
        except ImportError:
            pass
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


S = _local_module("c2s_cpu_test_support")
raises, _load, _source, _module_constants = S.raises, S.load_module, S.source, S.module_constants
skip, _need_torch, _need_ttnn = S.skip, S.need_torch, S.need_ttnn
TREE_ROOT, shifted, clean_config, clean_request = S.TREE_ROOT, S.shifted, S.clean_config, S.clean_request
SPATIAL, TOKEN_GRIDS, FULL_LATENT, LATENT_GRIDS = S.SPATIAL, S.TOKEN_GRIDS, S.FULL_LATENT, S.LATENT_GRIDS
CHANNELS, PATCH, VIDEO_SHIFT, AUDIO_SHIFT = S.CHANNELS, S.PATCH, S.VIDEO_SHIFT, S.AUDIO_SHIFT
FLASH_RAW_GRID, HYPERFLOW_RAW_GRID = S.FLASH_RAW_GRID, S.HYPERFLOW_RAW_GRID


# --------------------------------------------------------------------------------------------- served sizes

AUDIO_CHANNELS = 3  # the stand-in's audio latent width (shape only)
# Duration -> (frames, latent frames, audio latents): 124 / 243 / 362 frames = 17n + 5 -> 5n + 2 latent frames;
# audio = round(frames / 24 * 40).
DURATIONS = {5: (124, 37, 207), 10: (243, 72, 405), 15: (362, 107, 603)}
# The PDD-8 export's grid (`pdd_minimax_h3`): 32 heads, 8 forwards, uniform blocks.
PDD_STEPS, PDD_STEP_INDICES, PDD_MAX_T = 32, (0, 4, 8, 12, 16, 20, 24, 28, 32), 0.999

# Four reference layouts (images, then videos, then audio files, in packed order) with the clip seconds and whether
# a video carries its soundtrack (M's 5 s video is loaded silent, as the PDD bench does: three audio references).
ROWS = {
    "L": {"images": 1, "videos": [(2.0, True)], "audios": [2.0]},
    "M": {"images": 3, "videos": [(2.0, True), (5.0, False)], "audios": [2.0, 5.0]},
    "H": {"images": 6, "videos": [(2.0, False), (5.0, False), (7.084, False)], "audios": [2.0, 5.0, 7.04]},
    "V": {"images": 0, "videos": [(8.0, True)], "audios": []},
}
# Text rows (the prompt plus the conditioner's vision blocks and labels) per layout and length (label tokens
# estimated, so +-50 against the tokenizer).
TEXT_ROWS = {"L": {5: 3119, 10: 3119, 15: 3119}, "M": {5: 10263, 10: 10263, 15: 10263}, "H": {5: 19439, 10: 21471, 15: 21471}, "V": {5: 6151, 10: 8183, 15: 8183}}  # fmt: skip
# Audio latents per sounded clip, cut to the generated duration, keyed by (layout, seconds): one entry per sounded
# clip in packed order (the 2 s soundtrack decodes to 81 latents, the 2 s file to 80, the 5 s file to 200, ...).
AUDIO_LATENTS = {
    ("L", 5): [81, 80], ("L", 10): [81, 80], ("L", 15): [81, 80],
    ("M", 5): [81, 80, 200], ("M", 10): [81, 80, 200], ("M", 15): [81, 80, 200],
    ("H", 5): [80, 200, 207], ("H", 10): [80, 200, 282], ("H", 15): [80, 200, 282],
    ("V", 5): [207], ("V", 10): [320], ("V", 15): [320],
}  # fmt: skip
# Expected totals at the full grid and at 12x21 tokens for both pools.
FULL_TOTALS = {"L": (54255, 89931, 125607), "M": (96071, 131747, 167423), "H": (145819, 193757, 229433), "V": (81571, 139665, 175341)}  # fmt: skip
COARSE_TOTALS = {  # (b) pooled / (a) at the references' own grid, at 12x21 tokens
    "L": ((16455, 25671, 34887), (26283, 35499, 44715)),
    "M": ((32567, 41783, 50999), (68099, 77315, 86531)),
    "H": ((52075, 65993, 75209), (117847, 139325, 148541)),
    "V": ((25627, 42141, 51357), (53599, 85233, 94449)),
}


def pdd_node_sigmas(shift: float, step_indices=PDD_STEP_INDICES, pdd_steps: int = PDD_STEPS, max_t: float = PDD_MAX_T):
    """`MiniMaxH3PDDContract.node_sigmas` in plain Python: the fine grid linspace(max_t, 0, pdd_steps + 1) at the
    block boundaries through the rational shift `s u M / (u (s - 1) + M)` (M = max_t a fixed point)."""
    fine = [max_t * (1.0 - i / pdd_steps) for i in range(pdd_steps + 1)]
    nodes = [fine[i] for i in step_indices]
    return [shift * u * max_t / (u * (shift - 1.0) + max_t) if shift != 1.0 else u for u in nodes]


def trim_num_frames(frames: int) -> int:
    return max(1, (frames - 5) // 17) * 17 + 5


def latent_frames_of(frames: int) -> int:
    return (frames - 5) // 17 * 5 + 2


def clip_latent_frames(seconds: float, target_frames: int) -> int:
    """A reference video's latent frames: 24 fps frames cut to the target's count, trimmed down to 17n + 5."""
    return latent_frames_of(trim_num_frames(min(round(seconds * 24), target_frames)))


def row_blocks(row: str, seconds: int) -> list:
    """The reference blocks of a layout at `seconds`, in packed order, as plain dicts: kind, has_audio, latent
    frames, grid (every 16:9 reference lands on the full 48x84 grid under `match`), audio latents."""
    frames, _, _ = DURATIONS[seconds]
    spec = ROWS[row]
    audio = list(AUDIO_LATENTS[(row, seconds)])
    blocks = [
        {"kind": "image", "has_audio": False, "frames": 1, "grid": FULL_LATENT, "audio": 0}
        for _ in range(spec["images"])
    ]
    for clip_s, sound in spec["videos"]:
        blocks.append(
            {
                "kind": "video",
                "has_audio": sound,
                "frames": clip_latent_frames(clip_s, frames),
                "grid": FULL_LATENT,
                "audio": audio.pop(0) if sound else 0,
            }
        )
    for _ in spec["audios"]:
        blocks.append({"kind": "audio", "has_audio": True, "frames": 0, "grid": None, "audio": audio.pop(0)})
    assert not audio
    return blocks


def pooled_grid_plain(grid, full, stage, patch=(2, 2)):
    """`c2s_minimax_h3.pooled_reference_grid` in plain Python (the stdlib group's copy)."""
    if tuple(stage) == tuple(full):
        return tuple(grid)
    return tuple(max(p, int(math.floor(g * s / f / p + 0.5)) * p) for g, f, s, p in zip(grid, full, stage, patch))


def row_counts(row: str, seconds: int, latent_grid, pool: str) -> dict:
    """Rows of a stage on `latent_grid` for a layout: text, reference video rows (pooled or not), reference audio
    rows, target audio, target video, the total. Plain arithmetic of the packing rules."""
    _, latent_frames, audio_latents = DURATIONS[seconds]
    video = 0
    for block in row_blocks(row, seconds):
        if block["kind"] == "audio":
            continue
        grid = pooled_grid_plain(block["grid"], FULL_LATENT, latent_grid) if pool == "stage" else block["grid"]
        video += block["frames"] * (grid[0] // 2) * (grid[1] // 2)
    audio = 2 * sum(block["audio"] for block in row_blocks(row, seconds))
    target_video = latent_frames * (latent_grid[0] // 2) * (latent_grid[1] // 2)
    text = TEXT_ROWS[row][seconds]
    total = text + video + audio + 2 * audio_latents + target_video
    return {
        "text": text,
        "ref_video": video,
        "ref_audio": audio,
        "target_audio": 2 * audio_latents,
        "target_video": target_video,
        "total": total,
    }


def _class_attribute(tree: ast.Module, class_name: str, attribute: str):
    """The literal value a class body assigns to `attribute`, or None when the class does not assign it."""
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for statement in node.body:
                if isinstance(statement, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == attribute for t in statement.targets
                ):
                    return ast.literal_eval(statement.value)
    return None


# ------------------------------------------------------------------------------- standard library: rows and plans


def test_reference_rows_per_stage_hold_the_expected_totals():
    """The four layouts at 5 / 10 / 15 s: the full-grid totals and the 12x21 totals of both pools are the expected
    ones; pooling scales every reference video block with the stage grid while the reference audio, the text and
    the target audio never change; `none` keeps the reference rows at every grid."""
    for row in ROWS:
        for index, seconds in enumerate((5, 10, 15)):
            full = row_counts(row, seconds, FULL_LATENT, "stage")
            assert full == row_counts(row, seconds, FULL_LATENT, "none"), (row, seconds)
            assert full["total"] == FULL_TOTALS[row][index], (row, seconds, full)
            pooled = row_counts(row, seconds, (24, 42), "stage")
            plain = row_counts(row, seconds, (24, 42), "none")
            assert pooled["total"] == COARSE_TOTALS[row][0][index], (row, seconds, pooled)
            assert plain["total"] == COARSE_TOTALS[row][1][index], (row, seconds, plain)
            assert pooled["ref_video"] * 4 == full["ref_video"] and plain["ref_video"] == full["ref_video"]
            for key in ("text", "ref_audio", "target_audio"):
                assert pooled[key] == plain[key] == full[key]
            # Every grid of the ladder: the pooled share grows with the grid, the plain share is the reference half.
            for grid in LATENT_GRIDS:
                counts = row_counts(row, seconds, grid, "stage")
                ratio = (grid[0] // 2) * (grid[1] // 2) / (24 * 42)
                assert counts["ref_video"] == round(full["ref_video"] * ratio), (row, seconds, grid)


def test_pooled_reference_grid_rule():
    """The pooled grid of a block: the 16:9 ladder exactly for a full-grid reference, the same ratios for a portrait
    one, whole patches (even) for a square one, the reference's own grid at the full grid."""
    for stage in LATENT_GRIDS:
        assert pooled_grid_plain(FULL_LATENT, FULL_LATENT, stage) == stage
        assert pooled_grid_plain((84, 48), FULL_LATENT, stage) == (stage[1], stage[0])
    assert pooled_grid_plain((62, 62), FULL_LATENT, (24, 42)) == (32, 32)
    assert pooled_grid_plain((62, 62), FULL_LATENT, (32, 56)) == (42, 42)
    assert pooled_grid_plain((62, 62), FULL_LATENT, (40, 70)) == (52, 52)
    assert pooled_grid_plain((62, 62), FULL_LATENT, FULL_LATENT) == (62, 62)
    assert pooled_grid_plain((2, 2), FULL_LATENT, (24, 42)) == (2, 2)  # never below one patch


def test_plans_of_the_four_pipelines_with_reference_rows():
    """The clean plans (delta 0.002) of Base (23/4/3/19), HyperFlow (4/1/3), Flash (2/1/3) and the PDD node grid
    (4/1/3 with uniform blocks; its first sigma is 0.999, the fixed point of the export's rational shift) at every
    length, and the rows of their stages for layout L with both pools; the PDD node sigmas are the expected ones."""
    schedule = _load("c2s_schedule")
    nodes = pdd_node_sigmas(VIDEO_SHIFT)
    assert [round(s, 3) for s in nodes] == [0.999, 0.987, 0.972, 0.951, 0.922, 0.877, 0.799, 0.631, 0.0]
    assert abs(nodes[0] - PDD_MAX_T) < 1e-12 and nodes[-1] == 0.0
    audio_nodes = pdd_node_sigmas(AUDIO_SHIFT)
    assert abs(audio_nodes[0] - PDD_MAX_T) < 1e-12 and audio_nodes[-1] == 0.0 and len(audio_nodes) == 9
    grids = {
        "base": (schedule.shifted_sigmas(50, VIDEO_SHIFT), [23, 4, 3, 19]),
        "hyperflow": (shifted(HYPERFLOW_RAW_GRID, VIDEO_SHIFT), [4, 1, 3]),
        "flash": (shifted(FLASH_RAW_GRID, VIDEO_SHIFT), [2, 1, 3]),
        "pdd": (nodes, [4, 1, 3]),
    }
    for name, (sigmas, counts) in grids.items():
        for seconds, (_, frames, _) in DURATIONS.items():
            plan = schedule.build_plan(list(sigmas), (frames, 24, 42), clean_config(schedule, eta=None))
            assert [stage.count for stage in plan.stages] == counts, (name, seconds)
            assert plan.stages[-1].grid == (frames, 24, 42) and plan.stages[0].grid == (frames, 12, 21)
            assert sum(stage.count for stage in plan.stages) == len(sigmas) - 1
            assert plan.stages[0].sigmas[0] == sigmas[0]
            for stage in plan.stages:
                latent = (stage.grid[1] * 2, stage.grid[2] * 2)
                pooled = row_counts("L", seconds, latent, "stage")["total"]
                plain = row_counts("L", seconds, latent, "none")["total"]
                assert pooled <= plain and (pooled == plain) == (latent == FULL_LATENT), (name, seconds, latent)
    # The PDD head index of every forward across the stages is the forward's own: the stage's first forward plus the
    # loop index, in order 0..7, each once; the pre-scale belongs to the stage whose first forward is 0.
    plan = schedule.build_plan(nodes, (37, 24, 42), clean_config(schedule, eta=None))
    heads = [stage.first + step for stage in plan.stages for step in range(stage.count)]
    assert heads == list(range(8))
    assert [stage.first == 0 for stage in plan.stages] == [True, False, False]


def test_mask_cache_budget_and_prefix_rule():
    """`c2s_mask`: a t2va mask is 29.4 MB per chip (32, the ceiling, fit the mixin's 2 GB budget), a ref2va one
    183.5 MB (10 fit); a request's `mask_cache_mb` (decimal MB, as the constant) goes through the same rule: 960 /
    1600 / 2400 MB hold 5 / 8 / 13 ref2va masks and 32 t2va masks (the ceiling) at every one of them; the prefix of
    a packed layout is everything ahead of the target video rows, which must be the tail."""
    mask = _load("c2s_mask")
    mixin = _module_constants("pipeline_minimax_h3_c2s", ("C2S_MAX_CACHED_MASKS", "C2S_MASK_CACHE_BUDGET_BYTES"))
    t2va = mask.mask_bytes_per_chip(120320, 8, 14)
    ref2va = mask.mask_bytes_per_chip(326656, 8, 14)
    assert t2va == 29_360_128 and ref2va == 183_500_800
    assert mask.mask_cache_entries(t2va, mixin["C2S_MASK_CACHE_BUDGET_BYTES"], mixin["C2S_MAX_CACHED_MASKS"]) == 32
    assert mask.mask_cache_entries(ref2va, mixin["C2S_MASK_CACHE_BUDGET_BYTES"], mixin["C2S_MAX_CACHED_MASKS"]) == 10
    assert mask.mask_cache_entries(10**12, mixin["C2S_MASK_CACHE_BUDGET_BYTES"], 32) == 1
    assert mixin["C2S_MASK_CACHE_BUDGET_BYTES"] == 2_000_000_000 and mixin["C2S_MAX_CACHED_MASKS"] == 32
    for mb, ref_entries in ((960, 5), (1600, 8), (2400, 13)):
        budget = int(mb * 1_000_000)  # the mixin's conversion of the request's MB
        assert mask.mask_cache_entries(ref2va, budget, mixin["C2S_MAX_CACHED_MASKS"]) == ref_entries, mb
        assert mask.mask_cache_entries(t2va, budget, mixin["C2S_MAX_CACHED_MASKS"]) == 32, mb
    assert mask.mask_cache_entries(ref2va, int(100 * 1_000_000), mixin["C2S_MAX_CACHED_MASKS"]) == 1  # under a mask
    assert mask.mask_bytes_per_chip(326656, 8, 14, block_size=256) == 183_500_800 // 16
    # The prefix rule on plain lists: text 100, reference video 2016 (rows 100..2115), soundtrack + audio 80, target
    # audio 20, target video 1260 at the tail of 3476 rows.
    video_indices = list(range(100, 2116)) + list(range(3476 - 1260, 3476))
    assert mask.packed_prefix_rows(3476, 2016, video_indices, (5, 12, 21)) == 3476 - 1260
    assert mask.packed_prefix_rows(1300, 0, None, (5, 12, 21)) == 40
    raises(lambda: mask.packed_prefix_rows(3476, 2016, None, (5, 12, 21)), match="video_indices")
    raises(lambda: mask.packed_prefix_rows(3476, 2016, [i + 1 for i in video_indices], (5, 12, 21)), match="tail")
    raises(lambda: mask.packed_prefix_rows(1000, 0, None, (5, 12, 21)), match="more rows")


def test_c2s_module_source_claims_references():
    """What the mixin, the PDD module and the bench job module say, read from the source (the mixin imports ttnn)."""
    tree = ast.parse(_source("pipeline_minimax_h3_c2s"))
    with_references = {
        node.name
        for node in tree.body
        if isinstance(node, ast.ClassDef) and _class_attribute(tree, node.name, "c2s_references")
    }
    assert with_references == {
        "MiniMaxH3C2SPipeline",
        "MiniMaxH3C2SHyperFlowPipeline",
        "MiniMaxH3C2SFlashPipeline",
        "MiniMaxH3C2SPDDPipeline",
    }
    assert _class_attribute(tree, "MiniMaxH3C2SMixin", "c2s_references") is False
    for name in ("MiniMaxH3C2SFastPipeline", "MiniMaxH3C2STurboPipeline"):
        assert _class_attribute(tree, name, "c2s_references") is None  # the mixin's False
    # The PDD class: VSA on the full-grid stage, the export's forwards + 1 points, the two hooks overridden; the plain
    # PDD module routes its head swap and its pre-scale through those hooks with today's behaviour as the default.
    assert _class_attribute(tree, "MiniMaxH3C2SPDDPipeline", "c2s_vsa_full_grid") is True
    pdd_class = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MiniMaxH3C2SPDDPipeline"
    )
    assert [base.id for base in pdd_class.bases] == ["MiniMaxH3C2SMixin", "MiniMaxH3PDDPipeline"]
    methods = {node.name: node for node in pdd_class.body if isinstance(node, ast.FunctionDef)}
    assert {"_pdd_step_index", "_pdd_prescale"} <= set(methods) and "default_num_inference_steps" not in methods
    assert ast.unparse(methods["_pdd_step_index"].body[-1].value) == "int(ctx.current.first_forward) + int(step)"
    assert ast.unparse(methods["_pdd_prescale"].body[-1].value) == "(1.0, 1.0)"
    assert "int(ctx.current.first_forward) == 0" in ast.unparse(methods["_pdd_prescale"])
    pdd_source = _source("pipeline_minimax_h3_pdd")
    # The step count is the plain class's own: the export's forwards + 1.
    plain_pdd = next(
        node
        for node in ast.parse(pdd_source).body
        if isinstance(node, ast.ClassDef) and node.name == "MiniMaxH3PDDPipeline"
    )
    plain_methods = {node.name: node for node in plain_pdd.body if isinstance(node, ast.FunctionDef)}
    assert ast.unparse(plain_methods["default_num_inference_steps"].body[-1].value) == "self.pdd.num_forwards + 1"
    assert "transformer.set_output_projections(self._step_heads()[self._pdd_step_index(step)])" in pdd_source
    assert "video_scale, audio_scale = self._pdd_prescale(scheduler, audio_scheduler)" in pdd_source
    assert "return float(scheduler.sigmas[0]), float(audio_scheduler.sigmas[0])" in pdd_source
    assert "def _pdd_step_index(self, step: int) -> int:\n" in pdd_source and "        return step\n" in pdd_source
    source = _source("pipeline_minimax_h3_c2s")
    # The refusals, the capture, the blocks at every stage, the audio rows in front, the decode with the counts.
    for claim in (
        "references run in mode 'c2s' (or 'off')",
        "takes no references in c2s mode",
        "a 'start' state cannot go with references",
        "ctx.references = list(references)",
        "blocks = self._reference_blocks(ctx, layout, video_rows, condition_spec, grid, channels, patch)",
        "cond_audio = blocks.num_audio_rows",
        "layout = stage_layout(grid)",
        "condition_spec=None if blocks is None else blocks.spec_at(grid)",
        "stage_rows = video_rows if blocks is None else torch.cat([blocks.rows_at(grid), video_rows])",
        "self._decode_audio(self._prepare_audio_decoder(), audio_rows, num_audio_latents, cond_audio)",
        "unpack_audio_tokens(audio_rows[cond_audio:].clone(), num_audio_latents)",
        '"ref_pool": ctx.request.ref_pool',
        "entries = mask_cache_entries(per_mask, budget, C2S_MAX_CACHED_MASKS)",
    ):
        assert claim in source, claim
    # Mode off is untouched: the off branch of `_denoise_and_decode` still returns the base's call at once, and
    # `encode_prompt` reaches `super()` when nothing is captured.
    assert 'if ctx is None or ctx.request.mode == "off":' in source
    assert "if ctx is not None and ctx.references_in and references:" in source
    helper = _source("c2s_minimax_h3")
    assert "class C2SReferenceBlocks" in helper and "def condition_block_rows" in helper
    assert 'C2S_REF_POOLS = ("stage", "none")' in helper
    sparse = _source("c2s_sparse_minimax_h3")
    assert "packed_prefix_rows(" in sparse and "no condition audio rows" not in sparse
    # The bench job module (plain Python): the reference classes, the keys.
    jobs = _local_module("c2s_bench_jobs")
    assert set(jobs.C2S_REFERENCE_CLASSES) == {"base", "hyperflow", "flash", "pdd"}
    assert {"ref_pool", "vsa_coarse"} <= set(jobs.JOB_KEYS)
    ref_job = {"name": "r", "mode": "c2s", "spatial": {"A": SPATIAL[0], "beta": SPATIAL[1]}, "delta": 0.002, "ref_pool": "stage",
               "assets_dir": "/a", "references": [{"image": "x.jpg"}, {"video": "v.mp4"}, {"audio": "s.wav"}]}  # fmt: skip
    assert jobs.pipeline_spec({"pipeline": {"class": "base"}}, [ref_job]).task == "ref2va"
    flash = {"class": "flash", "flash_path": "/weights/hyperflow-h3-flash"}  # fabricated: the loader checks no path
    pdd = {"class": "pdd", "pdd_export_dir": "/weights/pdd-export"}
    assert jobs.pipeline_spec({"pipeline": flash}, [ref_job]).task == "ref2va"
    assert jobs.pipeline_spec({"pipeline": pdd}, [{**ref_job, "vsa_coarse": True}]).task == "ref2va"
    raises(
        lambda: jobs.pipeline_spec({"pipeline": {"class": "pdd"}}, [ref_job]), match="pdd_export_dir"
    )  # no default path
    raises(
        lambda: jobs.pipeline_spec({"pipeline": {"class": "fast", "lora_path": "/a.safetensors"}}, [ref_job]),
        match="takes no references",
    )
    raises(
        lambda: jobs.pipeline_spec({"pipeline": {"class": "turbo", "lora_path": "/a.safetensors"}}, [ref_job]),
        match="takes no references",
    )


# ------------------------------------------------------------------------------------------- torch: blocks and layouts


def _prepared(row: str, seconds: int) -> list:
    """Fabricated `MiniMaxH3PreparedReference`s of a layout with their geometry resolved (what `encode_references`
    leaves behind), in packed order."""
    ref2va = _load("packing_ref2va")
    out = []
    for block in row_blocks(row, seconds):
        if block["kind"] == "audio":
            out.append(
                ref2va.MiniMaxH3PreparedReference(kind="audio", has_audio=True, num_audio_latents=block["audio"])
            )
        else:
            out.append(
                ref2va.MiniMaxH3PreparedReference(
                    kind=block["kind"],
                    has_audio=block["has_audio"],
                    num_latent_frames=block["frames"],
                    latent_height=block["grid"][0],
                    latent_width=block["grid"][1],
                    num_audio_latents=block["audio"],
                )
            )
    return out


def _text_tags(row: str, seconds: int):
    tags = torch.ones(TEXT_ROWS[row][seconds], dtype=torch.long)
    tags[: 1016 * ROWS[row]["images"]] = 0  # the images' vision blocks are video-tagged
    return tags


def _rows_full(prepared, seed: int = 5):
    """Fabricated augmented reference video rows: every visual block in packed order, at its own (full) grid."""
    visual = [r for r in prepared if r.kind != "audio"]
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(sum(r.num_video_rows for r in visual), CHANNELS * 4, generator=generator)


def test_reference_layout_at_every_stage_grid():
    """`C2SReferenceBlocks.layout_at` for the four layouts at 5 / 10 / 15 s, both pools, every stage grid: the
    layout's condition counts are the blocks', the spec sums are the layout's counts and each video block carries
    its pooled token grid, the blocks sit in packed order right after the text with a video block's soundtrack rows
    immediately before its frames, the target audio and video are the tail, the totals are the expected ones.
    `prepared_at` returns the plain objects when nothing is pooled."""
    _need_torch()
    c2s = _load("c2s_minimax_h3")
    packing = _load("packing")
    for row in ROWS:
        for index, seconds in enumerate((5, 10, 15)):
            _, frames, audio = DURATIONS[seconds]
            prepared = _prepared(row, seconds)
            rows_full = _rows_full(prepared)
            tags = _text_tags(row, seconds)
            text = int(tags.numel())
            for pool in ("stage", "none"):
                blocks = c2s.C2SReferenceBlocks(tuple(prepared), rows_full, FULL_LATENT, CHANNELS, PATCH, pool=pool)
                assert blocks.num_audio_rows == row_counts(row, seconds, FULL_LATENT, pool)["ref_audio"]
                assert all(a is b for a, b in zip(blocks.prepared_at(FULL_LATENT), prepared))
                for grid in LATENT_GRIDS:
                    counts = row_counts(row, seconds, grid, pool)
                    layout = blocks.layout_at(grid, tags, frames, audio)
                    num_cond, num_cond_audio = layout.num_condition_video_rows, layout.num_condition_audio_rows
                    assert num_cond == blocks.num_rows(grid) == counts["ref_video"], (row, seconds, pool, grid)
                    assert num_cond_audio == blocks.num_audio_rows == counts["ref_audio"]
                    assert layout.sequence_length == counts["total"], (row, seconds, pool, grid, layout.sequence_length)
                    rpf = (grid[0] // 2) * (grid[1] // 2)
                    target_video = frames * rpf
                    video_start = layout.sequence_length - target_video
                    assert (
                        int(layout.video_indices[num_cond]) == video_start
                        and int(layout.video_indices[-1]) == layout.sequence_length - 1
                    )
                    assert int(layout.audio_indices[num_cond_audio]) == video_start - 2 * audio
                    assert bool((layout.audio_indices[:num_cond_audio] < video_start - 2 * audio).all())
                    assert bool((layout.token_tags[layout.audio_indices] == packing.MINIMAX_H3_AUDIO_TAG).all())
                    assert bool((layout.token_tags[layout.video_indices] == packing.MINIMAX_H3_VIDEO_TAG).all())
                    spec = blocks.spec_at(grid)
                    assert sum(rows for modality, rows, _ in spec if modality == "video") == num_cond
                    assert sum(rows for modality, rows, _ in spec if modality == "audio") == num_cond_audio
                    # Walk the blocks in packed order: the rows of each spec entry are where the layout put them.
                    cursor = text
                    audio_set = set(layout.audio_indices.tolist())
                    video_set = set(layout.video_indices.tolist())
                    at = [r for r in blocks.prepared_at(grid)]
                    visual_index = 0
                    for modality, rows, region in spec:
                        rows_of = set(range(cursor, cursor + rows))
                        assert rows_of <= (audio_set if modality == "audio" else video_set), (
                            row,
                            seconds,
                            grid,
                            modality,
                        )
                        if modality == "video":
                            reference = [r for r in at if r.kind != "audio"][visual_index]
                            visual_index += 1
                            expected_region = None
                            if reference.kind == "video":
                                expected_region = (
                                    reference.num_latent_frames,
                                    reference.latent_height // 2,
                                    reference.latent_width // 2,
                                )
                            assert region == expected_region
                            own = (reference.latent_height, reference.latent_width)
                            assert own == (
                                pooled_grid_plain(FULL_LATENT, FULL_LATENT, grid) if pool == "stage" else FULL_LATENT
                            )
                        cursor += rows
                    assert cursor == video_start - 2 * audio
                    if pool == "none" or grid == FULL_LATENT:
                        assert all(a is b for a, b in zip(at, prepared))
                    else:
                        assert all((a is b) == (b.kind == "audio") for a, b in zip(at, prepared))
                        for a, b in zip(at, prepared):
                            assert (a.num_latent_frames, a.has_audio, a.num_audio_latents) == (
                                b.num_latent_frames,
                                b.has_audio,
                                b.num_audio_latents,
                            )
                if pool == "stage":
                    assert blocks.layout_at(FULL_LATENT, tags, frames, audio).sequence_length == FULL_TOTALS[row][index]
                    assert (
                        blocks.layout_at((24, 42), tags, frames, audio).sequence_length == COARSE_TOTALS[row][0][index]
                    )
                else:
                    assert (
                        blocks.layout_at((24, 42), tags, frames, audio).sequence_length == COARSE_TOTALS[row][1][index]
                    )
                described = blocks.describe([(24, 42), FULL_LATENT])
                assert described["ref_pool"] == pool and described["count"] == len(prepared)
                assert described["rows_per_stage"][1][1] == rows_full.shape[0]
                assert described["audio_rows"] == blocks.num_audio_rows


def _band_limited(generator, frames: int, tokens_hw: tuple[int, int]):
    """A full-grid latent block of `frames` frames whose DCT lives in the low `tokens_hw`-grid block."""
    spectral = _load("c2s_spectral")
    small = torch.randn(1, CHANNELS, frames, tokens_hw[0] * 2, tokens_hw[1] * 2, generator=generator)
    return small, spectral.spectral_resize(small, FULL_LATENT)


def test_reference_rows_pooling_and_reinsertion():
    """`rows_at`: a copy of the plain rows at the full grid (and at every grid with ref_pool none), per visual block
    the DCT crop of its T frames in one call (a band-limited block round-trips to 1e-3, a middle grid is the exact
    DCT resize of the whole `(1, C, T, H, W)` block), the packed order kept, a re-take equal; the pooled video block
    is the keyframe operator applied to every frame; bad inputs refused."""
    _need_torch()
    c2s = _load("c2s_minimax_h3")
    packing = _load("packing")
    ref2va = _load("packing_ref2va")
    generator = torch.Generator().manual_seed(7)
    small_image, full_image = _band_limited(generator, 1, (12, 21))
    small_video, full_video = _band_limited(generator, 3, (12, 21))
    rows_image = packing.patchify_video_latents(full_image, PATCH)
    rows_video = packing.patchify_video_latents(full_video, PATCH)
    prepared = (
        ref2va.MiniMaxH3PreparedReference(kind="image", num_latent_frames=1, latent_height=48, latent_width=84),
        ref2va.MiniMaxH3PreparedReference(
            kind="video", has_audio=True, num_latent_frames=3, latent_height=48, latent_width=84, num_audio_latents=40
        ),
        ref2va.MiniMaxH3PreparedReference(kind="audio", has_audio=True, num_audio_latents=80),
    )
    rows_full = torch.cat([rows_image, rows_video])
    stage = c2s.C2SReferenceBlocks(prepared, rows_full, FULL_LATENT, CHANNELS, PATCH, pool="stage")
    none = c2s.C2SReferenceBlocks(prepared, rows_full, FULL_LATENT, CHANNELS, PATCH, pool="none")
    assert stage.num_audio_rows == none.num_audio_rows == 240 and stage.kinds == ("image", "video+audio", "audio")
    assert [stage.num_rows(grid) for grid in LATENT_GRIDS] == [4 * 252, 4 * 448, 4 * 700, 4 * 1008]
    assert [none.num_rows(grid) for grid in LATENT_GRIDS] == [4 * 1008] * 4
    # Full grid: a copy, equal bit for bit, not the same storage; ref_pool none: the same at every grid.
    at_full = stage.rows_at(FULL_LATENT)
    assert (
        torch.equal(at_full, rows_full)
        and at_full.data_ptr() != rows_full.data_ptr()
        and at_full.dtype == rows_full.dtype
    )
    for grid in LATENT_GRIDS:
        plain = none.rows_at(grid)
        assert torch.equal(plain, rows_full) and plain.data_ptr() != rows_full.data_ptr()
    # The crop to the blocks' own band returns the small pictures: image first, then the three video frames.
    pooled = stage.rows_at((24, 42))
    assert tuple(pooled.shape) == (4 * 252, CHANNELS * 4)
    back_image = packing.unpatchify_video_tokens(pooled[:252], 1, 24, 42, CHANNELS, PATCH)
    back_video = packing.unpatchify_video_tokens(pooled[252:], 3, 24, 42, CHANNELS, PATCH)
    assert float((back_image - small_image).abs().max()) < 1e-3 and float((back_video - small_video).abs().max()) < 1e-3
    # A middle grid: the exact DCT resize of the whole T-frame block in one call, and the per-frame keyframe operator.
    middle = stage.rows_at((32, 56))
    expected_video = packing.patchify_video_latents(c2s.dct_resize_latents(full_video, 32, 56), PATCH)
    assert float((middle[448:] - expected_video).abs().max()) < 1e-5
    per_frame = torch.cat(
        [
            c2s.keyframe_anchor_rows(rows_video[i * 1008 : (i + 1) * 1008], 1, FULL_LATENT, (32, 56), CHANNELS, PATCH)
            for i in range(3)
        ]
    )
    assert float((middle[448:] - per_frame).abs().max()) < 1e-5
    assert torch.equal(middle[:448], c2s.keyframe_anchor_rows(rows_image, 1, FULL_LATENT, (32, 56), CHANNELS, PATCH))
    assert torch.equal(middle, stage.rows_at((32, 56)))  # a re-take gives the same rows
    assert torch.equal(
        middle,
        torch.cat(
            [
                c2s.condition_block_rows(rows_image, 1, FULL_LATENT, (32, 56), CHANNELS, PATCH),
                c2s.condition_block_rows(rows_video, 3, FULL_LATENT, (32, 56), CHANNELS, PATCH),
            ]
        ),
    )
    # The pooled block grids per stage and the describe() record.
    assert [stage.block_grid(prepared[1], grid) for grid in LATENT_GRIDS] == list(LATENT_GRIDS)
    assert stage.describe([(24, 42)])["rows_per_stage"] == [[[24, 42], 1008, [[24, 42], [24, 42]]]]
    # Bad inputs are refused: a wrong row count, an unresolved geometry, a bad pool, no visual block, a bad kind.
    raises(lambda: c2s.C2SReferenceBlocks(prepared, rows_full[:-1], FULL_LATENT, CHANNELS, PATCH))
    unresolved = (ref2va.MiniMaxH3PreparedReference(kind="image"),)
    raises(lambda: c2s.C2SReferenceBlocks(unresolved, rows_image, FULL_LATENT, CHANNELS, PATCH), match="resolved")
    raises(
        lambda: c2s.C2SReferenceBlocks(prepared, rows_full, FULL_LATENT, CHANNELS, PATCH, pool="dct"), match="ref_pool"
    )
    raises(lambda: c2s.C2SReferenceBlocks(prepared[2:], torch.zeros(0, CHANNELS * 4), FULL_LATENT, CHANNELS, PATCH))
    raises(lambda: c2s.C2SReferenceBlocks(("image",), rows_image, FULL_LATENT, CHANNELS, PATCH))
    raises(lambda: c2s.condition_block_rows(rows_video, 2, FULL_LATENT, (24, 42), CHANNELS, PATCH))
    raises(lambda: c2s.condition_block_rows(rows_video, 3, FULL_LATENT, (23, 42), CHANNELS, PATCH))


def test_pooled_reference_grid_matches_the_plain_rule():
    _need_torch()
    c2s = _load("c2s_minimax_h3")
    for own in (FULL_LATENT, (84, 48), (62, 62), (2, 2), (32, 32)):
        for stage in LATENT_GRIDS:
            assert c2s.pooled_reference_grid(own, FULL_LATENT, stage) == pooled_grid_plain(own, FULL_LATENT, stage), (
                own,
                stage,
            )


def test_window_mask_keeps_reference_blocks_dense():
    """`build_window_block_mask` with a ref2va-sized prefix: every Q block with a real row keeps every K block that
    holds a prefix row (the text, the reference blocks, the soundtracks, the audio references, the target audio),
    every prefix Q block keeps every real K block, and the window still cuts video-video pairs; the prefix of a
    real ref2va layout is everything ahead of the target video."""
    _need_torch()
    mask = _load("c2s_mask")
    c2s = _load("c2s_minimax_h3")
    try:
        import numpy as np
    except ImportError:
        skip("numpy is not installed here")
    # text 20 | image block 64 | soundtrack 16 | video block 192 | audio reference 8 = 300 prefix rows, then the
    # target audio 20 and the target video 4 x 8 x 8 = 256 rows: 576 real rows, padded to 1024 over 4 shards of 256.
    prefix, frames, h_tok, w_tok = 320, 4, 8, 8
    padded, sp = 1024, 4
    built, stats = mask.build_window_block_mask(
        prefix, frames, h_tok, w_tok, padded, (2, 4, 4), sp_factor=sp, nb_pad=32
    )
    built = np.asarray(built)
    assert built.shape == (sp, 32, sp * 32)
    rows_per_shard = padded // sp
    real_rows = prefix + frames * h_tok * w_tok
    blocks = []  # (shard, block, first row, last row) of every block with a real row
    for shard in range(sp):
        for block in range(rows_per_shard // 64):
            start = shard * rows_per_shard + block * 64
            end = min(start + 64, (shard + 1) * rows_per_shard, real_rows)
            if end > start:
                blocks.append((shard, block, start, end))
    prefix_blocks = [b for b in blocks if b[2] < prefix]
    video_only = [b for b in blocks if b[2] >= prefix]
    assert len(prefix_blocks) == 5 and len(video_only) == 4
    for s_q, qb, _, _ in blocks:
        for s_k, kb, _, _ in prefix_blocks:
            assert built[s_q, qb, s_k * 32 + kb], ("a real Q block must keep every prefix K block", s_q, qb, s_k, kb)
    for s_q, qb, _, _ in prefix_blocks:
        for s_k, kb, _, _ in blocks:
            assert built[s_q, qb, s_k * 32 + kb], ("a prefix Q block must keep every real K block", s_q, qb, s_k, kb)
    cut = sum(1 for s_q, qb, _, _ in video_only for s_k, kb, _, _ in video_only if not built[s_q, qb, s_k * 32 + kb])
    assert cut > 0 and stats.kept_fraction < 1.0
    dense, dense_stats = mask.build_window_block_mask(
        prefix, frames, h_tok, w_tok, padded, None, sp_factor=sp, nb_pad=32
    )
    assert dense_stats.kept_fraction > stats.kept_fraction
    # The prefix of a real ref2va layout (the L row at 5 s): text + reference rows + reference audio + target audio.
    prepared = _prepared("L", 5)
    blocks_l = c2s.C2SReferenceBlocks(tuple(prepared), _rows_full(prepared), FULL_LATENT, CHANNELS, PATCH)
    tags = _text_tags("L", 5)
    for grid in LATENT_GRIDS:
        layout = blocks_l.layout_at(grid, tags, 37, 207)
        tokens = (37, grid[0] // 2, grid[1] // 2)
        n_prefix = mask.packed_prefix_rows(
            layout.sequence_length, layout.num_condition_video_rows, layout.video_indices, tokens
        )
        assert n_prefix == int(tags.numel()) + blocks_l.num_rows(grid) + blocks_l.num_audio_rows + 2 * 207
        assert n_prefix == layout.sequence_length - 37 * tokens[1] * tokens[2]


def test_mixin_mask_cache_budget_from_the_request():
    """The mixin's `_window_mask_cache` (read from the source: the module imports ttnn): called without a budget it
    returns the cache as it is, or makes it with the module's constants (the default path, as before); called with
    one it takes the entry count that budget holds (the ceiling stays) and frees and re-makes an existing cache only
    when that count differs from the cache's. A windowed request passes its `mask_cache_mb` (decimal MB; None =
    the constant) once, before its first forward; the per-step bind and the report take the cache as it is."""
    tree = ast.parse(_source("pipeline_minimax_h3_c2s"))
    mixin = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MiniMaxH3C2SMixin")
    method = next(n for n in mixin.body if isinstance(n, ast.FunctionDef) and n.name == "_window_mask_cache")
    assert [arg.arg for arg in method.args.args] == ["self", "budget_bytes"]
    assert ast.unparse(method.args.defaults) == "None"
    body = ast.unparse(method)
    for claim in (
        "if cache is not None and budget_bytes is None:",
        "budget = C2S_MASK_CACHE_BUDGET_BYTES if budget_bytes is None else budget_bytes",
        "entries = mask_cache_entries(per_mask, budget, C2S_MAX_CACHED_MASKS)",
        "if cache.max_entries == entries:",
        "freed = cache.release()",
        "self._c2s_mask_cache = C2SWindowMaskCache(self.mesh_device, self.sp_axis, max_entries=entries)",
    ):
        assert claim in body, claim
    assert body.index("budget_bytes is None:") < body.index("return cache") < body.index("mask_cache_entries(")
    assert body.index("cache.max_entries == entries") < body.index("cache.release()") < body.index("logger.info(")
    source = _source("pipeline_minimax_h3_c2s")
    assert "budget = C2S_MASK_CACHE_BUDGET_BYTES if budget is None else int(budget * 1_000_000)" in source
    assert "ctx.mask_cache_start = self._window_mask_cache(budget).size()" in source
    assert source.count("self._window_mask_cache()") == 2  # the per-step bind and the report
    assert '"mask_cache_mb": ctx.request.mask_cache_mb,' in source


def test_c2s_request_takes_mask_cache_mb():
    """`mask_cache_mb` on the request: a number of MB per chip above 0, int or float, kept as given; null or absent
    = None (the pipeline module's constant). Every mode but off takes it; mode off refuses a value (null passes,
    as for the other keys of every mode but off). `c2s_settings` reports it only when given."""
    _need_torch()
    c2s = _load("c2s_minimax_h3")
    base = clean_request()
    assert "mask_cache_mb" in c2s._REQUEST_KEYS
    assert c2s.C2SRequest.from_any(base).mask_cache_mb is None
    assert c2s.C2SRequest.from_any({**base, "mask_cache_mb": None}).mask_cache_mb is None
    assert c2s.C2SRequest.from_any({**base, "mask_cache_mb": 1600}).mask_cache_mb == 1600
    assert c2s.C2SRequest.from_any({**base, "mask_cache_mb": 2400.5}).mask_cache_mb == 2400.5
    assert c2s.C2SRequest.from_any({**base, "mask_cache_mb": 0.5}).mask_cache_mb == 0.5
    stages = [{"grid": [48, 84], "base_range": [0, 49]}]
    assert c2s.C2SRequest.from_any({"mode": "stages", "stages": stages, "mask_cache_mb": 1600}).mask_cache_mb == 1600
    assert c2s.C2SRequest.from_any({"mode": "fixed_grid", "grid": [48, 84], "mask_cache_mb": 1.5}).mask_cache_mb == 1.5
    for bad in (0, -1, -0.5, "1600", True, False, [1600], {"mb": 1600}, float("nan"), float("inf")):
        raises(lambda bad=bad: c2s.C2SRequest.from_any({**base, "mask_cache_mb": bad}), match="mask_cache_mb")
    assert c2s.C2SRequest.from_any({"mode": "off", "mask_cache_mb": None}).mask_cache_mb is None
    raises(lambda: c2s.C2SRequest.from_any({"mode": "off", "mask_cache_mb": 1600}), match="mode 'off'")
    assert "mask_cache_mb" not in c2s.C2SRequest.from_any(base).c2s_settings()
    assert c2s.C2SRequest.from_any({**base, "mask_cache_mb": 1600}).c2s_settings()["mask_cache_mb"] == 1600


def test_c2s_request_reference_keys():
    """`ref_pool` (stage by default, or none) and `vsa_coarse` (false by default) on the request; mode off takes
    neither."""
    _need_torch()
    c2s = _load("c2s_minimax_h3")
    base = clean_request()
    request = c2s.C2SRequest.from_any(base)
    assert request.ref_pool == "stage" and request.vsa_coarse is False
    assert c2s.C2SRequest.from_any({**base, "ref_pool": "none"}).ref_pool == "none"
    assert c2s.C2SRequest.from_any({**base, "vsa_coarse": True}).vsa_coarse is True
    assert (
        c2s.C2SRequest.from_any(
            {"mode": "stages", "stages": [{"grid": [48, 84], "base_range": [0, 49]}], "ref_pool": "none"}
        ).ref_pool
        == "none"
    )
    raises(lambda: c2s.C2SRequest.from_any({**base, "ref_pool": "dct"}), match="ref_pool")
    raises(lambda: c2s.C2SRequest.from_any({**base, "vsa_coarse": "yes"}), match="vsa_coarse")
    raises(lambda: c2s.C2SRequest.from_any({"mode": "off", "ref_pool": "stage"}), match="mode 'off'")
    raises(lambda: c2s.C2SRequest.from_any({"mode": "off", "vsa_coarse": False}), match="mode 'off'")
    assert c2s.C2S_REF_POOLS == ("stage", "none")


def test_pdd_contract_node_sigmas_and_plan():
    """`MiniMaxH3PDDContract` (pure torch) with the export's shape (32 heads, 8 uniform blocks, shifts 12 / 3): the
    node sigmas are the expected ones, both modalities start at 0.999 and end at 0, the clean plan is 4/1/3 at
    every length, and the fused-head weights of a block sum to the block's sigma span."""
    _need_torch()
    pdd = _load("pdd_minimax_h3")
    schedule = _load("c2s_schedule")
    contract = pdd.MiniMaxH3PDDContract(
        pdd_steps=PDD_STEPS, step_indices=PDD_STEP_INDICES, grid_max_t=PDD_MAX_T, video_shift=VIDEO_SHIFT, audio_shift=AUDIO_SHIFT,
        transformer_component="transformer_ref", vsa_sparsity=0.9, vsa_tile_size=128, vsa_ref_keep_rate=0.1,
    )  # fmt: skip
    assert contract.num_forwards == 8
    video = contract.node_sigmas("video").tolist()
    audio = contract.node_sigmas("audio").tolist()
    assert [round(s, 3) for s in video] == [0.999, 0.987, 0.972, 0.951, 0.922, 0.877, 0.799, 0.631, 0.0]
    assert all(abs(a - b) < 1e-6 for a, b in zip(video, pdd_node_sigmas(VIDEO_SHIFT)))
    assert all(abs(a - b) < 1e-6 for a, b in zip(audio, pdd_node_sigmas(AUDIO_SHIFT)))
    assert abs(video[0] - PDD_MAX_T) < 1e-6 and abs(audio[0] - PDD_MAX_T) < 1e-6 and video[-1] == 0.0 == audio[-1]
    for seconds, (_, frames, _) in DURATIONS.items():
        plan = schedule.build_plan(video, (frames, 24, 42), clean_config(schedule, eta=None))
        assert [stage.count for stage in plan.stages] == [4, 1, 3] and plan.stages[0].sigmas[0] == video[0]
    weights = contract.integration_weights("video")
    for step in range(contract.num_forwards):
        start, end = contract.block(step)
        assert abs(float(weights[start:end].sum()) - (video[step + 1] - video[step])) < 1e-6


# ------------------------------------------------------------------------------------------------- ttnn: the mixin


def _reference_layout_for_sparse(row: str, seconds: int, grid):
    c2s = _load("c2s_minimax_h3")
    prepared = _prepared(row, seconds)
    blocks = c2s.C2SReferenceBlocks(tuple(prepared), _rows_full(prepared), FULL_LATENT, CHANNELS, PATCH)
    _, frames, audio = DURATIONS[seconds]
    return blocks, blocks.layout_at(grid, _text_tags(row, seconds), frames, audio), frames


def test_sparse_layout_takes_reference_rows_as_prefix():
    """`C2SSparseLayout.for_packed_sequence` on real ref2va layouts (the four rows at 5 s, every stage grid): the
    prefix is everything ahead of the target video; the mask at the ref2va capacity is 183.5 MB per chip."""
    _need_torch()
    _need_ttnn()
    sparse = _load("c2s_sparse_minimax_h3")
    for row in ROWS:
        for tokens, grid in zip(TOKEN_GRIDS, LATENT_GRIDS):
            blocks, layout, frames = _reference_layout_for_sparse(row, 5, grid)
            made = sparse.C2SSparseLayout.for_packed_sequence(
                layout, grid=(frames, *tokens), padded_rows=-(-layout.sequence_length // 256) * 256,
                sp_factor=8, max_sequence_length=326656, heads=14,
            )  # fmt: skip
            assert made.n_prefix_rows == layout.sequence_length - frames * tokens[0] * tokens[1]
            assert made.n_prefix_rows == TEXT_ROWS[row][5] + blocks.num_rows(grid) + blocks.num_audio_rows + 2 * 207
            assert made.logical_rows == layout.sequence_length and made.nb_pad == 640
            assert made.mask_bytes_per_chip == 183_500_800


class _StandIn:
    """The mixin on a pipeline object made without its constructor, with fabricated encoders (a shape-only video
    VAE and audio encoder with seeded latents, so the rows carry content) and an Euler stand-in for the base
    `_denoise`."""

    SEED = 3
    FRAMES = 37  # 5 s
    AUDIO = 207
    SAMPLE_RATE = 32000

    def __init__(self):
        import contextlib

        self.mod = _load("pipeline_minimax_h3_c2s")
        self.base_mod = _load("pipeline_minimax_h3")
        self.packing = _load("packing")
        self.ref2va = _load("packing_ref2va")
        self.references = _load("references")
        self.c2s = _load("c2s_minimax_h3")
        self.spectral = _load("c2s_spectral")
        self.contextlib = contextlib
        self.calls: list[dict] = []
        self.decodes: list[dict] = []
        self.audio_decodes: list[dict] = []
        self.prompt_references: list[list] = []
        self.heads: list = []  # the head pairs a PDD stand-in bound, in order

    # ---- the request's references (in-memory media; the pipeline prepares and "encodes" them)

    def request_references(self):
        import numpy as np
        from PIL import Image

        image = Image.new("RGB", (64, 36), (40, 80, 120))
        frames = np.zeros((48, 36, 64, 3), dtype=np.uint8)
        frames[..., 0] = np.arange(48, dtype=np.uint8)[:, None, None]
        frames[0, 0, 0] = (9, 9, 9)
        soundtrack = torch.linspace(-0.5, 0.5, 2 * 64800).reshape(2, 64800)
        waveform = torch.linspace(0.5, -0.5, 2 * 64000).reshape(2, 64000)
        Reference = self.ref2va.MiniMaxH3Reference
        return [
            Reference(image=image),
            Reference(video=frames, fps=24.0, audio=soundtrack, sample_rate=self.SAMPLE_RATE),
            Reference(audio=waveform, sample_rate=self.SAMPLE_RATE),
        ]

    # ---- fabricated encoders (the video VAE and the audio encoder the base `_call_ref2va` calls)

    @staticmethod
    def _moments(pixels, latent_frames: int):
        _, _, frames, height, width = pixels.shape
        h, w = height // 16, width // 16
        generator = torch.Generator().manual_seed(1000003 * frames + 101 * h + w + int(pixels[0, 0, 0, 0, 0]))
        mean = torch.randn(1, CHANNELS, latent_frames, h, w, generator=generator)
        return torch.cat([mean, torch.full_like(mean, -30.0)], dim=1)

    def fake_vae(self):
        stand_in = self
        return types.SimpleNamespace(
            encode_clip=lambda pixels: stand_in._moments(pixels, 1),
            encode=lambda pixels: stand_in._moments(pixels, 5 * ((pixels.shape[2] - 5) // 17) + 2),
        )

    @staticmethod
    def audio_encoder(waveform):
        samples = int(waveform.shape[-1])
        generator = torch.Generator().manual_seed(samples)
        return (torch.randn(2, AUDIO_CHANNELS, samples // 800, generator=generator),)

    @staticmethod
    def text_tags(prepared) -> torch.Tensor:
        images = sum(1 for r in prepared if r.kind == "image")
        videos = sum(1 for r in prepared if r.kind == "video")
        tags = torch.ones(39 + 1016 * images + 2 * 1016 * videos, dtype=torch.long)
        tags[: 1016 * images] = 0
        return tags

    def fake_encode_prompt(self, pipe, prompt, *, keyframes=(), references=()):
        # The prepared objects themselves: `encode_references` fills these same objects in place afterwards.
        self.prompt_references.append(list(references))
        return "embeds", self.text_tags(references)

    euler = staticmethod(S.euler)

    def fake_denoise(
        self,
        pipe,
        transformer,
        layout,
        prompt_embeds,
        video_rows,
        audio_rows,
        scheduler,
        audio_scheduler,
        condition_spec=None,
        **kwargs,
    ):
        ctx = pipe._c2s
        num_cond = int(layout.num_condition_video_rows)
        num_cond_audio = int(layout.num_condition_audio_rows)
        grid = ctx.grid
        rpf = (grid[0] // 2) * (grid[1] // 2)
        assert int(layout.video_indices.numel()) == num_cond + self.FRAMES * rpf, "the layout is not this grid's"
        assert tuple(video_rows.shape) == (num_cond + self.FRAMES * rpf, CHANNELS * 4)
        assert tuple(audio_rows.shape) == (num_cond_audio + 2 * self.AUDIO, AUDIO_CHANNELS)
        spec = [("video", num_cond, None)] if condition_spec is None and num_cond else (condition_spec or [])
        assert (
            sum(r for m, r, _ in spec if m == "video") == num_cond
            and sum(r for m, r, _ in spec if m == "audio") == num_cond_audio
        )
        cond_rows = video_rows[:num_cond].clone()
        cond_audio = audio_rows[:num_cond_audio].clone()
        if ctx.reference_blocks is not None:
            assert (
                num_cond == ctx.reference_blocks.num_rows(grid)
                and num_cond_audio == ctx.reference_blocks.num_audio_rows
            )
            assert torch.equal(
                cond_rows, ctx.reference_blocks.rows_at(grid)
            ), "the stage's reference rows are not the plain rows' crop"
            assert list(condition_spec) == list(ctx.reference_blocks.spec_at(grid))
        endpoints = pipe._step_endpoints(scheduler, audio_scheduler)
        self.calls.append(
            {
                "grid": grid,
                "condition_rows": num_cond,
                "condition_audio_rows": num_cond_audio,
                "spec": list(spec),
                "forwards": int(scheduler.timesteps.numel()),
                "video_sigmas": [float(s) for s in scheduler.sigmas],
                "endpoints": None if endpoints is None else [float(v) for v in endpoints[0]],
                "cond_rows": cond_rows,
                "cond_audio": cond_audio,
                "target_in": video_rows[num_cond:].clone(),
                "audio_in": audio_rows[num_cond_audio:].clone(),
                "vsa_grid": kwargs.get("vsa_grid"),
            }
        )
        on_event = kwargs["on_event"]
        DenoiseStep = self.mod.DenoiseStep

        def after(i, steps, sigma):
            pipe._before_step(transformer, i)
            on_event(DenoiseStep(step=i + 1, total=steps, sigma=sigma))

        target, target_audio = self.euler(
            video_rows[num_cond:], audio_rows[num_cond_audio:], scheduler.sigmas, audio_scheduler.sigmas, after
        )
        video_rows = torch.cat([cond_rows, target])
        audio_rows = torch.cat([cond_audio, target_audio])
        return video_rows, audio_rows

    def fake_decode_video(
        self, pipe, vae, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows
    ):
        self.decodes.append(
            {
                "rows": int(rows.shape[0]),
                "condition_rows": int(num_condition_video_rows),
                "grid": (latent_height, latent_width),
            }
        )
        return torch.zeros(num_latent_frames * 4, 2, 2)

    def fake_decode_audio(self, pipe, audio_decoder, rows, num_audio_latents, num_condition_audio_rows=0):
        self.audio_decodes.append({"rows": int(rows.shape[0]), "condition_rows": int(num_condition_audio_rows)})
        return torch.zeros(2, 16)

    # ---- the pipeline object

    def make_pipeline(self, cls, **extra):
        pipe = object.__new__(cls)
        pipe._c2s = None
        pipe.last_c2s_report = None
        pipe._c2s_mask_cache = None
        pipe.vsa_config = None
        pipe.sol_config = None
        pipe.hyperflow = None
        pipe._warming = False
        pipe._force_bucket = None
        pipe._force_pad_to = None
        pipe._step_cache_setting = None
        pipe.last_step_cache_report = None
        pipe.dynamic_length = True
        pipe.resident_kv_gather_pair = False
        pipe.sp_factor, pipe.tp_factor, pipe.sp_axis = 8, 4, 1
        pipe.max_sequence_length = 326656
        pipe.transformer_config = {"num_attention_heads": 56, "patch_size": PATCH}
        pipe.vae_config = types.SimpleNamespace(
            latent_channels=CHANNELS,
            spatial_compression_ratio=16,
            latents_mean=[0.0] * CHANNELS,
            latents_std=[1.0] * CHANNELS,
        )
        pipe.audio_config = {
            "latent_channels": AUDIO_CHANNELS,
            "latents_mean": [0.0] * AUDIO_CHANNELS,
            "latents_std": [1.0] * AUDIO_CHANNELS,
            # `audio_sampling_rate` is a read-only property of the base class: the product of these rates (800
            # samples per latent) times 40 latents/s = 32 kHz, the rate the references above are fabricated at.
            "decoder_rates": [2, 4, 5, 4, 5],
        }
        assert pipe.audio_sampling_rate == self.SAMPLE_RATE
        pipe.video_shift, pipe.audio_shift = VIDEO_SHIFT, AUDIO_SHIFT
        pipe.mesh_device = types.SimpleNamespace(num_program_cache_entries=lambda: 7)
        pipe.last_seq_len = None
        pipe.last_program_cache_misses = {}
        pipe.vae_output_type = "yuv420"
        pipe._vae = self.fake_vae()
        pipe.vae_ccl_manager = types.SimpleNamespace(transient_ping_pong_buffers=self.contextlib.nullcontext)
        pipe._audio_ccl_transient = self.contextlib.nullcontext
        stand_in = self

        def set_output_projections(pair):
            stand_in.heads.append(pair)

        pipe._prepare_transformer = lambda: types.SimpleNamespace(
            set_vsa_prepass=lambda prepass: None,
            set_static_block_routing=lambda routing: None,
            set_output_projections=set_output_projections,
        )

        @self.contextlib.contextmanager
        def track(on_event, name):
            yield

        pipe._track_cache_misses = track
        pipe._prepare_audio_decoder = lambda: "audio decoder"
        pipe._log = lambda message: None
        for key, value in extra.items():
            setattr(pipe, key, value)
        return pipe

    def patched(self):
        """Patch the base class's encoders, `_denoise` and decoders, and `ttnn.clone` in the mixin module."""
        base = self.base_mod.MiniMaxH3Pipeline
        mod = self.mod
        stand_in = self
        names = ("encode_prompt", "_denoise", "_decode_video", "_decode_audio", "_prepare_audio_encoder")
        originals = {name: getattr(base, name) for name in names}
        real_ttnn = mod.ttnn

        @self.contextlib.contextmanager
        def context():
            base.encode_prompt = lambda pipe, prompt, *, keyframes=(), references=(): stand_in.fake_encode_prompt(
                pipe, prompt, keyframes=keyframes, references=references
            )
            base._denoise = lambda pipe, *args, **kwargs: stand_in.fake_denoise(pipe, *args, **kwargs)
            base._decode_video = lambda pipe, *args: stand_in.fake_decode_video(pipe, *args)
            base._decode_audio = lambda pipe, *args, **kwargs: stand_in.fake_decode_audio(pipe, *args, **kwargs)
            base._prepare_audio_encoder = lambda pipe: stand_in.audio_encoder
            mod.ttnn = types.SimpleNamespace(clone=lambda tensor: f"copy of {tensor}")
            try:
                yield
            finally:
                for name, value in originals.items():
                    setattr(base, name, value)
                mod.ttnn = real_ttnn

        return context()

    def reset(self):
        self.calls.clear()
        self.decodes.clear()
        self.audio_decodes.clear()
        self.prompt_references.clear()
        self.heads.clear()

    def plain_request(self, references):
        """What the base call builds for the plain full-grid request: the prepared list (geometry resolved), the
        augmented reference video rows, the reference audio rows and the baseline draws."""
        prepared, num_frames = self.references.prepare_references(
            references, 124, self.SAMPLE_RATE, target_height=768, target_width=1344
        )
        vae = self.fake_vae()
        clean, audio_cond = self.references.encode_references(
            prepared,
            encode_clip=vae.encode_clip,
            encode_video=vae.encode,
            encode_audio=lambda waveform: self.audio_encoder(waveform)[0],
            latents_mean=[0.0] * CHANNELS,
            latents_std=[1.0] * CHANNELS,
            audio_latents_mean=[0.0] * AUDIO_CHANNELS,
            audio_latents_std=[1.0] * AUDIO_CHANNELS,
            patch_size=PATCH,
            audio_latent_channels=AUDIO_CHANNELS,
            raw_pixels=True,
        )
        condition_noise, full_rows, audio_rows = self.base_mod.draw_request_latents(
            torch.Generator().manual_seed(self.SEED),
            condition_latent_shapes=self.references.reference_condition_shapes(prepared),
            latent_channels=CHANNELS,
            num_latent_frames=self.FRAMES,
            latent_height=FULL_LATENT[0],
            latent_width=FULL_LATENT[1],
            num_audio_latents=self.AUDIO,
            audio_latent_channels=AUDIO_CHANNELS,
            patch_size=PATCH,
        )
        scheduler = self.base_mod.MiniMaxH3Scheduler(shift=VIDEO_SHIFT)
        augmented = scheduler.scale_noise(clean, self.packing.MINIMAX_H3_KEYFRAME_NOISE_AUG, condition_noise)
        return prepared, augmented, audio_cond, full_rows, audio_rows

    def reference(self, pipe, request: dict, references, steps: int, prescale: float | None = None):
        """The staged loop written out with the reference blocks re-taken from the plain rows at every stage; with
        `prescale` the first stage's target rows (video and audio) are multiplied by the first node sigmas once."""
        c2s, packing, spectral = self.c2s, self.packing, self.spectral
        req = c2s.C2SRequest.from_any(request)
        video, audio = pipe._build_schedulers(steps)
        plan = c2s.build_c2s_plan(req, video.sigmas, self.FRAMES, FULL_LATENT, (2, 2), video_shift=video.shift)
        prepared, augmented, audio_cond, full_rows, audio_rows = self.plain_request(references)
        blocks = c2s.C2SReferenceBlocks(tuple(prepared), augmented, FULL_LATENT, CHANNELS, PATCH, pool=req.ref_pool)
        field = spectral.dct2(packing.unpatchify_video_tokens(full_rows, self.FRAMES, *FULL_LATENT, CHANNELS, PATCH))
        grid = (plan.stages[0].grid[1] * 2, plan.stages[0].grid[2] * 2)
        if grid == FULL_LATENT:
            x = packing.unpatchify_video_tokens(full_rows, self.FRAMES, *FULL_LATENT, CHANNELS, PATCH)
        else:
            x = spectral.idct2(field[..., : grid[0], : grid[1]]).to(torch.float32)
        if prescale is not None:
            x = x * float(video.sigmas[0])
            audio_rows = audio_rows * float(audio.sigmas[0])
        expected_rows = []
        for stage in plan.stages:
            new = (stage.grid[1] * 2, stage.grid[2] * 2)
            if stage.index > 0:
                x, _ = spectral.spectral_expand(x, new, stage.entry_sigma, noise=field[..., : new[0], : new[1]])
                x = x.to(torch.float32)
                grid = new
            expected_rows.append(blocks.rows_at(grid))
            rows = packing.patchify_video_latents(x, PATCH)
            video_sigmas = torch.tensor(stage.sigmas, dtype=torch.float32)
            audio_sigmas = audio.sigmas[stage.first : stage.first + stage.count + 1]
            rows, audio_rows = self.euler(rows, audio_rows, video_sigmas, audio_sigmas)
            x = packing.unpatchify_video_tokens(rows, self.FRAMES, *grid, CHANNELS, PATCH)
        return x, packing.unpack_audio_tokens(audio_rows.clone(), self.AUDIO), plan, expected_rows, blocks, audio_cond


def test_mixin_stand_in_run_with_references():
    """Through the mixin's `__call__` on the base and Flash classes with fabricated encoders: mode off with
    references is the null plan bit for bit; the clean plan equals a written-out loop whose reference blocks are
    re-taken from the plain rows at every stage (both pools); every stage and the decode see the grid's counts, the
    reference audio rows ride in front untouched, the spec is the stage's; the refusals hold."""
    _need_torch()
    _need_ttnn()
    stand_in = _StandIn()
    mod = stand_in.mod
    clean = clean_request(noise="coupled", decode="none", return_latents=True)
    null_plan = clean_request(delta=None, return_latents=True)
    with stand_in.patched():
        base = stand_in.make_pipeline(mod.MiniMaxH3C2SPipeline)
        flash = stand_in.make_pipeline(mod.MiniMaxH3C2SFlashPipeline, flash_layout=types.SimpleNamespace(gate=0.25))
        fast = stand_in.make_pipeline(mod.MiniMaxH3C2SFastPipeline)
        turbo = stand_in.make_pipeline(mod.MiniMaxH3C2STurboPipeline)
        refs = stand_in.request_references()
        canvas = dict(num_frames=124, height=768, width=1344, seed=_StandIn.SEED)

        # ---- refusals (before any base work)
        for student in (fast, turbo):
            raises(lambda: student("p", references=refs, c2s=clean, **canvas), match="takes no references")
        raises(
            lambda: base("p", references=refs, c2s={"mode": "fixed_grid", "grid": [24, 42]}, **canvas),
            match="references run in mode 'c2s'",
        )
        raises(
            lambda: base("p", references=refs, c2s={**clean, "start": {"video": "x.npy", "sigma": 1.0}}, **canvas),
            match="'start' state cannot go with references",
        )
        assert base.c2s_references and flash.c2s_references and not fast.c2s_references and not turbo.c2s_references

        # ---- mode off with references = the null plan (one full-grid stage), bit for bit, on the base class
        stand_in.reset()
        off = base("p", references=refs, c2s={"mode": "off", "return_latents": True}, **canvas)
        assert off.c2s["references"] is None and off.c2s["ref_pool"] is None and off.c2s["mode"] == "off"
        # The conditioner got the prepared list once; the encode after it resolved the geometry of those objects.
        assert [[r.kind for r in refs] for refs in stand_in.prompt_references] == [["image", "video", "audio"]]
        assert [r.num_latent_frames for r in stand_in.prompt_references[0][:2]] == [1, 12]
        assert [r.num_video_rows for r in stand_in.prompt_references[0]] == [1008, 12 * 1008, 0]
        assert [r.num_audio_latents for r in stand_in.prompt_references[0]] == [0, 81, 80]
        off_calls = list(stand_in.calls)
        assert [c["condition_rows"] for c in off_calls] == [13 * 1008] and [
            c["condition_audio_rows"] for c in off_calls
        ] == [2 * (81 + 80)]
        assert (
            stand_in.decodes[-1]["condition_rows"] == 13 * 1008 and stand_in.audio_decodes[-1]["condition_rows"] == 322
        )
        stand_in.reset()
        null = base("p", references=refs, c2s=null_plan, **canvas)
        assert torch.equal(off.video_latents, null.video_latents) and torch.equal(off.audio_latents, null.audio_latents)
        assert torch.equal(off_calls[0]["cond_rows"], stand_in.calls[0]["cond_rows"])
        assert torch.equal(off_calls[0]["cond_audio"], stand_in.calls[0]["cond_audio"])
        assert off_calls[0]["spec"] == stand_in.calls[0]["spec"]
        assert null.c2s["references"]["rows_per_stage"] == [[[48, 84], 13 * 1008, [[48, 84], [48, 84]]]]
        assert null.c2s["ref_pool"] == "stage" and null.c2s["num_inference_steps"] == 50
        assert [c["forwards"] for c in stand_in.calls] == [49]

        # ---- the clean plan on Flash (2/1/3), both pools: the written-out loop, bit for bit
        for pool in ("stage", "none"):
            stand_in.reset()
            request = {**clean, "ref_pool": pool}
            out = flash("p", references=refs, c2s=request, **canvas)
            x, audio, plan, expected_rows, blocks, audio_cond = stand_in.reference(flash, request, refs, 7)
            assert [c["grid"] for c in stand_in.calls] == [(24, 42), (32, 56), (48, 84)]
            assert [c["forwards"] for c in stand_in.calls] == [2, 1, 3]
            expected_counts = [13 * 252, 13 * 448, 13 * 1008] if pool == "stage" else [13 * 1008] * 3
            assert [c["condition_rows"] for c in stand_in.calls] == expected_counts
            assert [c["condition_audio_rows"] for c in stand_in.calls] == [322, 322, 322]
            assert all(torch.equal(c["cond_rows"], e) for c, e in zip(stand_in.calls, expected_rows))
            assert all(
                torch.equal(c["cond_audio"], audio_cond) for c in stand_in.calls
            )  # the reference audio rows ride through
            assert torch.equal(
                stand_in.calls[-1]["cond_rows"], blocks.rows_full
            )  # the full-grid stage carries the plain rows
            assert all(c["spec"] == list(blocks.spec_at(c["grid"])) for c in stand_in.calls)
            assert torch.equal(out.video_latents, x) and torch.equal(out.audio_latents, audio)
            assert out.c2s["ref_pool"] == pool and out.c2s["references"]["ref_pool"] == pool
            assert [stage["condition_rows"] for stage in out.c2s["stages"]] == expected_counts
            assert [stage["condition_audio_rows"] for stage in out.c2s["stages"]] == [322, 322, 322]
            assert stand_in.decodes == [] and stand_in.audio_decodes == [], "decode none: no VAE call"
            grid_endpoints = [1.0 - s for s in shifted(FLASH_RAW_GRID, VIDEO_SHIFT)[1:]]
            seen = [v for c in stand_in.calls for v in c["endpoints"]]
            assert len(seen) == 6 and all(min(abs(v - g) for g in grid_endpoints) < 1e-5 for v in seen)

        # ---- decode on the base class (23/4/3/19): the full-grid counts reach both decoders
        stand_in.reset()
        out2 = base("p", references=refs, c2s={**clean, "decode": "auto"}, **canvas)
        x2, audio2, plan2, expected2, blocks2, _ = stand_in.reference(base, {**clean, "decode": "auto"}, refs, 50)
        assert [stage.count for stage in plan2.stages] == [23, 4, 3, 19]
        assert [c["condition_rows"] for c in stand_in.calls] == [13 * 252, 13 * 448, 13 * 700, 13 * 1008]
        assert all(torch.equal(c["cond_rows"], e) for c, e in zip(stand_in.calls, expected2))
        assert torch.equal(out2.video_latents, x2) and torch.equal(out2.audio_latents, audio2)
        assert stand_in.decodes == [{"rows": 13 * 1008 + 37 * 1008, "condition_rows": 13 * 1008, "grid": (48, 84)}]
        assert stand_in.audio_decodes == [{"rows": 322 + 2 * 207, "condition_rows": 322}]
        assert out2.c2s["decode_mode"] == "full" and out2.c2s["references"]["kinds"] == [
            "image",
            "video+audio",
            "audio",
        ]


def test_pdd_stand_in_hooks():
    """The PDD C2S class on a stand-in with a fabricated contract (8 uniform blocks of 32 heads) and fake head
    pairs: mode off binds blocks 0..7 in order and pre-scales once; the clean plan (4/1/3) binds the same blocks in
    the same order across its three `_denoise` calls and pre-scales on the first stage only, so the staged run
    equals the written-out loop; every call leaves the heads unbound; mode off = the null plan bit for bit."""
    _need_torch()
    _need_ttnn()
    stand_in = _StandIn()
    mod, pdd_mod = stand_in.mod, _load("pdd_minimax_h3")
    contract = pdd_mod.MiniMaxH3PDDContract(
        pdd_steps=PDD_STEPS, step_indices=PDD_STEP_INDICES, grid_max_t=PDD_MAX_T, video_shift=VIDEO_SHIFT, audio_shift=AUDIO_SHIFT,
        transformer_component="transformer_ref", vsa_sparsity=0.9, vsa_tile_size=128, vsa_ref_keep_rate=0.1,
    )  # fmt: skip
    heads = [(f"video head {i}", f"audio head {i}") for i in range(8)]
    clean = clean_request(noise="coupled", decode="none", return_latents=True)
    null_plan = clean_request(delta=None, return_latents=True, vsa_coarse=True)
    with stand_in.patched():
        pdd = stand_in.make_pipeline(mod.MiniMaxH3C2SPDDPipeline, pdd=contract, _pdd_heads=heads)
        assert pdd.default_num_inference_steps() == 9 and pdd.c2s_references and pdd.c2s_vsa_full_grid
        refs = stand_in.request_references()
        canvas = dict(num_frames=124, height=768, width=1344, seed=_StandIn.SEED)
        video_nodes, audio_nodes = contract.node_sigmas("video"), contract.node_sigmas("audio")

        # ---- mode off: blocks 0..7 in order, the pre-scale by the first node sigmas on the one call
        stand_in.reset()
        off = pdd("p", references=refs, c2s={"mode": "off", "return_latents": True}, **canvas)
        assert stand_in.heads == [*heads, None] and [c["forwards"] for c in stand_in.calls] == [8]
        assert [round(s, 3) for s in stand_in.calls[0]["video_sigmas"]] == [
            0.999,
            0.987,
            0.972,
            0.951,
            0.922,
            0.877,
            0.799,
            0.631,
            0.0,
        ]
        prepared, augmented, audio_cond, full_rows, audio_rows = stand_in.plain_request(refs)
        assert torch.equal(stand_in.calls[0]["target_in"], full_rows * float(video_nodes[0]))
        assert torch.equal(stand_in.calls[0]["audio_in"], audio_rows * float(audio_nodes[0]))
        assert torch.equal(stand_in.calls[0]["cond_rows"], augmented) and torch.equal(
            stand_in.calls[0]["cond_audio"], audio_cond
        )
        assert off.c2s["vsa_coarse"] is None
        # ---- the null plan = mode off bit for bit (one call: offset 0, the pre-scale once)
        stand_in.reset()
        null = pdd("p", references=refs, c2s=null_plan, **canvas)
        assert torch.equal(off.video_latents, null.video_latents) and torch.equal(off.audio_latents, null.audio_latents)
        assert (
            stand_in.heads == [*heads, None] and null.c2s["vsa_coarse"] is True and null.c2s["num_inference_steps"] == 9
        )

        # ---- the clean plan (4/1/3): the head index is the forward's own across the calls; the pre-scale once
        stand_in.reset()
        out = pdd("p", references=refs, c2s=clean, **canvas)
        assert [c["grid"] for c in stand_in.calls] == [(24, 42), (32, 56), (48, 84)]
        assert [c["forwards"] for c in stand_in.calls] == [4, 1, 3]
        # Blocks 0..3, 4, 5..7 across the three calls (the forward's own index), each call unbinding at its end.
        staged_heads = [*heads[:4], None, heads[4], None, *heads[5:], None]
        assert (
            stand_in.heads == staged_heads
        ), "every forward must run with its own fused head block, whatever call it is in"
        x, audio, plan, expected_rows, blocks, _ = stand_in.reference(pdd, clean, refs, 9, prescale=True)
        assert torch.equal(out.video_latents, x) and torch.equal(out.audio_latents, audio)
        assert all(torch.equal(c["cond_rows"], e) for c, e in zip(stand_in.calls, expected_rows))
        # The first stage's rows went in scaled by the first node sigmas, the later stages' as the expansion left them.
        field = stand_in.spectral.dct2(
            stand_in.packing.unpatchify_video_tokens(full_rows, 37, *FULL_LATENT, CHANNELS, PATCH)
        )
        first = stand_in.packing.patchify_video_latents(
            stand_in.spectral.idct2(field[..., :24, :42]).to(torch.float32), PATCH
        )
        assert torch.equal(stand_in.calls[0]["target_in"], first * float(video_nodes[0]))
        assert torch.equal(stand_in.calls[0]["audio_in"], audio_rows * float(audio_nodes[0]))
        assert out.c2s["vsa_coarse"] is False and all(
            c["vsa_grid"] is None for c in stand_in.calls
        )  # no vsa_config on the stand-in
        assert [stage["first_forward"] for stage in out.c2s["stages"]] == [0, 4, 5]


def test_first_stage_rows_follow_the_grid_the_base_call_built():
    """The rows the first `_denoise` call gets, with and without a `start` state, with and without references, for
    both noise kinds: the crop follows the grid the base call built (the plan's first grid, or the grid a `start`
    state is on, where `_load_start_state` replaces the draw), the audio is the baseline's, and a request restarted
    from its own state ends on the no-start latents bit for bit. With references the base call builds the full grid
    and the first stage's rows are the crop at the plan's first grid."""
    _need_torch()
    _need_ttnn()
    import tempfile

    stand_in = _StandIn()
    mod, packing, spectral = stand_in.mod, stand_in.packing, stand_in.spectral
    frames, audio_latents = _StandIn.FRAMES, _StandIn.AUDIO
    clean = clean_request(decode="none", return_latents=True)
    canvas = dict(num_frames=124, height=768, width=1344, seed=_StandIn.SEED)

    def rows_at(grid):
        return (frames * (grid[0] // 2) * (grid[1] // 2), CHANNELS * 4)

    def draw(grid, condition_shapes=()):
        """What the base draws at this seed on `grid` after the condition draws: `(video_rows, audio_rows)`."""
        _, video_rows, audio_rows = stand_in.base_mod.draw_request_latents(
            torch.Generator().manual_seed(_StandIn.SEED), condition_latent_shapes=condition_shapes, latent_channels=CHANNELS,
            num_latent_frames=frames, latent_height=grid[0], latent_width=grid[1], num_audio_latents=audio_latents,
            audio_latent_channels=AUDIO_CHANNELS, patch_size=PATCH,
        )  # fmt: skip
        return video_rows, audio_rows

    def coupled_crop(full_rows, grid):
        field = spectral.dct2(packing.unpatchify_video_tokens(full_rows, frames, *FULL_LATENT, CHANNELS, PATCH))
        return packing.patchify_video_latents(spectral.idct2(field[..., : grid[0], : grid[1]]).to(torch.float32), PATCH)

    with stand_in.patched(), tempfile.TemporaryDirectory() as folder:
        base = stand_in.make_pipeline(mod.MiniMaxH3C2SPipeline)
        grids = [(24, 42), (32, 56), (40, 70), (48, 84)]
        full_rows, audio_rows = draw(FULL_LATENT)
        for noise in ("coupled", "fresh"):
            # ---- t2va, no start: one call per stage on the plan's grids, the first one on the first grid's noise
            stand_in.reset()
            out = base("p", c2s={**clean, "noise": noise, "dump_states": True}, **canvas)
            assert [c["grid"] for c in stand_in.calls] == grids and [c["forwards"] for c in stand_in.calls] == [
                23,
                4,
                3,
                19,
            ]
            assert [tuple(c["target_in"].shape) for c in stand_in.calls] == [rows_at(g) for g in grids]
            assert [c["condition_rows"] for c in stand_in.calls] == [0] * 4 and [
                c["condition_audio_rows"] for c in stand_in.calls
            ] == [0] * 4
            first_rows = coupled_crop(full_rows, grids[0]) if noise == "coupled" else draw(grids[0])[0]
            assert torch.equal(stand_in.calls[0]["target_in"], first_rows)
            assert torch.equal(
                stand_in.calls[0]["audio_in"], audio_rows
            )  # the baseline's audio, whatever the first grid
            assert out.c2s["c2s_plan"]["video_noise"].startswith(noise) and out.c2s["start"] is None
            # ---- the same request restarted from its own state before the expansion into stage 2 (forward 27, 32x56)
            written = {w["name"]: w for w in out.save_states(Path(folder) / noise)}
            before = written["stage02_before"]
            assert (
                before["grid"] == [32, 56]
                and before["forward"] == 27
                and before["video"]["shape"] == [1, CHANNELS, frames, 32, 56]
            )
            start = {
                "video": before["video"]["file"],
                "audio": before["audio"]["file"],
                "forward": 27,
                "sigma": before["sigma"],
            }
            stand_in.reset()
            restarted = base("p", c2s={**clean, "noise": noise, "start": start}, **canvas)
            assert [c["grid"] for c in stand_in.calls] == grids[2:] and [c["forwards"] for c in stand_in.calls] == [
                3,
                19,
            ]
            assert [tuple(c["target_in"].shape) for c in stand_in.calls] == [rows_at(g) for g in grids[2:]]
            assert torch.equal(restarted.video_latents, out.video_latents) and torch.equal(
                restarted.audio_latents, out.audio_latents
            )
            assert restarted.c2s["start"]["grid"] == [32, 56] and restarted.c2s["start"]["stages_run"] == [2, 3]
            assert (
                restarted.c2s["start"]["video_shape"] == [1, CHANNELS, frames, 32, 56]
                and restarted.c2s["start"]["forward"] == 27
            )

        # ---- with references (Flash, 2/1/3): the base call builds the full grid, the stages start at the plan's first
        refs = stand_in.request_references()
        flash = stand_in.make_pipeline(mod.MiniMaxH3C2SFlashPipeline, flash_layout=types.SimpleNamespace(gate=0.25))
        prepared, _, _, full_rows_r, audio_rows_r = stand_in.plain_request(refs)
        ref_grids = [(24, 42), (32, 56), (48, 84)]
        for noise in ("coupled", "fresh"):
            stand_in.reset()
            out_r = flash("p", references=refs, c2s={**clean, "noise": noise}, **canvas)
            assert [c["grid"] for c in stand_in.calls] == ref_grids and [c["forwards"] for c in stand_in.calls] == [
                2,
                1,
                3,
            ]
            assert [tuple(c["target_in"].shape) for c in stand_in.calls] == [rows_at(g) for g in ref_grids]
            assert [c["condition_rows"] for c in stand_in.calls] == [13 * 252, 13 * 448, 13 * 1008]
            if noise == "coupled":
                first_rows = coupled_crop(full_rows_r, ref_grids[0])
            else:
                # The base's draw order at the first grid: the reference condition noise first, at the plain shapes.
                first_rows = draw(ref_grids[0], stand_in.references.reference_condition_shapes(prepared))[0]
            assert torch.equal(stand_in.calls[0]["target_in"], first_rows)
            assert torch.equal(stand_in.calls[0]["audio_in"], audio_rows_r)  # the base call's full-grid audio draw
            assert out_r.c2s["c2s_plan"]["video_noise"].startswith(noise) and out_r.c2s["start"] is None


# ------------------------------------------------------------------------------------------------ plain-script run

if __name__ == "__main__":
    sys.exit(S.run_as_script(globals()))
