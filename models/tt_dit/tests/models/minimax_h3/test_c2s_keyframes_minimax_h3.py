# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks of C2S with keyframes (FL2VA) and of the Flash C2S class. No device.

Three groups: standard library only (the Flash sigma grid and its clean plan, the students' stage splits, source
claims about the mixin and the bench job module); torch (the packed layout with one and two keyframes at every
stage grid, the per-stage anchor rows and the DCT round trip, the coupled-noise identity); ttnn, under pytest in the
tree (the window-mask layout with anchor rows, and a stand-in run of the mixin through `__call__` with fabricated
encoders: mode off with a keyframe = the null plan bit for bit, the staged plan = a written-out loop, two keyframes
at every length on every plan). Runs under pytest and as a plain script by path on a machine without ttnn:

    python3 -I test_c2s_keyframes_minimax_h3.py            (tree root = four folders up, or C2S_TREE_ROOT)
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import math
import os
import sys
import types
from pathlib import Path

try:
    import pytest
except ImportError:  # the plain-script run on a machine without pytest
    pytest = None

try:
    import torch
except ImportError:  # the Mac: the standard-library group only
    torch = None

HERE = Path(__file__).resolve().parent
TREE_ROOT = Path(os.environ.get("C2S_TREE_ROOT") or HERE.parents[4])
PIPELINES = TREE_ROOT / "models" / "tt_dit" / "pipelines" / "minimax_h3"
_STANDIN = "c2s_keyframes_unit_pkg"
_AS_SCRIPT = False  # set by the plain-script runner below


class _Skip(Exception):
    pass


def skip(reason: str):
    if pytest is not None and not _AS_SCRIPT:
        pytest.skip(reason)
    raise _Skip(reason)


def raises(fn, kind=ValueError, match: str | None = None) -> bool:
    try:
        fn()
    except kind as error:
        if match is not None and match not in str(error):
            raise AssertionError(f"expected {match!r} in the error, got: {error}") from None
        return True
    raise AssertionError(f"expected {kind.__name__}")


def _load(name: str):
    """A module of `models/tt_dit/pipelines/minimax_h3` by its relative import under pytest in the tree, else
    through a stand-in package pointing at that folder (its relative imports of its neighbours still work)."""
    if __package__:
        try:
            return importlib.import_module(f"{__package__.rsplit('.', 3)[0]}.pipelines.minimax_h3.{name}")
        except ImportError:
            pass
    if _STANDIN not in sys.modules:
        package = types.ModuleType(_STANDIN)
        package.__path__ = [str(PIPELINES)]
        sys.modules[_STANDIN] = package
    return importlib.import_module(f"{_STANDIN}.{name}")


def _source(name: str) -> str:
    return (PIPELINES / f"{name}.py").read_text(encoding="utf-8")


def _need_torch():
    if torch is None:
        skip("torch is not installed here (the torch group runs on the host's venv)")


def _need_ttnn():
    """The ttnn group runs under pytest in the tree only: a plain-script run, or `C2S_NO_TTNN=1` (a staged copy on
    a device host beside a running job), never imports ttnn."""
    if _AS_SCRIPT or os.environ.get("C2S_NO_TTNN"):
        skip("the ttnn group runs under pytest in the tree (C2S_NO_TTNN or a plain-script run: ttnn is not imported)")
    pytest.importorskip("ttnn")


# --------------------------------------------------------------------------------------------- served sizes

SPATIAL = (40.81406110037094, 1.9691963311140177)
TEMPORAL = (2.684677, 1.017587)
WINDOW_FLOOR = (17, 12, 21)
TOKEN_GRIDS = ((12, 21), (16, 28), (20, 35), (24, 42))
FULL_LATENT = (48, 84)  # 1344x768 / 16
LATENT_GRIDS = tuple((h * 2, w * 2) for h, w in TOKEN_GRIDS)
CHANNELS = 24  # vae_minimax_h3.py: latent_channels 24 (shape only here)
PATCH = (1, 2, 2)
TEXT_TOKENS = 39  # the fox prompt
KEYFRAME_TEXT = 1016  # one vision block per keyframe at 1344x768 (1008 pads + 8)
# Duration -> (latent frames, audio latents): 124 / 243 / 362 frames = 17n + 5 -> 5n + 2 latent frames;
# audio = round(frames / 24 * 40).
DURATIONS = {5: (37, 207), 10: (72, 405), 15: (107, 603)}
VIDEO_SHIFT, AUDIO_SHIFT = 12.0, 3.0
FLASH_RAW_GRID = (1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0.0)
HYPERFLOW_RAW_GRID = (1.0, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0)
LIGHTX2V_RAW_GRID = (1.0, 0.75, 0.5, 0.25, 0.0)


def shifted(raw, shift: float) -> list[float]:
    """`scheduler.shift_sigmas` in plain Python: `s * u / (1 + (s - 1) * u)`."""
    return [shift * u / (1.0 + (shift - 1.0) * u) for u in raw]


def clean_config(schedule, retime: bool = True):
    return schedule.C2SConfig(
        spatial=schedule.PowerLaw(*SPATIAL),
        delta=0.002,
        eta=0.7,
        temporal=schedule.PowerLaw(*TEMPORAL),
        grids=TOKEN_GRIDS,
        window_floor=WINDOW_FLOOR,
        retime=retime,
    )


def _module_constants(name: str, wanted: tuple[str, ...]) -> dict:
    """Module-level constants of a pipeline file read with `ast` (the file itself imports ttnn)."""
    found = {}
    for node in ast.parse(_source(name)).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in wanted:
                found[node.targets[0].id] = ast.literal_eval(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in wanted:
            found[node.target.id] = ast.literal_eval(node.value)
    missing = set(wanted) - set(found)
    assert not missing, f"{name}.py: {sorted(missing)} not found as literal module constants"
    return found


# ------------------------------------------------------------------------------- standard library: Flash and plans


def test_flash_grid_and_c2s_plan():
    """The Flash 6-forward grid through the video shift, its clean plan (12x21 x2, 16x28 x1, 24x42 x3), the aligned
    sigmas of SPEED's expansion, and every per-stage endpoint of the fused (t, r) embedding on the grid."""
    schedule = _load("c2s_schedule")
    flash = _module_constants("pipeline_minimax_h3_flash", ("FLASH_SIGMA_GRIDS", "FLASH_DEFAULT_FORWARDS"))
    assert flash["FLASH_DEFAULT_FORWARDS"] == 6 and tuple(flash["FLASH_SIGMA_GRIDS"]) == (6,)
    raw = tuple(flash["FLASH_SIGMA_GRIDS"][6])
    assert raw == FLASH_RAW_GRID
    sigmas = shifted(raw, VIDEO_SHIFT)
    assert sigmas[0] == 1.0 and sigmas[-1] == 0.0 and len(sigmas) == 7
    assert abs(sigmas[1] - 0.98266) < 5e-6 and abs(sigmas[3] - 0.67476) < 5e-6  # the CLI's own numbers

    plan = schedule.build_plan(sigmas, (107, 24, 42), clean_config(schedule))
    assert len(plan.forwards) == 6 and len(plan.stages) == 3
    assert [stage.count for stage in plan.stages] == [2, 1, 3]
    assert [stage.grid for stage in plan.stages] == [(107, 12, 21), (107, 16, 28), (107, 24, 42)]
    assert [forward.grew for forward in plan.forwards] == [False, False, True, True, False, False]
    # The expansion into a stage leaves the latents at kappa * sigma, and the stage runs its first forward there.
    for stage in plan.stages[1:]:
        ratio = math.sqrt(
            stage.grid[1]
            * stage.grid[2]
            / (plan.stages[stage.index - 1].grid[1] * plan.stages[stage.index - 1].grid[2])
        )
        aligned = schedule.aligned_sigma(stage.entry_sigma, ratio)
        assert abs(stage.ratio - ratio) < 1e-12 and abs(stage.aligned_sigma - aligned) < 1e-12
        assert stage.sigmas[0] == stage.aligned_sigma and stage.aligned_sigma > stage.entry_sigma
    assert abs(plan.stages[1].aligned_sigma - 0.93459) < 5e-6 and abs(plan.stages[2].aligned_sigma - 0.75680) < 5e-6
    # Stage lists share their boundaries with the grid: every value after a stage's first is a grid value, so the
    # endpoints Flash computes per stage, r = 1 - the next sigma, are the whole grid's endpoints.
    grid_endpoints = {round(1.0 - s, 12) for s in sigmas[1:]}
    seen = set()
    for stage in plan.stages:
        assert all(any(abs(v - s) < 1e-12 for s in sigmas) for v in stage.sigmas[1:]), stage
        seen |= {round(1.0 - v, 12) for v in stage.sigmas[1:]}
    assert seen == grid_endpoints
    assert plan.stages[-1].sigmas[-1] == 0.0
    # Without re-timing the stage starts at its scheduled sigma and records the aligned one.
    plain = schedule.build_plan(sigmas, (107, 24, 42), clean_config(schedule, retime=False))
    assert [stage.count for stage in plain.stages] == [2, 1, 3]
    assert (
        plain.stages[1].sigmas[0] == plain.stages[1].entry_sigma
        and plain.stages[1].aligned_sigma > plain.stages[1].entry_sigma
    )


def test_student_plans_stage_splits():
    """The clean plan's stage split depends on sigma only: Base 23/4/3/19, HyperFlow 4/1/3, LightX2V (shift 6) 2/2,
    Flash 2/1/3, the same at 5, 10 and 15 s."""
    schedule = _load("c2s_schedule")
    expected = {
        "base": (schedule.shifted_sigmas(50, VIDEO_SHIFT), [23, 4, 3, 19]),
        "hyperflow": (shifted(HYPERFLOW_RAW_GRID, VIDEO_SHIFT), [4, 1, 3]),
        "lightx2v": (shifted(LIGHTX2V_RAW_GRID, 6.0), [2, 2]),
        "flash": (shifted(FLASH_RAW_GRID, VIDEO_SHIFT), [2, 1, 3]),
    }
    for name, (sigmas, counts) in expected.items():
        for frames, _ in DURATIONS.values():
            plan = schedule.build_plan(list(sigmas), (frames, 24, 42), clean_config(schedule))
            assert [stage.count for stage in plan.stages] == counts, (name, frames)
            assert plan.stages[-1].grid == (frames, 24, 42)
            assert sum(stage.count for stage in plan.stages) == len(sigmas) - 1


def test_c2s_module_source_claims():
    """What the mixin file and the bench job module say, read from the source (the mixin imports ttnn)."""
    tree = ast.parse(_source("pipeline_minimax_h3_c2s"))
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    flash = classes["MiniMaxH3C2SFlashPipeline"]
    assert [base.id for base in flash.bases] == ["MiniMaxH3C2SMixin", "MiniMaxH3FlashPipeline"]
    methods = {node.name: node for node in flash.body if isinstance(node, ast.FunctionDef)}
    default = methods["_c2s_default_num_inference_steps"]
    returned = default.body[-1]
    assert isinstance(returned, ast.Return) and ast.unparse(returned.value) == "FLASH_DEFAULT_FORWARDS + 1"
    exported = next(node for node in tree.body if isinstance(node, ast.Assign) and node.targets[0].id == "__all__")
    assert "MiniMaxH3C2SFlashPipeline" in ast.literal_eval(exported.value)
    source = _source("pipeline_minimax_h3_c2s")
    # References run in mode c2s only, on the classes with `c2s_references`; keyframes stay refused in fixed_grid.
    assert "references run in mode 'c2s' (or 'off')" in source and "takes no references in c2s mode" in source
    assert "c2s mode 'fixed_grid' serves t2va only" in source
    assert "aspect_ratio must not be set with a keyframe" in source
    # The baseline draw takes the keyframe condition shapes; the stage layouts and rows come from the blocks object
    # (`layout_at`, `rows_at`, `num_rows` per grid: the anchors for fl2va), the decode drops its count.
    assert "condition_latent_shapes=((1, ctx.full_grid[0], ctx.full_grid[1]),) * len(ctx.keyframe_anchors)" in source
    assert "blocks.layout_at(stage_grid, text_token_tags, num_latent_frames, num_audio_latents)" in source
    assert "blocks.rows_at(grid), video_rows" in source and "blocks.num_rows(grid)" in source
    assert "C2SKeyframeAnchors(ctx.keyframe_anchors, rows_full, ctx.full_grid, channels, patch)" in source
    # The bench job module (plain Python): Flash and PDD run C2S modes (PDD with references only), C2S serves t2va,
    # fl2va and ref2va; a t2va job on the PDD class is refused (the class serves ref2va).
    spec = importlib.util.spec_from_file_location("c2s_bench_jobs_for_keyframes", HERE / "c2s_bench_jobs.py")
    jobs = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = jobs
    spec.loader.exec_module(jobs)
    assert "flash" in jobs.C2S_CLASSES and "pdd" in jobs.C2S_CLASSES and jobs.C2S_TASKS == ("t2va", "fl2va", "ref2va")
    c2s_job = [{"name": "c", "mode": "c2s", "spatial": {"A": SPATIAL[0], "beta": SPATIAL[1]}, "delta": 0.002}]
    flash = {"class": "flash", "flash_path": "/weights/hyperflow-h3-flash"}  # fabricated: the loader checks no path
    pdd = {"class": "pdd", "pdd_export_dir": "/weights/pdd-export"}
    assert jobs.pipeline_spec({"pipeline": flash}, c2s_job).class_name == "flash"
    ref_job = [{**c2s_job[0], "assets_dir": "/a", "references": [{"image": "x.jpg"}]}]
    assert jobs.pipeline_spec({"pipeline": pdd}, ref_job).task == "ref2va"
    raises(lambda: jobs.pipeline_spec({"pipeline": pdd}, c2s_job), match="not 'ref2va' jobs")
    raises(
        lambda: jobs.pipeline_spec({"pipeline": {"class": "pdd"}}, ref_job), match="pdd_export_dir"
    )  # no default path


# ------------------------------------------------------------------------------------------- torch: layouts and rows


def _text_tags(keyframes: int):
    tags = torch.ones(TEXT_TOKENS + KEYFRAME_TEXT * keyframes, dtype=torch.long)
    tags[: KEYFRAME_TEXT * keyframes] = 0  # the vision blocks are video-tagged
    return tags


def _anchors(keyframes: int) -> tuple[str, ...]:
    return ("first",) if keyframes == 1 else ("first", "last")


def test_keyframe_layout_at_every_stage_grid():
    """`build_packed_sequence` with one and two anchors at the four stage grids for 5 / 10 / 15 s: the anchor block
    sits right after the text, holds `rows_per_frame(grid)` rows per keyframe, keeps the full-grid request's times
    (the text length for "first", the last pixel frame's time for "last", the same at every grid) and the stage's
    own (h, w) grid; the target rows are the tail; the totals are pinned."""
    _need_torch()
    packing = _load("packing")
    c2s = _load("c2s_minimax_h3")
    totals = {}
    last_times = {}
    for seconds, (frames, audio) in DURATIONS.items():
        for keyframes in (1, 2):
            tags = _text_tags(keyframes)
            text = int(tags.numel())
            for grid in LATENT_GRIDS:
                rpf = c2s.keyframe_rows_per_frame(grid)
                layout = packing.build_packed_sequence(
                    tags, frames, grid[0], grid[1], audio, PATCH, _anchors(keyframes)
                )
                cond = keyframes * rpf
                assert layout.num_condition_video_rows == cond and layout.num_condition_audio_rows == 0
                assert layout.sequence_length == text + cond + 2 * audio + frames * rpf
                assert torch.equal(layout.video_indices[:cond], torch.arange(text, text + cond))
                video_start = text + cond + 2 * audio
                assert int(layout.video_indices[cond]) == video_start
                assert int(layout.video_indices[-1]) == layout.sequence_length - 1
                assert bool((layout.token_tags[text : text + cond] == packing.MINIMAX_H3_VIDEO_TAG).all())
                ids = layout.position_ids
                # "first": the text length; "last": the last PIXEL frame's time (the clip's rotary span less one
                # unit), past the last latent frame's start; both the same at every stage grid.
                assert bool((ids[text : text + rpf, 0] == float(text)).all())
                assert torch.equal(ids[text : text + rpf, 1:], ids[video_start : video_start + rpf, 1:])
                if keyframes == 2:
                    last_frame = video_start + (frames - 1) * rpf
                    last_time = float(text) + packing._temporal_position_span(frames) - packing._ROPE_FRAME_RESCALE
                    assert bool((ids[text + rpf : text + cond, 0] == last_time).all())
                    assert last_time > float(ids[last_frame, 0])
                    assert abs(last_time - (text + (17 * ((frames - 2) // 5) + 5 - 1) * 5.0 / 3.0)) < 1e-9
                    assert torch.equal(ids[text + rpf : text + cond, 1:], ids[last_frame : last_frame + rpf, 1:])
                    if grid != LATENT_GRIDS[0]:
                        assert last_time == last_times[(seconds, keyframes)]
                    last_times[(seconds, keyframes)] = last_time
                totals[(seconds, keyframes, grid)] = layout.sequence_length
    assert totals[(15, 1, FULL_LATENT)] == 111125 and totals[(15, 2, FULL_LATENT)] == 113149
    assert totals[(5, 2, (24, 42))] == 12313 and totals[(5, 1, FULL_LATENT)] == 39773
    assert totals[(10, 1, FULL_LATENT)] == 75449


def _band_limited(generator, tokens_hw: tuple[int, int]):
    """A full-grid latent whose DCT lives in the low `tokens_hw`-grid block: the small-grid picture on the full grid."""
    spectral = _load("c2s_spectral")
    small = torch.randn(1, CHANNELS, 1, tokens_hw[0] * 2, tokens_hw[1] * 2, generator=generator)
    return small, spectral.spectral_resize(small, FULL_LATENT)


def test_anchor_rows_per_stage_and_dct_round_trip():
    """`C2SKeyframeAnchors`: the row count per grid, a copy at the full grid, the DCT crop per keyframe (a band-limited
    field comes back within 1e-3), the packed order of two keyframes, and that every re-take is from the full-grid
    rows (no dependence on any state)."""
    _need_torch()
    c2s = _load("c2s_minimax_h3")
    packing = _load("packing")
    generator = torch.Generator().manual_seed(7)
    small_a, full_a = _band_limited(generator, (12, 21))
    small_b, full_b = _band_limited(generator, (12, 21))
    rows_a = packing.patchify_video_latents(full_a, PATCH)
    rows_b = packing.patchify_video_latents(full_b, PATCH)
    assert tuple(rows_a.shape) == (1008, CHANNELS * 4)
    one = c2s.C2SKeyframeAnchors(("first",), rows_a, FULL_LATENT, CHANNELS, PATCH)
    two = c2s.C2SKeyframeAnchors(("first", "last"), torch.cat([rows_a, rows_b]), FULL_LATENT, CHANNELS, PATCH)
    assert [one.num_rows(grid) for grid in LATENT_GRIDS] == [252, 448, 700, 1008]
    assert [two.num_rows(grid) for grid in LATENT_GRIDS] == [504, 896, 1400, 2016]
    # Full grid: a copy, equal bit for bit, not the same storage.
    at_full = one.rows_at(FULL_LATENT)
    assert torch.equal(at_full, rows_a) and at_full.data_ptr() != rows_a.data_ptr() and at_full.dtype == rows_a.dtype
    # The crop to the keyframe's own band returns the small-grid picture: the round trip.
    back = packing.unpatchify_video_tokens(one.rows_at((24, 42)), 1, 24, 42, CHANNELS, PATCH)
    assert tuple(back.shape) == tuple(small_a.shape) and float((back - small_a).abs().max()) < 1e-3
    # A middle grid: the band-limited field's exact DCT resize (no new content, scaled by the area ratio's root).
    middle = packing.unpatchify_video_tokens(one.rows_at((32, 56)), 1, 32, 56, CHANNELS, PATCH)
    assert float((middle - c2s.dct_resize_latents(full_a, 32, 56)).abs().max()) < 1e-4
    assert float((middle - c2s.dct_resize_latents(small_a, 32, 56)).abs().max()) < 1e-3
    # Two keyframes: block order kept at every grid.
    for grid in LATENT_GRIDS:
        rows = two.rows_at(grid)
        rpf = two.rows_per_frame(grid)
        assert tuple(rows.shape) == (2 * rpf, CHANNELS * 4)
        assert torch.equal(rows[:rpf], one.rows_at(grid))
        assert torch.equal(rows[rpf:], c2s.keyframe_anchor_rows(rows_b, 1, FULL_LATENT, grid, CHANNELS, PATCH))
        assert torch.equal(rows, two.rows_at(grid))  # a re-take gives the same rows
    # Bad inputs are refused: a wrong row count, a grid above the full one, a bad anchor name.
    raises(lambda: c2s.C2SKeyframeAnchors(("first",), rows_a[:-1], FULL_LATENT, CHANNELS, PATCH))
    raises(lambda: one.rows_at((50, 84)))
    raises(lambda: c2s.C2SKeyframeAnchors(("middle",), rows_a, FULL_LATENT, CHANNELS, PATCH))
    raises(lambda: c2s.keyframe_anchor_rows(rows_a, 2, FULL_LATENT, (24, 42), CHANNELS, PATCH))
    described = two.describe([(24, 42), (48, 84)])
    assert described["anchors"] == ["first", "last"] and described["count"] == 2 and described["rows_full"] == 2016
    assert described["rows_per_stage"] == [[[24, 42], 504], [[48, 84], 2016]]


def test_anchor_rows_are_the_coupled_noise_crop():
    """The anchor operator is the coupled noise's: the low DCT block of the full-grid field, inverse-transformed,
    times the square root of the area ratio (`coupled_initial_noise` keeps unit noise unit; the anchor keeps a
    constant a constant)."""
    _need_torch()
    c2s = _load("c2s_minimax_h3")
    packing = _load("packing")
    generator = torch.Generator().manual_seed(11)
    full = torch.randn(1, CHANNELS, 1, *FULL_LATENT, generator=generator)
    rows = packing.patchify_video_latents(full, PATCH)
    anchors = c2s.C2SKeyframeAnchors(("first",), rows, FULL_LATENT, CHANNELS, PATCH)
    field = c2s.coupled_noise_field(full)
    for grid in LATENT_GRIDS[:-1]:
        crop = c2s.coupled_initial_noise(field, grid) * math.sqrt(grid[0] * grid[1] / (FULL_LATENT[0] * FULL_LATENT[1]))
        expected = packing.patchify_video_latents(crop, PATCH)
        assert float((anchors.rows_at(grid) - expected).abs().max()) < 1e-5, grid
    constant = torch.full((1, CHANNELS, 1, *FULL_LATENT), 2.5)
    kept = c2s.C2SKeyframeAnchors(
        ("first",), packing.patchify_video_latents(constant, PATCH), FULL_LATENT, CHANNELS, PATCH
    )
    assert float((kept.rows_at((24, 42)) - 2.5).abs().max()) < 1e-5


def test_condition_noise_is_drawn_first_at_the_full_grid():
    """`keyframe_condition_noise` with the full-grid shapes is the first draw: one `(1, C, 1, H, W)` block per
    keyframe in packed order, and the video draw behind it differs from a draw without keyframes at the same seed
    (the base's order, which `_baseline_noise` reproduces with `len(keyframe_anchors)` shapes)."""
    _need_torch()
    conditioning = _load("conditioning")
    for keyframes in (1, 2):
        generator = torch.Generator().manual_seed(5)
        noise = conditioning.keyframe_condition_noise(
            ((1, *FULL_LATENT),) * keyframes, CHANNELS, PATCH, generator=generator
        )
        assert tuple(noise.shape) == (keyframes * 1008, CHANNELS * 4)
        video_after = torch.randn(3, generator=generator)
        plain = torch.randn(3, generator=torch.Generator().manual_seed(5))
        assert not torch.equal(video_after, plain)
        # The first block is the first draw off the generator at that shape.
        first = torch.randn((1, CHANNELS, 1, *FULL_LATENT), generator=torch.Generator().manual_seed(5))
        packing = _load("packing")
        assert torch.equal(noise[:1008], packing.patchify_video_latents(first, PATCH))


# ------------------------------------------------------------------------------------------------- ttnn: the mixin


def test_sparse_layout_takes_keyframe_anchor_rows_as_prefix():
    """The window-mask layout from a packed fl2va layout: the anchor rows join the text and the audio in the prefix;
    a ref2va-like layout (condition audio rows, several condition blocks) is taken the same way, everything ahead of
    the target video rows being prefix; condition rows without `video_indices` are refused."""
    _need_torch()
    _need_ttnn()
    sparse = _load("c2s_sparse_minimax_h3")
    packing = _load("packing")
    frames, audio = DURATIONS[5]
    for keyframes in (0, 1, 2):
        tags = _text_tags(keyframes)
        for tokens, grid in zip(TOKEN_GRIDS, LATENT_GRIDS):
            layout = packing.build_packed_sequence(
                tags, frames, grid[0], grid[1], audio, PATCH, _anchors(keyframes) if keyframes else ()
            )
            made = sparse.C2SSparseLayout.for_packed_sequence(
                layout, grid=(frames, *tokens), padded_rows=-(-layout.sequence_length // 256) * 256,
                sp_factor=8, max_sequence_length=120320, heads=14,
            )  # fmt: skip
            assert made.n_prefix_rows == int(tags.numel()) + layout.num_condition_video_rows + 2 * audio
            assert made.logical_rows == layout.sequence_length
    # A ref2va-like layout: 2016 reference video rows and 80 condition audio rows ahead of the target; the target
    # video (5 x 12 x 21 = 1260 rows) is the tail, so the prefix is everything else.
    ref_like = types.SimpleNamespace(
        sequence_length=10000, num_condition_video_rows=2016, num_condition_audio_rows=80,
        video_indices=torch.cat([torch.arange(100, 2116), torch.arange(10000 - 1260, 10000)]),
    )  # fmt: skip
    ref_made = sparse.C2SSparseLayout.for_packed_sequence(
        ref_like, grid=(5, 12, 21), padded_rows=10240, sp_factor=8, max_sequence_length=326656, heads=14
    )
    assert (
        ref_made.n_prefix_rows == 10000 - 1260
        and ref_made.nb_pad == 640
        and ref_made.mask_bytes_per_chip == 183_500_800
    )
    no_indices = types.SimpleNamespace(
        sequence_length=10000, num_condition_video_rows=2016, num_condition_audio_rows=80
    )
    raises(
        lambda: sparse.C2SSparseLayout.for_packed_sequence(
            no_indices, grid=(5, 12, 21), padded_rows=10240, sp_factor=8, max_sequence_length=120320, heads=14
        ),
        match="video_indices",
    )
    layout = packing.build_packed_sequence(_text_tags(1), frames, 24, 42, audio, PATCH, ("first",))
    shifted_layout = types.SimpleNamespace(
        sequence_length=layout.sequence_length, num_condition_video_rows=layout.num_condition_video_rows,
        num_condition_audio_rows=0, video_indices=layout.video_indices + 1,
    )  # fmt: skip
    raises(
        lambda: sparse.C2SSparseLayout.for_packed_sequence(
            shifted_layout, grid=(frames, 12, 21), padded_rows=10240, sp_factor=8, max_sequence_length=120320, heads=14
        ),
        match="ahead of the target",
    )


class _StandIn:
    """The mixin on a pipeline object made without its constructor, with fabricated encoders and an Euler stand-in
    for the base `_denoise`."""

    SEED = 3
    FRAMES = 37  # 5 s
    AUDIO = 207
    AUDIO_CHANNELS = 3

    def __init__(self):
        import contextlib

        self.mod = _load("pipeline_minimax_h3_c2s")
        self.base_mod = _load("pipeline_minimax_h3")
        self.packing = _load("packing")
        self.c2s = _load("c2s_minimax_h3")
        self.spectral = _load("c2s_spectral")
        self.calls: list[dict] = []
        self.decodes: list[dict] = []
        self.prompt_keyframes: list[list] = []
        self.encoded_keyframes: list[list] = []
        self.contextlib = contextlib

    # ---- fabricated encoders and decoders (patched onto the base class while a check runs)

    @staticmethod
    def keyframe_latent(image):
        """A stand-in VAE encode: a latent frame at the image's own grid, decided by its size and its colour."""
        width, height = image.size
        red, green, blue = image.getpixel((0, 0))[:3]
        generator = torch.Generator().manual_seed(width * 100003 + height * 7 + red * 31 + green * 17 + blue)
        return torch.randn(1, CHANNELS, 1, height // 16, width // 16, generator=generator)

    def fake_encode_prompt(self, pipe, prompt, *, keyframes=(), references=()):
        self.prompt_keyframes.append([k.size for k in keyframes])
        return "embeds", _text_tags(len(keyframes))

    def fake_encode_keyframes(self, pipe, vae, keyframes):
        self.encoded_keyframes.append([k.size for k in keyframes])
        return torch.cat([self.packing.patchify_video_latents(self.keyframe_latent(k), PATCH) for k in keyframes])

    @staticmethod
    def euler(video_rows, audio_rows, video_sigmas, audio_sigmas, after_step=None):
        steps = int(video_sigmas.numel()) - 1
        for i in range(steps):
            velocity = torch.tanh(0.7 * video_rows + 0.3 * video_sigmas[i]) + 0.05 * audio_rows.mean()
            audio_velocity = 0.5 * audio_rows - 0.2 * audio_sigmas[i] + 0.01 * video_rows.mean()
            video_rows = video_rows + (video_sigmas[i + 1] - video_sigmas[i]) * velocity
            audio_rows = audio_rows + (audio_sigmas[i + 1] - audio_sigmas[i]) * audio_velocity
            if after_step is not None:
                after_step(i, steps, float(video_sigmas[i + 1]))
        return video_rows, audio_rows

    def fake_denoise(
        self, pipe, transformer, layout, prompt_embeds, video_rows, audio_rows, scheduler, audio_scheduler, **kwargs
    ):
        ctx = pipe._c2s
        num_cond = int(layout.num_condition_video_rows)
        anchors = video_rows[:num_cond].clone()
        grid = ctx.grid
        rpf = (grid[0] // 2) * (grid[1] // 2)
        assert int(layout.video_indices.numel()) == num_cond + self.FRAMES * rpf, "the layout is not this grid's"
        assert tuple(video_rows.shape) == (num_cond + self.FRAMES * rpf, CHANNELS * 4)
        if ctx.keyframes is not None:
            assert num_cond == ctx.keyframes.num_rows(grid)
            assert torch.equal(
                anchors, ctx.keyframes.rows_at(grid)
            ), "the stage's anchors are not the full-grid rows' crop"
        endpoints = pipe._step_endpoints(scheduler, audio_scheduler)
        self.calls.append(
            {
                "grid": grid,
                "condition_rows": num_cond,
                "forwards": int(scheduler.timesteps.numel()),
                "video_sigmas": [float(s) for s in scheduler.sigmas],
                "endpoints": None if endpoints is None else [float(v) for v in endpoints[0]],
                "anchors": anchors,
            }
        )
        on_event = kwargs["on_event"]
        DenoiseStep = self.mod.DenoiseStep

        def after(i, steps, sigma):
            pipe._before_step(transformer, i)
            on_event(DenoiseStep(step=i + 1, total=steps, sigma=sigma))

        target, audio_rows = self.euler(
            video_rows[num_cond:], audio_rows, scheduler.sigmas, audio_scheduler.sigmas, after
        )
        video_rows = torch.cat([anchors, target])
        assert torch.equal(video_rows[:num_cond], anchors)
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

    @staticmethod
    def fake_decode_audio(pipe, audio_decoder, rows, num_audio_latents, num_condition_audio_rows=0):
        return torch.zeros(2, 16)

    # ---- the pipeline object

    def make_pipeline(self, cls, **extra):
        mod = self.mod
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
        pipe.dynamic_length = True
        pipe.resident_kv_gather_pair = False
        pipe.sp_factor, pipe.tp_factor, pipe.sp_axis = 8, 4, 1
        pipe.max_sequence_length = 120320
        pipe.transformer_config = {"num_attention_heads": 56, "patch_size": PATCH}
        pipe.vae_config = types.SimpleNamespace(latent_channels=CHANNELS, spatial_compression_ratio=16)
        pipe.audio_config = {"latent_channels": self.AUDIO_CHANNELS, "decoder_rates": [2, 4, 5, 8, 10]}
        pipe.video_shift, pipe.audio_shift = VIDEO_SHIFT, AUDIO_SHIFT
        pipe.mesh_device = types.SimpleNamespace(num_program_cache_entries=lambda: 7)
        pipe.last_seq_len = None
        pipe.last_program_cache_misses = {}
        pipe.vae_output_type = "yuv420"
        pipe._vae = "vae"
        pipe._prepare_transformer = lambda: types.SimpleNamespace(
            set_vsa_prepass=lambda prepass: None, set_static_block_routing=lambda routing: None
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
        originals = {
            name: getattr(base, name)
            for name in ("encode_prompt", "_encode_keyframes", "_denoise", "_decode_video", "_decode_audio")
        }
        real_ttnn = mod.ttnn

        @self.contextlib.contextmanager
        def context():
            base.encode_prompt = lambda pipe, prompt, *, keyframes=(), references=(): stand_in.fake_encode_prompt(
                pipe, prompt, keyframes=keyframes, references=references
            )
            base._encode_keyframes = lambda pipe, vae, keyframes: stand_in.fake_encode_keyframes(pipe, vae, keyframes)
            base._denoise = lambda pipe, *args, **kwargs: stand_in.fake_denoise(pipe, *args, **kwargs)
            base._decode_video = lambda pipe, *args: stand_in.fake_decode_video(pipe, *args)
            base._decode_audio = lambda pipe, *args, **kwargs: stand_in.fake_decode_audio(pipe, *args, **kwargs)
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
        self.prompt_keyframes.clear()
        self.encoded_keyframes.clear()

    def reference(self, pipe, request: dict, keyframes: list, steps: int):
        """The staged loop written out with the anchors re-taken from the full-grid augmented rows at every stage."""
        c2s, packing, spectral = self.c2s, self.packing, self.spectral
        req = c2s.C2SRequest.from_any(request)
        video, audio = pipe._build_schedulers(steps)
        plan = c2s.build_c2s_plan(req, video.sigmas, self.FRAMES, FULL_LATENT, (2, 2), video_shift=video.shift)
        condition_noise, full_rows, audio_rows = self.base_mod.draw_request_latents(
            torch.Generator().manual_seed(self.SEED),
            condition_latent_shapes=((1, *FULL_LATENT),) * len(keyframes),
            latent_channels=CHANNELS,
            num_latent_frames=self.FRAMES,
            latent_height=FULL_LATENT[0],
            latent_width=FULL_LATENT[1],
            num_audio_latents=self.AUDIO,
            audio_latent_channels=self.AUDIO_CHANNELS,
            patch_size=PATCH,
        )
        prepared = [packing.prepare_keyframe_image(k, 768, 1344, stretch=(i == 0)) for i, k in enumerate(keyframes)]
        clean = torch.cat([packing.patchify_video_latents(self.keyframe_latent(k), PATCH) for k in prepared])
        anchors_full = video.scale_noise(clean, packing.MINIMAX_H3_KEYFRAME_NOISE_AUG, condition_noise)
        count = len(keyframes)
        field = spectral.dct2(packing.unpatchify_video_tokens(full_rows, self.FRAMES, *FULL_LATENT, CHANNELS, PATCH))
        grid = (plan.stages[0].grid[1] * 2, plan.stages[0].grid[2] * 2)
        x = spectral.idct2(field[..., : grid[0], : grid[1]]).to(torch.float32)
        expected_anchors = []
        for stage in plan.stages:
            new = (stage.grid[1] * 2, stage.grid[2] * 2)
            if stage.index > 0:
                x, _ = spectral.spectral_expand(x, new, stage.entry_sigma, noise=field[..., : new[0], : new[1]])
                x = x.to(torch.float32)
                grid = new
            anchors = c2s.keyframe_anchor_rows(anchors_full, count, FULL_LATENT, grid, CHANNELS, PATCH)
            expected_anchors.append(anchors)
            rows = packing.patchify_video_latents(x, PATCH)
            video_sigmas = torch.tensor(stage.sigmas, dtype=torch.float32)
            audio_sigmas = audio.sigmas[stage.first : stage.first + stage.count + 1]
            rows, audio_rows = self.euler(rows, audio_rows, video_sigmas, audio_sigmas)
            x = packing.unpatchify_video_tokens(rows, self.FRAMES, *grid, CHANNELS, PATCH)
        return x, packing.unpack_audio_tokens(audio_rows.clone(), self.AUDIO), plan, expected_anchors, anchors_full


def _keyframe_images(count: int):
    from PIL import Image

    sizes = [(672, 384), (1344, 768)]  # width x height; 16:9, inside the served keyframe limits
    return [Image.new("RGB", sizes[i], (10 * (i + 1), 20, 30)) for i in range(count)]


def test_mixin_stand_in_run_with_keyframes():
    """Through the mixin's `__call__` on the Flash and base classes with fabricated encoders: mode off with a
    keyframe is the null plan bit for bit; the clean plan equals a written-out loop whose anchors are re-taken from
    the full-grid rows at every stage; every stage and the decode see the grid's anchor count; the conditioner and
    the VAE encoder get the keyframes at the full canvas; Flash defaults to 7 points; the refusals hold."""
    _need_torch()
    _need_ttnn()
    stand_in = _StandIn()
    mod, c2s, packing = stand_in.mod, stand_in.c2s, stand_in.packing
    flash_mod = _load("pipeline_minimax_h3_flash")
    clean = {
        "mode": "c2s",
        "spatial": {"A": SPATIAL[0], "beta": SPATIAL[1]},
        "delta": 0.002,
        "noise": "coupled",
        "decode": "none",
        "return_latents": True,
    }
    null_plan = {"mode": "c2s", "spatial": {"A": SPATIAL[0], "beta": SPATIAL[1]}, "delta": None, "return_latents": True}
    with stand_in.patched():
        flash = stand_in.make_pipeline(mod.MiniMaxH3C2SFlashPipeline, flash_layout=types.SimpleNamespace(gate=0.25))
        assert flash._c2s_default_num_inference_steps() == flash_mod.FLASH_DEFAULT_FORWARDS + 1 == 7
        assert (
            type(flash).__mro__[1] is mod.MiniMaxH3C2SMixin
            and type(flash).__mro__[2] is flash_mod.MiniMaxH3FlashPipeline
        )
        assert mod.MiniMaxH3C2SFlashPipeline._build_schedulers is flash_mod.MiniMaxH3FlashPipeline._build_schedulers
        assert mod.MiniMaxH3C2SFlashPipeline._step_endpoints is flash_mod.MiniMaxH3FlashPipeline._step_endpoints
        base = stand_in.make_pipeline(mod.MiniMaxH3C2SPipeline)
        image = _keyframe_images(1)[0]

        # ---- refusals (before any base work): references in a mode other than c2s, and on a student without them
        raises(
            lambda: flash(
                "p",
                references=[object()],
                c2s={"mode": "stages", "stages": [{"grid": [48, 84], "base_range": [0, 6]}]},
                num_frames=124,
            ),
            match="references run in mode 'c2s'",
        )
        fast = stand_in.make_pipeline(mod.MiniMaxH3C2SFastPipeline)
        raises(lambda: fast("p", references=[object()], c2s=clean, num_frames=124), match="takes no references")
        raises(
            lambda: flash("p", image=image, c2s={"mode": "fixed_grid", "grid": [24, 42]}, num_frames=124),
            match="fixed_grid",
        )
        raises(
            lambda: flash("p", image=image, aspect_ratio=(16, 9), c2s=clean, num_frames=124),
            match="aspect_ratio must not",
        )

        # ---- mode off with a keyframe = the null plan (one full-grid stage), bit for bit
        stand_in.reset()
        off = flash("p", image=image, c2s={"mode": "off", "return_latents": True}, num_frames=124, seed=_StandIn.SEED)
        assert off.c2s["keyframes"] is None and off.c2s["mode"] == "off" and off.c2s["num_inference_steps"] is None
        assert stand_in.prompt_keyframes == [[(1344, 768)]] and stand_in.encoded_keyframes == [[(1344, 768)]]
        assert [call["condition_rows"] for call in stand_in.calls] == [1008] and stand_in.decodes[-1][
            "condition_rows"
        ] == 1008
        off_calls = list(stand_in.calls)
        stand_in.reset()
        null = flash("p", image=image, c2s=null_plan, num_frames=124, seed=_StandIn.SEED)
        assert torch.equal(off.video_latents, null.video_latents) and torch.equal(off.audio_latents, null.audio_latents)
        assert stand_in.prompt_keyframes == [[(1344, 768)]] and stand_in.encoded_keyframes == [[(1344, 768)]]
        assert torch.equal(off_calls[0]["anchors"], stand_in.calls[0]["anchors"])
        assert null.c2s["keyframes"]["rows_per_stage"] == [[[48, 84], 1008]] and null.c2s["keyframes"]["canvas"] == [
            768,
            1344,
        ]
        assert null.c2s["num_inference_steps"] == 7 and [call["forwards"] for call in stand_in.calls] == [6]

        # ---- the clean plan on Flash (2/1/3) with one keyframe: the written-out loop, bit for bit
        stand_in.reset()
        out = flash("p", image=image, c2s=clean, num_frames=124, seed=_StandIn.SEED)
        x, audio, plan, expected_anchors, anchors_full = stand_in.reference(flash, clean, [image], 7)
        assert [call["grid"] for call in stand_in.calls] == [(24, 42), (32, 56), (48, 84)]
        assert [call["forwards"] for call in stand_in.calls] == [2, 1, 3]
        assert [call["condition_rows"] for call in stand_in.calls] == [252, 448, 1008]
        assert all(torch.equal(call["anchors"], expected) for call, expected in zip(stand_in.calls, expected_anchors))
        assert torch.equal(stand_in.calls[-1]["anchors"], anchors_full)  # the full-grid stage carries the plain rows
        assert torch.equal(out.video_latents, x) and torch.equal(out.audio_latents, audio)
        assert stand_in.prompt_keyframes == [[(1344, 768)]] and stand_in.encoded_keyframes == [[(1344, 768)]]
        assert out.c2s["keyframes"]["rows_per_stage"] == [[[24, 42], 252], [[32, 56], 448], [[48, 84], 1008]]
        assert [stage["condition_rows"] for stage in out.c2s["stages"]] == [252, 448, 1008]
        assert stand_in.decodes == [], "decode none: no VAE call"
        # Flash's endpoints per stage: 1 - the next sigma of the stage's slice, all on the grid, the grid covered.
        grid_endpoints = [1.0 - s for s in shifted(FLASH_RAW_GRID, VIDEO_SHIFT)[1:]]
        seen = [v for call in stand_in.calls for v in call["endpoints"]]
        assert len(seen) == 6 and all(min(abs(v - g) for g in grid_endpoints) < 1e-5 for v in seen)
        assert all(min(abs(v - g) for v in seen) < 1e-5 for g in grid_endpoints)

        # ---- decode with a keyframe pair on the base class (23/4/3/19): the final grid's anchor count reaches the VAE
        stand_in.reset()
        first, last = _keyframe_images(2)
        pair = {**clean, "decode": "auto"}
        out2 = base("p", image=first, last_image=last, c2s=pair, num_frames=124, seed=_StandIn.SEED)
        x2, audio2, plan2, expected2, _ = stand_in.reference(base, pair, [first, last], 50)
        assert [stage.count for stage in plan2.stages] == [23, 4, 3, 19]
        assert [call["condition_rows"] for call in stand_in.calls] == [504, 896, 1400, 2016]
        assert all(torch.equal(call["anchors"], expected) for call, expected in zip(stand_in.calls, expected2))
        assert torch.equal(out2.video_latents, x2) and torch.equal(out2.audio_latents, audio2)
        assert stand_in.decodes == [{"rows": 2016 + 37 * 1008, "condition_rows": 2016, "grid": (48, 84)}]
        assert stand_in.prompt_keyframes == [[(1344, 768), (1344, 768)]] and stand_in.encoded_keyframes == [
            [(1344, 768), (1344, 768)]
        ]
        assert out2.c2s["keyframes"]["anchors"] == ["first", "last"] and out2.c2s["decode_mode"] == "full"


def _positions(ids) -> set:
    return {tuple(round(float(v), 9) for v in row) for row in ids.tolist()}


def test_two_keyframes_at_every_length_on_every_plan():
    """Two keyframes (first + last) at 37, 72 and 107 latent frames through the mixin's `__call__` on the Base
    (23/4/3/19), HyperFlow (4/1/3), Flash (2/1/3) and LightX2V (2+2) plans: one `_denoise` call per plan stage with
    that grid's anchor count and sigma slice; every stage's anchor block is the DCT crop of each keyframe's OWN
    augmented full-grid rows, first then last; every stage layout puts "first" at the text length and "last" at the
    last pixel frame's time, with no position shared between the "last" block and the first block, the target or
    the audio; the full-grid stage carries the plain rows; the final latents equal the written-out loop."""
    _need_torch()
    _need_ttnn()
    import types as _types

    stand_in = _StandIn()
    mod, c2s, packing = stand_in.mod, stand_in.c2s, stand_in.packing
    hyperflow = _load("hyperflow_minimax_h3")
    contract = hyperflow.MiniMaxH3HyperFlow(
        version="stand-in",
        gate=0.25,
        sigmas=HYPERFLOW_RAW_GRID,
        video_shift=VIDEO_SHIFT,
        audio_shift=AUDIO_SHIFT,
        tasks=("t2va",),
    )
    plans = {
        "base": (mod.MiniMaxH3C2SPipeline, 50, {}, [23, 4, 3, 19]),
        "hyperflow": (mod.MiniMaxH3C2SHyperFlowPipeline, 9, {"hyperflow": contract}, [4, 1, 3]),
        "flash": (mod.MiniMaxH3C2SFlashPipeline, 7, {"flash_layout": _types.SimpleNamespace(gate=0.25)}, [2, 1, 3]),
        "turbo": (mod.MiniMaxH3C2STurboPipeline, 5, {"video_shift": 6.0, "audio_shift": AUDIO_SHIFT}, [2, 2]),
    }
    clean = {
        "mode": "c2s",
        "spatial": {"A": SPATIAL[0], "beta": SPATIAL[1]},
        "delta": 0.002,
        "noise": "coupled",
        "decode": "none",
        "return_latents": True,
    }
    pixel_frames = {37: 124, 72: 243, 107: 362}
    text = TEXT_TOKENS + 2 * KEYFRAME_TEXT
    first, last = _keyframe_images(2)
    layouts: list = []
    original = _StandIn.fake_denoise

    def recording(self, pipe, transformer, layout, *args, **kwargs):
        layouts.append(layout)
        return original(self, pipe, transformer, layout, *args, **kwargs)

    with stand_in.patched():
        _StandIn.fake_denoise = recording
        try:
            for frames, audio in DURATIONS.values():
                last_time = float(text) + packing._temporal_position_span(frames) - packing._ROPE_FRAME_RESCALE
                assert abs(last_time - (text + (pixel_frames[frames] - 1) * 5.0 / 3.0)) < 1e-9
                for name, (cls, steps, extra, counts) in plans.items():
                    stand_in.reset()
                    layouts.clear()
                    stand_in.FRAMES, stand_in.AUDIO = frames, audio
                    pipe = stand_in.make_pipeline(cls, **extra)
                    out = pipe(
                        "p",
                        image=first,
                        last_image=last,
                        c2s=clean,
                        num_frames=pixel_frames[frames],
                        seed=_StandIn.SEED,
                    )
                    x, audio_latents, plan, expected_anchors, anchors_full = stand_in.reference(
                        pipe, clean, [first, last], steps
                    )
                    grids = [(stage.grid[1] * 2, stage.grid[2] * 2) for stage in plan.stages]
                    assert [stage.count for stage in plan.stages] == counts, (name, frames)
                    assert [call["grid"] for call in stand_in.calls] == grids and [
                        call["forwards"] for call in stand_in.calls
                    ] == counts
                    assert [call["condition_rows"] for call in stand_in.calls] == [
                        2 * (g[0] // 2) * (g[1] // 2) for g in grids
                    ]
                    for call, stage in zip(stand_in.calls, plan.stages):
                        assert all(abs(a - b) < 1e-6 for a, b in zip(call["video_sigmas"], stage.sigmas)), (
                            name,
                            frames,
                            stage.index,
                        )
                    assert torch.equal(out.video_latents, x) and torch.equal(out.audio_latents, audio_latents), (
                        name,
                        frames,
                    )
                    assert torch.equal(stand_in.calls[-1]["anchors"], anchors_full)
                    assert len(layouts) == len(grids)
                    for call, expected, layout, grid in zip(stand_in.calls, expected_anchors, layouts, grids):
                        rpf = (grid[0] // 2) * (grid[1] // 2)
                        cond = 2 * rpf
                        own_first = c2s.keyframe_anchor_rows(anchors_full[:1008], 1, FULL_LATENT, grid, CHANNELS, PATCH)
                        own_last = c2s.keyframe_anchor_rows(anchors_full[1008:], 1, FULL_LATENT, grid, CHANNELS, PATCH)
                        assert torch.equal(call["anchors"], expected), (name, frames, grid)
                        assert torch.equal(call["anchors"][:rpf], own_first) and torch.equal(
                            call["anchors"][rpf:], own_last
                        )
                        assert not torch.equal(own_first, own_last), "the two fabricated keyframes must differ"
                        # The layout of that call: the base's fl2va layout at the stage grid.
                        ids = layout.position_ids
                        video_start = text + cond + 2 * audio
                        assert (
                            int(layout.num_condition_video_rows) == cond
                            and int(layout.video_indices[cond]) == video_start
                        )
                        assert torch.equal(layout.video_indices[:cond], torch.arange(text, text + cond))
                        assert layout.sequence_length == text + cond + 2 * audio + frames * rpf
                        assert bool((ids[text : text + rpf, 0] == float(text)).all())
                        assert bool((ids[text + rpf : text + cond, 0] == last_time).all())
                        last_frame = video_start + (frames - 1) * rpf
                        assert float(ids[last_frame, 0]) < last_time
                        assert torch.equal(ids[text : text + rpf, 1:], ids[video_start : video_start + rpf, 1:])
                        assert torch.equal(ids[text + rpf : text + cond, 1:], ids[last_frame : last_frame + rpf, 1:])
                        first_set, last_set = _positions(ids[text : text + rpf]), _positions(
                            ids[text + rpf : text + cond]
                        )
                        video_set, audio_set = _positions(ids[video_start:]), _positions(ids[text + cond : video_start])
                        assert len(first_set) == rpf and len(last_set) == rpf and not (first_set & last_set)
                        assert not (last_set & video_set) and not (last_set & audio_set) and not (first_set & audio_set)
                        assert len(first_set & video_set) == rpf  # frame 0, the base's design
                        row_slot, _ = packing.build_slot_routing(layout, roles=("video", "audio", "condition_video"))
                        assert bool((row_slot[text : text + cond] == 2).all())
                    report = out.c2s
                    assert report["keyframes"]["anchors"] == ["first", "last"]
                    assert report["keyframes"]["rows_per_stage"] == [
                        [list(g), 2 * (g[0] // 2) * (g[1] // 2)] for g in grids
                    ]
                    assert [stage["condition_rows"] for stage in report["stages"]] == [
                        2 * (g[0] // 2) * (g[1] // 2) for g in grids
                    ]
        finally:
            _StandIn.fake_denoise = original


# ------------------------------------------------------------------------------------------------ plain-script run

if __name__ == "__main__":
    _AS_SCRIPT = True
    failed = 0
    for name, function in sorted(globals().items()):
        if not name.startswith("test_") or not callable(function):
            continue
        try:
            function()
            print(f"PASS  {name}")
        except _Skip as reason:
            print(f"SKIP  {name}  ({reason})")
        except Exception as error:  # noqa: BLE001 - report every failure
            failed += 1
            print(f"FAIL  {name}  {type(error).__name__}: {error}")
    print(f"tree root {TREE_ROOT}; torch {'yes' if torch is not None else 'no'}; failed {failed}")
    sys.exit(1 if failed else 0)
