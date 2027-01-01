# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks of the C2S bench harness's job-file side (`c2s_bench_jobs`): the job keys, the conditioning
inputs (keyframes and references by file name), the task family and the pipeline block, and the converted-weight
cache key with fabricated adapter / Flash / PDD files and a fabricated cache root. No device, no ttnn, no torch:
the module under test imports none of them, so this file also runs as a plain script on a machine without pytest
(`python3 -I test_c2s_bench_jobs_minimax_h3.py`; every `test_*` function is called with a fresh temp folder).

Optional inputs: `H3_BENCH_CASES` (the benchmark kit's cases.json) turns on the test that walks the kit's cases
through the flash bench's USE_CASES / DURATION_SERIES; `C2S_JOBS_DIR` (a folder of job files) turns on the check
that every `*.json` in it still loads. The last two tests need the harness itself and so ttnn; they skip without it.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path

try:
    import pytest
except ImportError:  # the plain-script run on a machine without pytest
    pytest = None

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
        sys.modules[name] = module  # dataclasses look the module up by name
        spec.loader.exec_module(module)
    return module


J = _local_module("c2s_bench_jobs")
S = _local_module("c2s_cpu_test_support")
raises, skip = S.raises, S.skip

# The job keys: the request's (`C2SRequest`: mode, grid, stages, the mode c2s keys, the attention keys, start
# states), the harness's own, and this module's conditioning and step-cache keys.
JOB_KEYS = {
    "name", "prompt", "seed", "steps", "duration_s", "aspect", "mode", "grid", "stages", "decode", "audio_noise",
    "warm", "dump_latents", "delete_y4m", "clip", "note", "preset", "spatial", "delta", "grids", "noise", "eta",
    "temporal", "window", "apply_windows", "max_masks", "attn_window", "attn_windows", "windows", "attn_force_sparse",
    "attn_dense_above", "handover", "stage_forwards", "retime", "start", "dump_states", "pipeline", "sol_density",
    "image", "last_image", "references", "assets_dir", "ref_pool", "vsa_coarse", "step_cache", "windows_fixed",
    "mask_cache_mb",
}  # fmt: skip

ASSETS = "/assets"
COMMON = {
    "prompt": "CALIBRATED_FOX_PROMPT",
    "seed": 0,
    "aspect": [16, 9],
    "duration_s": 15,
    "warm": True,
    "dump_latents": False,
    "delete_y4m": True,
    "clip": True,
}
HF_ADAPTER = "/adapters/minimax_h3_hyperflow_8step_v1.0.safetensors"
# Fabricated Flash snapshot and PDD export locations: the loader checks neither (the cache check reads them later).
FLASH_SNAPSHOT = (
    "/weights/hub/models--VideoRebirthAI--hyperflow-h3-flash/snapshots/0123456789abcdef0123456789abcdef01234567"
)
PDD_EXPORT = "/weights/FastVideo-FastH3-Omni-8-Step-V1"
FLASH = {"class": "flash", "flash_path": FLASH_SNAPSHOT}
PDD = {"class": "pdd", "pdd_export_dir": PDD_EXPORT}
CLEAN = S.clean_request(
    temporal={"A": S.TEMPORAL[0], "beta": S.TEMPORAL[1]},
    eta=0.7,
    noise="coupled",
    attn_dense_above={"24x42": 0.75, "20x35": 0.6},
    window={"floor": list(S.WINDOW_FLOOR)},
)


def _write(tmp_path: Path, name: str, spec) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(spec, indent=1) + "\n")
    return path


def _ref_job(name: str, references: list, **extra) -> dict:
    return {"name": name, "mode": "off", "duration_s": 5, "references": references, **extra}


# ---------------------------------------------------------------------------------------------------- the key sets


def test_job_keys():
    assert set(J.JOB_KEYS) == JOB_KEYS
    assert J.PIPELINE_CLASSES == ("base", "turbo", "hyperflow", "fast", "flash", "pdd")
    assert set(J.C2S_REFERENCE_CLASSES) == {"base", "hyperflow", "flash", "pdd"}
    assert set(J.C2S_REFERENCE_CLASSES) <= set(J.PIPELINE_CLASSES)
    assert set(J.PIPELINE_PLAIN_KEYS) <= set(J.PIPELINE_BLOCK_KEYS)


def test_t2va_only_files_load_unchanged(tmp_path):
    """Files with t2va jobs only (base and the adapter classes, Sol on the bucketed path) load and resolve to t2va."""
    files = {
        "base": {"defaults": {**COMMON, "steps": 50, "pipeline": {"class": "base"}}, "jobs": [
            {"name": "g0_gate_off_5s", "mode": "off", "duration_s": 5},
            {"name": "g1_gate_null_5s", "mode": "c2s", "duration_s": 5, "spatial": {"A": 400.0, "beta": 2.0}, "delta": None},
            {"name": "fox_15s_c2s", **CLEAN},
        ]},
        "hyperflow": {"defaults": {**COMMON, "pipeline": {"class": "hyperflow", "lora_path": HF_ADAPTER, "lora_strength": 1.0}},
                      "jobs": [{"name": "fox_5s_off", "mode": "off", "duration_s": 5}, {"name": "fox_5s_c2s_d002", **CLEAN, "duration_s": 5}]},
        "hf_sol": {"defaults": {**COMMON, "pipeline": {"class": "hyperflow", "lora_path": HF_ADAPTER, "lora_strength": 1.0, "sol_config": {},
                                                        "dynamic_length": False, "trace_denoise": False, "bucket_ladder": [37888, 73472, 109312, 120320]}},
                   "jobs": [{"name": "fox_5s_off", "mode": "off", "duration_s": 5}]},
        "fast": {"defaults": {**COMMON, "pipeline": {"class": "fast", "lora_path": "/adapters/adapter_model.safetensors", "lora_strength": 1.0}},
                 "jobs": [{"name": "fox_15s_off", "mode": "off"}, {"name": "fox_15s_c2s_d002", "mode": "c2s", "spatial": CLEAN["spatial"], "delta": 0.002, "noise": "coupled"}]},
    }  # fmt: skip
    for name, spec in files.items():
        defaults, jobs = J.load_jobs(_write(tmp_path, f"{name}.json", spec))
        assert [job["name"] for job in jobs] == [job["name"] for job in spec["jobs"]]
        assert all(J.job_task(job) == "t2va" for job in jobs)
        pipeline = J.pipeline_spec(defaults, jobs)
        assert pipeline.class_name == spec["defaults"]["pipeline"]["class"]
        assert pipeline.task == "t2va" and pipeline.task_source == "jobs"
        assert pipeline.allow_cache_miss is False and pipeline.env == {}
    sol = J.pipeline_spec(files["hf_sol"]["defaults"], J.load_jobs(tmp_path / "hf_sol.json")[1])
    assert sol.kwargs == {"lora_path": HF_ADAPTER, "lora_strength": 1.0, "sol_config": {}, "dynamic_length": False,
                          "trace_denoise": False, "bucket_ladder": [37888, 73472, 109312, 120320]}  # fmt: skip
    # A bare list of jobs is a file without defaults.
    defaults, jobs = J.load_jobs(_write(tmp_path, "bare.json", [{"name": "a", "mode": "off"}]))
    assert defaults == {} and len(jobs) == 1


def test_preset_jobs_load(tmp_path):
    """A mode c2s job may name a preset instead of spelling the setting out (`C2SRequest.preset`); the loader passes
    the key through, with or without keys that override the preset's values."""
    spec = {"defaults": {**COMMON, "steps": 50, "pipeline": {"class": "base"}}, "jobs": [
        {"name": "fox_15s_h3", "mode": "c2s", "preset": "h3"},
        {"name": "fox_5s_wan_d01", "mode": "c2s", "preset": "paper-wan", "delta": 0.01, "duration_s": 5},
    ]}  # fmt: skip
    defaults, jobs = J.load_jobs(_write(tmp_path, "presets.json", spec))
    assert [(job["preset"], job.get("delta")) for job in jobs] == [("h3", None), ("paper-wan", 0.01)]
    assert all(J.job_task(job) == "t2va" for job in jobs)
    assert J.pipeline_spec(defaults, jobs).class_name == "base"


def test_job_file_mask_cache_mb(tmp_path):
    """`mask_cache_mb` is a job key (`C2SRequest.mask_cache_mb`: the window-mask cache's per-chip DRAM budget in MB,
    every mode but off, null = the pipeline's constant): a file with it loads, int or float, null in any mode; a
    budget that is not a number above 0 is refused by the loader. The harness hands the key to the request with
    the attention keys of every mode but off (read from its source: importing it imports ttnn)."""
    assert "mask_cache_mb" in J.JOB_KEYS
    spec = {
        "defaults": {**COMMON, "steps": 50, "pipeline": {"class": "base"}},
        "jobs": [
            {"name": "off", "mode": "off", "duration_s": 5, "mask_cache_mb": None},
            {"name": "null", **CLEAN, "mask_cache_mb": None},
            {"name": "mb1600", **CLEAN, "mask_cache_mb": 1600},
            {"name": "mb2400", **CLEAN, "mask_cache_mb": 2400.5},
        ],
    }
    path = _write(tmp_path, "jobs.json", spec)
    defaults, jobs = J.load_jobs(path)
    assert [job.get("mask_cache_mb") for job in jobs] == [None, None, 1600, 2400.5]
    assert J.pipeline_spec(defaults, jobs).class_name == "base"
    for bad in (0, -1, "1600", True, False, [1600]):
        spec["jobs"][2]["mask_cache_mb"] = bad
        _write(tmp_path, "jobs.json", spec)
        raises(lambda: J.load_jobs(path), match="mask_cache_mb")
    harness = (HERE / "test_c2s_bench_minimax_h3.py").read_text(encoding="utf-8")
    keys = next(
        ast.literal_eval(node.value)
        for node in ast.parse(harness).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "_ATTENTION_KEYS"
    )
    assert "mask_cache_mb" in keys and "attn_dense_above" in keys


def test_existing_job_files_still_load():
    folder = os.environ.get("C2S_JOBS_DIR")
    if not folder:
        skip("set C2S_JOBS_DIR to a folder of job files")
    paths = sorted(Path(folder).glob("*.json"))
    assert paths, f"no *.json in {folder}"
    for path in paths:
        defaults, jobs = J.load_jobs(path)
        spec = J.pipeline_spec(defaults, jobs)
        assert spec.class_name in J.PIPELINE_CLASSES, path


# ---------------------------------------------------------------------------------------------- conditioning inputs


def test_keyframe_jobs(tmp_path):
    job = {"name": "kf", "assets_dir": ASSETS, "image": "first.jpg", "last_image": "last.jpg"}
    spec = J.conditioning_spec(job)
    assert spec.task == "fl2va" and J.job_task(job) == "fl2va"
    assert spec.keyframes == ("first.jpg", "last.jpg")
    assert [str(p) for p in spec.paths()] == [f"{ASSETS}/first.jpg", f"{ASSETS}/last.jpg"]
    assert spec.counts() == {
        "keyframes": 2,
        "images": 0,
        "videos": 0,
        "videos_with_audio": 0,
        "audios": 0,
        "references": 0,
    }
    record = spec.record()
    assert record["image"] == "first.jpg" and record["last_image"] == "last.jpg" and record["references"] == []
    assert J.conditioning_spec({"name": "t", "mode": "off"}) is None and J.job_task({"name": "t"}) == "t2va"
    only_last = J.conditioning_spec({"name": "l", "assets_dir": ASSETS, "last_image": "last.jpg"})
    assert only_last.image is None and only_last.keyframes == ("last.jpg",)
    raises(lambda: J.conditioning_spec({"name": "x", "image": "first.jpg"}), match="assets_dir")
    raises(
        lambda: J.conditioning_spec({"name": "x", "assets_dir": ASSETS, "image": "../first.jpg"}),
        match="plain file name",
    )
    raises(lambda: J.conditioning_spec({"name": "x", "assets_dir": ASSETS, "image": ""}), match="plain file name")
    raises(
        lambda: J.conditioning_spec(
            {"name": "x", "assets_dir": ASSETS, "image": "a.jpg", "references": [{"image": "b.jpg"}]}
        ),
        match="different tasks",
    )
    # Through a file: the defaults carry assets_dir, the error names the job.
    path = _write(
        tmp_path,
        "kf.json",
        {"defaults": {**COMMON, "assets_dir": ASSETS}, "jobs": [{"name": "kf", "mode": "off", "image": "first.jpg"}]},
    )
    defaults, jobs = J.load_jobs(path)
    assert J.conditioning_spec(jobs[0]).assets_dir == ASSETS
    bad = _write(
        tmp_path, "bad.json", {"defaults": {**COMMON}, "jobs": [{"name": "kf", "mode": "off", "image": "first.jpg"}]}
    )
    raises(lambda: J.load_jobs(bad), match="job 'kf'")


def test_reference_jobs():
    references = [
        {"image": "a.jpg"},
        {"image": "b.jpg"},
        {"video": "v1.mp4"},
        {"video": "v2.mp4", "with_audio": False},
        {"audio": "s1.wav"},
    ]
    spec = J.conditioning_spec(_ref_job("r", references, assets_dir=ASSETS))
    assert spec.task == "ref2va"
    assert [r.kind for r in spec.references] == ["image", "image", "video", "video", "audio"]
    assert [r.carries_audio for r in spec.references] == [False, False, True, False, False]
    assert spec.counts() == {
        "keyframes": 0,
        "images": 2,
        "videos": 2,
        "videos_with_audio": 1,
        "audios": 1,
        "references": 5,
    }
    record = spec.record()
    assert record["references"][2] == {"kind": "video", "name": "v1.mp4", "with_audio": True}
    assert record["references"][3] == {"kind": "video", "name": "v2.mp4", "with_audio": False}
    assert record["references"][4] == {"kind": "audio", "name": "s1.wav"}
    assert [str(p) for p in spec.paths()][-1] == f"{ASSETS}/s1.wav"
    bad = lambda refs, text: raises(lambda: J.conditioning_spec(_ref_job("r", refs, assets_dir=ASSETS)), match=text)
    bad([], "non-empty")
    bad([{"image": "a.jpg", "video": "v.mp4"}], "exactly one")
    bad([{"image": "a.jpg", "with_audio": True}], "with_audio")
    bad([{"video": "v.mp4", "with_audio": "yes"}], "with_audio")
    bad([{"audio": "s.wav", "extra": 1}], "unknown keys")
    bad(["a.jpg"], "must be an object")
    bad([{"audio": f"s{i}.wav"} for i in range(4)], "at most 3 audios")
    bad([{"video": f"v{i}.mp4"} for i in range(4)], "at most 3 videos")
    bad([{"image": f"i{i}.jpg"} for i in range(10)], "at most 9 images")
    bad(
        [{"image": f"i{i}.jpg"} for i in range(9)] + [{"audio": f"s{i}.wav"} for i in range(3)] + [{"video": "v.mp4"}],
        "at most 12 references",
    )


def test_conditioning_from_case():
    assert J.conditioning_from_case({"id": "T", "task": "t2va"}) == {}
    assert J.conditioning_from_case({"id": "F1", "task": "fl2va", "images": ["a.jpg"]}) == {"image": "a.jpg"}
    assert J.conditioning_from_case({"id": "F2", "task": "fl2va", "images": ["a.jpg", "b.jpg"]}) == {
        "image": "a.jpg",
        "last_image": "b.jpg",
    }
    raises(
        lambda: J.conditioning_from_case({"id": "F3", "task": "fl2va", "images": ["a", "b", "c"]}), match="at most two"
    )
    raises(lambda: J.conditioning_from_case({"id": "F0", "task": "fl2va"}), match="at least one image")
    case = {"id": "R", "task": "ref2va", "images": ["i.jpg"], "videos": ["v1.mp4", "v2.mp4"], "audios": ["s.wav"]}
    assert J.conditioning_from_case(case) == {
        "references": [{"image": "i.jpg"}, {"video": "v1.mp4"}, {"video": "v2.mp4"}, {"audio": "s.wav"}]
    }
    assert J.conditioning_from_case(case, with_audio=[True, False])["references"][1:3] == [
        {"video": "v1.mp4", "with_audio": True},
        {"video": "v2.mp4", "with_audio": False},
    ]
    raises(lambda: J.conditioning_from_case(case, with_audio=[True]), match="one entry per video")
    raises(lambda: J.conditioning_from_case({"id": "X", "task": "x2va"}), match="unknown task")


def test_conditioning_digest():
    """The conditioning part of the harness's baseline key: the prompt as sent and the inputs (keyframes or
    references, their asset files, audio flags and order); nothing else of the job, so a mode c2s job and its
    mode-off twin share one and a job with other inputs gets another."""
    digest = J.conditioning_digest
    fox = "a fox in the snow"
    off = {"name": "off", "mode": "off", "duration_s": 5}
    c2s = {"name": "c2s", "mode": "c2s", "duration_s": 5, "delta": 0.002, "seed": 3, "warm": True}
    assert digest(off, fox) == digest(c2s, fox) and len(digest(off, fox)) == 12
    assert digest(off, fox) != digest(off, fox + ".")
    kf = {"name": "kf", "assets_dir": ASSETS, "image": "first.jpg"}
    assert digest(kf, fox) != digest(off, fox)
    assert digest(kf, fox) == digest({**kf, "mode": "c2s", "name": "kf2"}, fox)
    assert digest(kf, fox) != digest({**kf, "last_image": "last.jpg"}, fox)
    assert digest(kf, fox) != digest({**kf, "image": "other.jpg"}, fox)
    assert digest(kf, fox) != digest({**kf, "assets_dir": "/elsewhere"}, fox)
    ref = _ref_job("r", [{"image": "a.jpg"}, {"video": "v.mp4"}], assets_dir=ASSETS)
    assert digest(ref, fox) != digest(kf, fox) and digest(ref, fox) != digest(off, fox)
    silent = _ref_job("r", [{"image": "a.jpg"}, {"video": "v.mp4", "with_audio": False}], assets_dir=ASSETS)
    assert digest(silent, fox) != digest(ref, fox)
    reordered = _ref_job("r", [{"video": "v.mp4"}, {"image": "a.jpg"}], assets_dir=ASSETS)
    assert digest(reordered, fox) != digest(ref, fox)
    twin = _ref_job("r2", ref["references"], assets_dir=ASSETS, mode="c2s", ref_pool="none", seed=7)
    assert digest(twin, fox) == digest(ref, fox)
    raises(lambda: digest({"name": "x", "image": "a.jpg"}, fox), match="assets_dir")


def test_harness_source_claims():
    """What the harness takes from this module, read from its source (importing it imports ttnn): the job's own
    step-cache object goes to the pipeline as given (an explicit threshold 0 stays an explicit off there), the
    mode-off baseline is keyed by the conditioning digest, the row records the argument and the step-cache
    variable, and the converted-cache pre-check hands the loader's own multi-host ownership suffix to
    `cache_check` (the loader appends that suffix to the entry's directory)."""
    harness = (HERE / "test_c2s_bench_minimax_h3.py").read_text(encoding="utf-8")
    assert "step_cache_arg = step_cache_argument(job)" in harness
    assert 'gen["step_cache"] = step_cache_arg' in harness
    assert "step_cache_setting(job.get(" not in harness
    assert '"step_cache_arg": step_cache_arg,' in harness
    assert "STEP_CACHE_ENV: os.environ.get(STEP_CACHE_ENV)" in harness
    assert "digest = conditioning_digest(job, prompt)" in harness
    assert "shape = (duration_s, steps, aspect, digest)" in harness
    assert '"off_job_note": off_note,' in harness
    assert "from ....utils.cache import _cache_ownership_suffix" in harness
    assert "ownership=_cache_ownership_suffix(mesh_device)," in harness
    loader = (S.TREE_ROOT / "models" / "tt_dit" / "utils" / "cache.py").read_text(encoding="utf-8")
    assert "def _cache_ownership_suffix(mesh_device" in loader
    assert "ownership_suffix = _cache_ownership_suffix(mesh_device)" in loader
    assert "path = path / ownership_suffix" in loader
    assert 'return f"host_coords_r{min(rows)}-{max(rows)}_c{min(cols)}-{max(cols)}"' in loader


def _bench_tables() -> tuple[dict, dict]:
    """USE_CASES and DURATION_SERIES of the repo's flash bench, read from its source (importing it imports ttnn)."""
    source = (HERE / "test_bench_flash_minimax_h3.py").read_text()
    tables = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("USE_CASES", "DURATION_SERIES"):
                tables[node.targets[0].id] = ast.literal_eval(node.value)
    return tables["USE_CASES"], tables["DURATION_SERIES"]


def test_kit_cases_through_duration_series(tmp_path):
    """The real benchmark kit's cases.json, expanded with the flash bench's DURATION_SERIES (the same inputs at the
    other lengths), gives 21 loadable (use case, duration) jobs with the expected inputs and families."""
    path = os.environ.get("H3_BENCH_CASES")
    if not path or not Path(path).is_file():
        skip("set H3_BENCH_CASES to the benchmark kit's cases.json")
    loaded = json.loads(Path(path).read_text())
    loaded = loaded["cases"] if isinstance(loaded, dict) and "cases" in loaded else loaded
    cases = {case["id"]: case for case in loaded}
    use_cases, series = _bench_tables()
    for case_id, (anchor, duration) in series.items():
        cases.setdefault(case_id, dict(cases[anchor], id=case_id, duration_s=duration))
    silent = {"REF2VA-M": [True, False]}  # the PDD bench's way of keeping the case at three audio references
    jobs = []
    for use_case, (task, title, per_duration) in use_cases.items():
        for duration in (5, 10, 15):
            case = cases[per_duration[duration]]
            assert case["duration_s"] == duration, case["id"]
            anchor = series.get(case["id"], (case["id"], duration))[0]
            jobs.append(
                {
                    "name": f"uc{use_case}_{case['id']}_{duration}s",
                    "mode": "off",
                    "duration_s": duration,
                    "assets_dir": ASSETS,
                    **J.conditioning_from_case(case, with_audio=silent.get(anchor)),
                }
            )
    assert len(jobs) == 21
    by_family: dict = {"t2va": [], "ref2va": []}
    for job in jobs:
        by_family[J.pipeline_task_of(J.job_task(job))].append(job)
    assert len(by_family["t2va"]) == 9 and len(by_family["ref2va"]) == 12
    for family, members in by_family.items():
        defaults, loaded_jobs = J.load_jobs(
            _write(tmp_path, f"{family}.json", {"defaults": {**COMMON, "assets_dir": ASSETS}, "jobs": members})
        )
        spec = J.pipeline_spec(defaults, loaded_jobs)
        assert spec.task == family and spec.task_source == "jobs"
    tasks = {job["name"]: J.job_task(job) for job in jobs}
    assert (
        tasks["uc1_T2VA-L_5s"] == "t2va" and tasks["uc2_FL2VA-L_5s"] == "fl2va" and tasks["uc3_FL2VA-H_15s"] == "fl2va"
    )
    kf = {job["name"]: J.conditioning_spec(job) for job in by_family["t2va"] if J.job_task(job) == "fl2va"}
    assert all(spec.last_image is None for name, spec in kf.items() if name.startswith("uc2_"))
    assert all(spec.last_image is not None for name, spec in kf.items() if name.startswith("uc3_"))
    assert kf["uc3_FL2VA-L2_5s"].keyframes == kf["uc3_FL2VA-H_15s"].keyframes
    counts = {job["name"]: J.conditioning_spec(job).counts() for job in by_family["ref2va"]}
    assert counts["uc4_REF2VA-L_5s"] == {
        "keyframes": 0,
        "images": 1,
        "videos": 1,
        "videos_with_audio": 1,
        "audios": 1,
        "references": 3,
    }
    assert counts["uc5_REF2VA-M_10s"] == {
        "keyframes": 0,
        "images": 3,
        "videos": 2,
        "videos_with_audio": 1,
        "audios": 2,
        "references": 7,
    }
    assert counts["uc5_REF2VA-M5_5s"] == counts["uc5_REF2VA-M_10s"]
    assert counts["uc6_REF2VA-H_15s"] == {
        "keyframes": 0,
        "images": 6,
        "videos": 3,
        "videos_with_audio": 3,
        "audios": 3,
        "references": 12,
    }
    assert counts["uc7_SIZE-V_5s"] == {
        "keyframes": 0,
        "images": 0,
        "videos": 1,
        "videos_with_audio": 1,
        "audios": 0,
        "references": 1,
    }
    # A mixed file is refused with both families named.
    mixed = _write(tmp_path, "mixed.json", {"defaults": {**COMMON, "assets_dir": ASSETS}, "jobs": jobs})
    defaults, loaded_jobs = J.load_jobs(mixed)
    raises(lambda: J.pipeline_spec(defaults, loaded_jobs), match="one pipeline serves one task")


# ---------------------------------------------------------------------------------------------------- pipeline block


def test_pipeline_block_rules():
    kf = [{"name": "k", "mode": "off", "assets_dir": ASSETS, "image": "a.jpg"}]
    ref = [_ref_job("r", [{"image": "a.jpg"}], assets_dir=ASSETS)]
    t2va = [{"name": "t", "mode": "off"}]
    c2s = [{"name": "c", "mode": "c2s", "spatial": CLEAN["spatial"], "delta": 0.002}]
    spec = J.pipeline_spec({}, t2va)
    assert (spec.class_name, spec.task, spec.task_source) == ("base", "t2va", "jobs")
    assert J.pipeline_spec({}).task_source == "default"
    assert J.pipeline_spec({"pipeline": {"class": "base"}}, ref).task == "ref2va"
    assert J.pipeline_spec({"pipeline": {"class": "base", "task": "ref2va"}}, ref).task_source == "pipeline block"
    assert J.pipeline_spec({"pipeline": PDD}).task == "ref2va"
    raises(lambda: J.pipeline_spec({"pipeline": {"class": "base", "task": "t2va"}}, ref), match="not 't2va' jobs")
    raises(lambda: J.pipeline_spec({"pipeline": {"class": "base", "task": "ref2va"}}, kf), match="not 'ref2va' jobs")
    raises(lambda: J.pipeline_spec({"pipeline": {"class": "base", "task": "fl2va"}}), match="must be one of")
    raises(lambda: J.pipeline_spec({}, kf + ref), match="one pipeline serves one task")
    raises(lambda: J.pipeline_spec({"pipeline": {**PDD, "task": "t2va"}}), match="ref2va student")
    raises(lambda: J.pipeline_spec({"pipeline": PDD}, kf), match="not 'ref2va' jobs")
    assert J.pipeline_spec({"pipeline": PDD}, ref).task_source == "class"
    raises(
        lambda: J.pipeline_spec({"pipeline": {"class": "fast", "lora_path": "/a.safetensors"}}, kf),
        match="no keyframes",
    )
    # Flash and PDD have C2S classes in the pipeline code (mode c2s loads; PDD with references only).
    assert J.pipeline_spec({"pipeline": FLASH}, c2s).class_name == "flash"
    assert J.pipeline_spec({"pipeline": PDD}, [{**ref[0], **c2s[0]}]).task == "ref2va"
    raises(lambda: J.pipeline_spec({"pipeline": PDD}, c2s), match="not 'ref2va' jobs")
    assert J.pipeline_spec({"pipeline": {"class": "base"}}, c2s).task == "t2va"
    # References in a C2S mode: the classes with references load (with the ref_pool switch), Fast and Turbo refuse.
    c2s_ref = [{**ref[0], **c2s[0], "ref_pool": "none"}]
    needs = {
        "hyperflow": {"lora_path": HF_ADAPTER},
        "flash": {"flash_path": FLASH_SNAPSHOT},
        "pdd": {"pdd_export_dir": PDD_EXPORT},
    }
    for name in ("base", "hyperflow", "flash", "pdd"):
        assert J.pipeline_spec({"pipeline": {"class": name, **needs.get(name, {})}}, c2s_ref).task == "ref2va"
    raises(
        lambda: J.pipeline_spec({"pipeline": {"class": "fast", "lora_path": "/a.safetensors"}}, c2s_ref),
        match="takes no references",
    )
    raises(
        lambda: J.pipeline_spec({"pipeline": {"class": "turbo", "lora_path": "/a.safetensors"}}, c2s_ref),
        match="takes no references",
    )
    assert (
        J.pipeline_spec({"pipeline": {"class": "turbo", "lora_path": "/a.safetensors"}}, ref).task == "ref2va"
    )  # mode off: fine
    assert "ref_pool" in J.JOB_KEYS and "vsa_coarse" in J.JOB_KEYS
    raises(lambda: J.pipeline_spec({"pipeline": {"class": "other"}}), match="class")
    raises(
        lambda: J.pipeline_spec({"pipeline": {"class": "base", "tdp_watts": 160}}), match="not ones the harness passes"
    )
    raises(lambda: J.pipeline_spec({"pipeline": {"class": "base", "lora_path": "/a"}}), match="adapter class")
    raises(
        lambda: J.pipeline_spec({"pipeline": {"class": "hyperflow", "lora_path": "/a", "vsa_sparsity": 0}}),
        match="'fast' class",
    )
    raises(lambda: J.pipeline_spec({"pipeline": {"class": "base", "flash_path": "/x"}}), match="'flash' class")
    raises(lambda: J.pipeline_spec({"pipeline": {"class": "base", "pdd_export_dir": "/x"}}), match="'pdd' class")
    raises(lambda: J.pipeline_spec({"pipeline": {"class": "base", "env": "x"}}), match="env")
    raises(lambda: J.pipeline_spec({"pipeline": {"class": "base", "allow_cache_miss": 1}}), match="allow_cache_miss")
    raises(lambda: J.pipeline_spec({"pipeline": {"class": "base", "sol_config": 1}}), match="sol_config")
    # Flash: flash_path from the block, else MINIMAX_H3_FLASH_PATH (the block's env, then the process environment);
    # without either the file is refused. No path has a default and none is checked here (the cache check reads it).
    flash = J.pipeline_spec({"pipeline": FLASH}, kf)
    assert flash.flash_path == FLASH_SNAPSHOT and flash.task == "t2va" and flash.allow_cache_miss is False
    other = J.pipeline_spec({"pipeline": {"class": "flash", "flash_path": "/other", "allow_cache_miss": True}})
    assert other.flash_path == "/other" and other.allow_cache_miss is True
    saved = os.environ.pop(J.FLASH_PATH_ENV, None)
    try:
        raises(lambda: J.pipeline_spec({"pipeline": {"class": "flash"}}, kf), match="flash_path")
        from_block = J.pipeline_spec({"pipeline": {"class": "flash", "env": {J.FLASH_PATH_ENV: "/from/block"}}}, kf)
        assert from_block.flash_path == "/from/block" and from_block.env == {J.FLASH_PATH_ENV: "/from/block"}
        os.environ[J.FLASH_PATH_ENV] = "/from/environment"
        assert J.pipeline_spec({"pipeline": {"class": "flash"}}, kf).flash_path == "/from/environment"
        assert J.pipeline_spec({"pipeline": FLASH}, kf).flash_path == FLASH_SNAPSHOT  # the block's own key wins
    finally:
        os.environ.pop(J.FLASH_PATH_ENV, None)
        if saved is not None:
            os.environ[J.FLASH_PATH_ENV] = saved
    # PDD: pdd_export_dir is required (the class reads no variable for it); env values become strings, the plain
    # keys pass through.
    raises(lambda: J.pipeline_spec({"pipeline": {"class": "pdd"}}, ref), match="pdd_export_dir")
    pdd = J.pipeline_spec(
        {"pipeline": {**PDD, "env": {"MINIMAX_H3_DIT_FSDP": 0}, "coresident": False, "warmup": False}}, ref
    )
    assert pdd.pdd_export_dir == PDD_EXPORT and pdd.env == {"MINIMAX_H3_DIT_FSDP": "0"}
    assert pdd.kwargs == {"pdd_export_dir": PDD_EXPORT, "coresident": False, "warmup": False}
    fast = J.pipeline_spec({"pipeline": {"class": "fast", "lora_path": "/a.safetensors", "vsa_sparsity": 0}}, t2va)
    assert fast.env == {J.VSA_SPARSITY_ENV: "0.0"} and fast.lora_strength == 1.0
    hf = J.pipeline_spec(
        {"pipeline": {"class": "hyperflow", "lora_path": "/a.safetensors", "lora_strength": "1", "dit_fsdp": True}}
    )
    assert hf.kwargs == {"lora_path": "/a.safetensors", "lora_strength": 1.0, "dit_fsdp": True}
    record = hf.record()
    assert record["class"] == "hyperflow" and record["kwargs"]["dit_fsdp"] is True
    # The adapter strength the way the path is read: the block's own key, else MINIMAX_H3_LORA_STRENGTH (the block's
    # env, then the process environment), else 1.0; always in the kwargs, so the factory and the cache key start
    # from one number (the factory reads the variable itself when the kwarg is left out). A non-number or a
    # non-positive value is refused at load time; a class without an adapter takes no strength.
    adapter = {"class": "hyperflow", "lora_path": "/a.safetensors"}
    saved = os.environ.pop(J.LORA_STRENGTH_ENV, None)
    try:
        assert J.pipeline_spec({"pipeline": adapter}).kwargs == {"lora_path": "/a.safetensors", "lora_strength": 1.0}
        from_block = J.pipeline_spec({"pipeline": {**adapter, "env": {J.LORA_STRENGTH_ENV: 0.5}}})
        assert from_block.kwargs["lora_strength"] == 0.5 and from_block.lora_strength == 0.5
        assert from_block.env == {J.LORA_STRENGTH_ENV: "0.5"}
        os.environ[J.LORA_STRENGTH_ENV] = "0.25"
        assert J.pipeline_spec({"pipeline": adapter}).lora_strength == 0.25
        assert J.pipeline_spec({"pipeline": {**adapter, "env": {J.LORA_STRENGTH_ENV: "0.5"}}}).lora_strength == 0.5
        assert J.pipeline_spec({"pipeline": {**adapter, "lora_strength": 2}}).lora_strength == 2.0  # the block wins
        assert J.pipeline_spec({"pipeline": {"class": "base", "env": {J.LORA_STRENGTH_ENV: "0.5"}}}).kwargs == {}
        os.environ[J.LORA_STRENGTH_ENV] = "strong"
        raises(lambda: J.pipeline_spec({"pipeline": adapter}), match=J.LORA_STRENGTH_ENV)
        os.environ[J.LORA_STRENGTH_ENV] = "0"
        raises(lambda: J.pipeline_spec({"pipeline": adapter}), match="positive")
    finally:
        os.environ.pop(J.LORA_STRENGTH_ENV, None)
        if saved is not None:
            os.environ[J.LORA_STRENGTH_ENV] = saved
    raises(lambda: J.pipeline_spec({"pipeline": {**adapter, "lora_strength": -1}}), match="positive")


def test_dynamic_length_and_fsdp_rules():
    env: dict = {}
    assert J.resolve_dynamic_length({}, env) is True
    assert J.resolve_dynamic_length({}, env, preset_dynamic_length=False) is False
    assert J.resolve_dynamic_length({"dynamic_length": False}, env) is False
    assert J.resolve_dynamic_length({"bucket_ladder": [256]}, env) is False
    assert J.resolve_dynamic_length({"trace_denoise": False}, env) is False
    assert J.resolve_dynamic_length({"trace_denoise": None}, env) is True
    assert J.resolve_dynamic_length({}, {"MINIMAX_H3_DYNAMIC_LENGTH": "0"}) is False
    assert J.resolve_dynamic_length({"bucket_ladder": [256]}, {"MINIMAX_H3_DYNAMIC_LENGTH": "1"}) is True
    raises(lambda: J.resolve_dynamic_length({}, {"MINIMAX_H3_DYNAMIC_LENGTH": "yes"}))
    assert J.resolve_dit_fsdp({}, env, "t2va", True) == (False, "default")
    assert J.resolve_dit_fsdp({}, env, "ref2va", True) == (True, "dynamic ref2va")
    assert J.resolve_dit_fsdp({}, env, "ref2va", False) == (False, "default")
    assert J.resolve_dit_fsdp({"dit_fsdp": True}, env, "ref2va", False) == (True, "kwarg")
    assert J.resolve_dit_fsdp({}, env, "ref2va", False, preset_dit_fsdp=True) == (True, "preset")
    assert J.resolve_dit_fsdp({"dit_fsdp": True}, {"MINIMAX_H3_DIT_FSDP": "0"}, "ref2va", True) == (
        False,
        "from MINIMAX_H3_DIT_FSDP",
    )
    raises(lambda: J.resolve_dit_fsdp({}, {"MINIMAX_H3_DIT_FSDP": "2"}, "t2va", True))


# ------------------------------------------------------------------------------------------- the converted-cache key

# Digest prefixes of the kind the classes derive (12 hex characters, padded to a full digest).
HF_DIGEST, TURBO_DIGEST, FAST_DIGEST = "9297f4505bfd" + "0" * 52, "c3d4a2cf618e" + "0" * 52, "42dc502a2078" + "0" * 52
FLASH_T2VA_DIGEST, FLASH_REF_DIGEST, PDD_DIGEST = (
    "f77e8d8073f9" + "0" * 52,
    "72ed15ebbbe4" + "0" * 52,
    "513b21834aa5" + "0" * 52,
)


def test_cache_key_strings():
    P = J.PipelineSpec
    key = J.cache_key
    assert key(P("base", "t2va"), dit_fsdp=False) == "transformer_resident_adaln"
    assert key(P("base", "ref2va"), dit_fsdp=True) == "transformer_ref_resident_adaln_fsdp"
    assert key(P("base", "ref2va"), dit_fsdp=False) == "transformer_ref_resident_adaln"
    hf = P("hyperflow", "t2va", kwargs={"lora_path": HF_ADAPTER, "lora_strength": 1.0})
    assert (
        key(hf, dit_fsdp=False, lora_digest=HF_DIGEST)
        == "transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0"
    )
    hf_ref = P("hyperflow", "ref2va", kwargs={"lora_path": HF_ADAPTER})
    assert (
        key(hf_ref, dit_fsdp=True, lora_digest=HF_DIGEST)
        == "transformer_ref_resident_adaln_fsdp_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0"
    )
    turbo = P("turbo", "t2va", kwargs={"lora_path": "/adapters/minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors"})
    assert (
        key(turbo, dit_fsdp=False, lora_digest=TURBO_DIGEST)
        == "transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16_c3d4a2cf618e_x1.0"
    )
    fast = P("fast", "t2va", kwargs={"lora_path": "/x/vsa-datafree/adapter_model.safetensors"})
    assert (
        key(fast, dit_fsdp=False, vsa=True, lora_digest=FAST_DIGEST)
        == "transformer_resident_adaln_adapter_model_42dc502a2078_x1.0_vsa"
    )
    assert (
        key(fast, dit_fsdp=False, vsa=False, lora_digest=FAST_DIGEST)
        == "transformer_resident_adaln_adapter_model_42dc502a2078_x1.0"
    )
    assert key(
        P("fast", "t2va", kwargs={"lora_path": "/a.safetensors", "lora_strength": 0.5}),
        dit_fsdp=False,
        lora_digest=FAST_DIGEST,
    ).endswith("_x0.5")
    flash = P("flash", "t2va", kwargs={"flash_path": FLASH_SNAPSHOT})
    assert (
        key(flash, dit_fsdp=False, flash_digest=FLASH_T2VA_DIGEST)
        == "transformer_resident_adaln_flash_fl2va_bf16_f77e8d8073f9"
    )
    flash_ref = P("flash", "ref2va", kwargs={"flash_path": FLASH_SNAPSHOT})
    assert (
        key(flash_ref, dit_fsdp=False, flash_digest=FLASH_REF_DIGEST)
        == "transformer_ref_resident_adaln_flash_ref2va_bf16_72ed15ebbbe4"
    )
    assert (
        key(flash_ref, dit_fsdp=True, flash_digest=FLASH_REF_DIGEST)
        == "transformer_ref_resident_adaln_fsdp_flash_ref2va_bf16_72ed15ebbbe4"
    )
    pdd = P("pdd", "ref2va", kwargs={"pdd_export_dir": PDD_EXPORT})
    assert (
        key(pdd, dit_fsdp=True, vsa=True, pdd_digest=PDD_DIGEST)
        == "transformer_ref_resident_adaln_fsdp_pdd_513b21834aa5_vsa"
    )
    raises(lambda: key(hf, dit_fsdp=False), match="digest")
    raises(lambda: key(flash, dit_fsdp=False), match="digest")
    raises(lambda: key(pdd, dit_fsdp=True), match="digest")
    entry = J.cache_entry_dir("/cache", "transformer_resident_adaln", (4, 8))
    assert str(entry) == "/cache/minimax-h3/transformer_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16"
    assert str(J.cache_entry_dir("/cache", "k", (4, 32), 0, 1)).endswith("/k/TP4_0_SP32_1_mesh4x32_bf16")
    assert str(J.cache_entry_dir("/cache", "k", (4, 32), ownership="host_coords_r0-3_c0-7")).endswith(
        "/k/TP4_0_SP32_1_mesh4x32_bf16/host_coords_r0-3_c0-7"
    )


def _fake_flash_snapshot(root: Path) -> Path:
    """A Flash snapshot in the hub's layout: the partition dirs hold symlinks to blobs named by their hash."""
    blobs = root / "blobs"
    blobs.mkdir(parents=True)
    snapshot = root / "snapshots" / "abc"
    for task, subfolder in J.FLASH_SUBFOLDERS.items():
        partition = snapshot / subfolder
        partition.mkdir(parents=True)
        (partition / "config.json").write_text(json.dumps({"hyperflow_gate": 0.25, "num_layers": 50, "task": task}))
        weight_map = {
            "a.weight": "shard-1.safetensors",
            "b.weight": "shard-2.safetensors",
            "c.weight": "shard-1.safetensors",
        }
        (partition / J.INDEX_FILE).write_text(json.dumps({"weight_map": weight_map}))
        for shard in set(weight_map.values()):
            content = f"{task}:{shard}".encode()
            blob = blobs / hashlib.sha256(content).hexdigest()
            blob.write_bytes(content)
            (partition / shard).symlink_to(blob)
    return snapshot


def _fake_pdd_export(root: Path, sparsity: float = 0.9) -> Path:
    export = root / "FastVideo-FastH3-Omni-8-Step-V1"
    (export / "transformer_ref").mkdir(parents=True)
    (export / "transformer_ref" / J.INDEX_FILE).write_text(
        json.dumps({"weight_map": {"proj_out.weight": "s.safetensors"}})
    )
    (export / "checkpoint-identity.json").write_text(json.dumps({"aggregate_sha256": PDD_DIGEST}))
    (export / J.PDD_CONTRACT_FILE).write_text(json.dumps({"vsa_sparsity": sparsity, "pdd_steps": 32}))
    return export


def _mark_complete(root: Path, key: str, mesh=(4, 8), ownership: str = "") -> Path:
    entry = J.cache_entry_dir(root, key, mesh, ownership=ownership)
    entry.mkdir(parents=True, exist_ok=True)
    (entry / J.CACHE_DICT_FILE).touch()
    return entry


def test_cache_check_with_fabricated_files(tmp_path):
    adapter = tmp_path / "minimax_h3_hyperflow_8step_v1.0.safetensors"
    adapter.write_bytes(b"not a real adapter " * 1000)
    digest = hashlib.sha256(adapter.read_bytes()).hexdigest()
    assert J.file_sha256(adapter) == digest
    cache = tmp_path / "tt_dit_cache"
    hf_key = f"transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_{digest[:12]}_x1.0"
    _mark_complete(cache, hf_key)
    hf = J.PipelineSpec("hyperflow", "t2va", kwargs={"lora_path": str(adapter), "lora_strength": 1.0})
    check = J.cache_check(hf, cache_root=cache, mesh_shape=(4, 8), environ={})
    assert check["key"] == hf_key and check["hit"] is True and check["dynamic_length"] is True
    assert check["dit_fsdp"] is False and check["vsa"] is False and check["digests"] == {"lora_digest": digest[:12]}
    assert check["entry"] == str(cache / "minimax-h3" / hf_key / "TP4_0_SP8_1_mesh4x8_bf16")
    # Another mesh, another strength, an incomplete entry (no cache_dict.json), no cache root: all misses.
    assert J.cache_check(hf, cache_root=cache, mesh_shape=(4, 32), environ={})["hit"] is False
    half = J.PipelineSpec("hyperflow", "t2va", kwargs={"lora_path": str(adapter), "lora_strength": 0.5})
    assert J.cache_check(half, cache_root=cache, mesh_shape=(4, 8), environ={})["hit"] is False
    # The strength from the block's env keys the same entry as the explicit one (the factory would read it too).
    half_key = hf_key.replace("_x1.0", "_x0.5")
    from_env = J.pipeline_spec(
        {"pipeline": {"class": "hyperflow", "lora_path": str(adapter), "env": {J.LORA_STRENGTH_ENV: 0.5}}}
    )
    assert J.cache_check(from_env, cache_root=cache, mesh_shape=(4, 8), environ={})["key"] == half_key
    _mark_complete(cache, half_key)
    assert J.cache_check(from_env, cache_root=cache, mesh_shape=(4, 8), environ={})["hit"] is True
    # A multi-host mesh: the loader keys each host's part under an ownership suffix; the pre-check looks there when
    # told the suffix, and an unsuffixed marker does not stand in for it (nor the other way round).
    multi = dict(cache_root=cache, mesh_shape=(4, 32), environ={})
    own = "host_coords_r0-3_c0-7"
    assert J.cache_check(hf, ownership=own, **multi)["entry"] == str(
        cache / "minimax-h3" / hf_key / "TP4_0_SP32_1_mesh4x32_bf16" / own
    )
    _mark_complete(cache, hf_key, mesh=(4, 32))  # an unsuffixed marker
    assert J.cache_check(hf, **multi)["hit"] is True and J.cache_check(hf, ownership=own, **multi)["hit"] is False
    _mark_complete(cache, hf_key, mesh=(4, 32), ownership=own)
    owned = J.cache_check(hf, ownership=own, **multi)
    assert owned["hit"] is True and owned["ownership"] == own
    assert J.cache_check(hf, ownership="host_coords_r0-3_c8-15", **multi)["hit"] is False
    assert J.cache_check(hf, **multi)["ownership"] is None
    J.cache_entry_dir(cache, "transformer_resident_adaln", (4, 8)).mkdir(parents=True)
    base = J.cache_check(J.PipelineSpec("base", "t2va"), cache_root=cache, mesh_shape=(4, 8), environ={})
    assert base["key"] == "transformer_resident_adaln" and base["hit"] is False
    none = J.cache_check(J.PipelineSpec("base", "t2va"), cache_root=None, mesh_shape=(4, 8), environ={})
    assert none["hit"] is False and none["entry"] is None
    # ref2va on the dynamic path keys FSDP; MINIMAX_H3_DIT_FSDP=0 (the pipeline block's env) keys the plain one.
    _mark_complete(cache, "transformer_ref_resident_adaln")
    ref = J.PipelineSpec("base", "ref2va")
    assert (
        J.cache_check(ref, cache_root=cache, mesh_shape=(4, 8), environ={})["key"]
        == "transformer_ref_resident_adaln_fsdp"
    )
    ref_env = J.PipelineSpec("base", "ref2va", env={"MINIMAX_H3_DIT_FSDP": "0"})
    check = J.cache_check(ref_env, cache_root=cache, mesh_shape=(4, 8))  # environ: os.environ plus the spec's env
    assert (
        check["key"] == "transformer_ref_resident_adaln"
        and check["hit"] is True
        and check["dit_fsdp_source"] == "from MINIMAX_H3_DIT_FSDP"
    )
    sol = J.PipelineSpec("base", "ref2va", kwargs={"sol_config": {}, "dynamic_length": False, "trace_denoise": False})
    assert (
        J.cache_check(sol, cache_root=cache, mesh_shape=(4, 8), environ={})["key"] == "transformer_ref_resident_adaln"
    )
    # Flash: the partition digest from config + index + blob names; the task picks the partition.
    snapshot = _fake_flash_snapshot(tmp_path / "hub")
    for task, subfolder in J.FLASH_SUBFOLDERS.items():
        partition = snapshot / subfolder
        index = partition / J.INDEX_FILE
        shards = sorted({partition / name for name in json.loads(index.read_text())["weight_map"].values()})
        layout = hashlib.sha256((partition / "config.json").read_bytes() + index.read_bytes()).hexdigest()
        ids = [Path(os.path.realpath(shard)).name[:16] for shard in shards]
        expected = hashlib.sha256(
            f"{layout}:{hashlib.sha256(':'.join(ids).encode()).hexdigest()[:16]}".encode()
        ).hexdigest()
        assert J.flash_partition_digest(partition) == expected
        spec = J.PipelineSpec("flash", task, kwargs={"flash_path": str(snapshot)}, env={"MINIMAX_H3_DIT_FSDP": "0"})
        check = J.cache_check(spec, cache_root=cache, mesh_shape=(4, 8))
        transformer = "transformer_ref" if task == "ref2va" else "transformer"
        assert (
            check["key"] == f"{transformer}_resident_adaln_flash_{subfolder}_{expected[:12]}" and check["hit"] is False
        )
        _mark_complete(cache, check["key"])
        assert J.cache_check(spec, cache_root=cache, mesh_shape=(4, 8))["hit"] is True
    flash_ref = J.PipelineSpec("flash", "ref2va", kwargs={"flash_path": str(snapshot)})
    assert J.cache_check(flash_ref, cache_root=cache, mesh_shape=(4, 8), environ={})["key"].startswith(
        "transformer_ref_resident_adaln_fsdp_flash_ref2va_bf16_"
    )
    # A shard replaced in place (a plain file instead of the blob link) changes the digest.
    partition = snapshot / "fl2va_bf16"
    (partition / "shard-1.safetensors").unlink()
    (partition / "shard-1.safetensors").write_bytes(b"replaced")
    assert J.flash_partition_digest(partition) != expected
    # PDD: the export's identity, FSDP on the dynamic ref2va path, VSA from the contract unless the env says 0.
    export = _fake_pdd_export(tmp_path)
    assert J.pdd_export_digest(export / "transformer_ref") == PDD_DIGEST
    pdd = J.PipelineSpec("pdd", "ref2va", kwargs={"pdd_export_dir": str(export)})
    check = J.cache_check(pdd, cache_root=cache, mesh_shape=(4, 8), environ={})
    assert check["key"] == f"transformer_ref_resident_adaln_fsdp_pdd_{PDD_DIGEST[:12]}_vsa" and check["vsa"] is True
    dense = J.cache_check(pdd, cache_root=cache, mesh_shape=(4, 8), environ={J.VSA_SPARSITY_ENV: "0"})
    assert dense["key"] == f"transformer_ref_resident_adaln_fsdp_pdd_{PDD_DIGEST[:12]}"
    (export / "checkpoint-identity.json").unlink()
    index_hash = hashlib.sha256((export / "transformer_ref" / J.INDEX_FILE).read_bytes()).hexdigest()
    assert J.pdd_export_digest(export / "transformer_ref") == index_hash
    # Fast: VSA at the trained sparsity unless the block's vsa_sparsity (-> env) says 0.
    fast = J.PipelineSpec("fast", "t2va", kwargs={"lora_path": str(adapter)})
    assert J.cache_check(fast, cache_root=cache, mesh_shape=(4, 8), environ={})["key"].endswith("_x1.0_vsa")
    assert not J.cache_check(fast, cache_root=cache, mesh_shape=(4, 8), environ={J.VSA_SPARSITY_ENV: "0.0"})[
        "key"
    ].endswith("_vsa")
    # checkpoint_id: a blob-named file is named by its hash prefix, a plain file by path, size and mtime.
    blob = tmp_path / ("a" * 64)
    blob.write_bytes(b"x")
    assert J.checkpoint_id(blob) == "a" * 16
    plain = tmp_path / "plain.bin"
    plain.write_bytes(b"x")
    assert J.checkpoint_id(plain) != J.checkpoint_id(blob) and len(J.checkpoint_id(plain, blob)) == 16


# ----------------------------------------------------------------------------------------- the harness itself (ttnn)


def _harness():
    if S.AS_SCRIPT or pytest is None:
        skip("the harness needs the tree (a package context) and ttnn")
    pytest.importorskip("ttnn")
    from . import test_c2s_bench_minimax_h3 as harness

    return harness


def test_harness_pipeline_build_converts_the_block():
    harness = _harness()
    from ....models.transformers.minimax_h3.sol_attn import MiniMaxH3SolConfig

    defaults = {"pipeline": {"class": "hyperflow", "lora_path": HF_ADAPTER, "lora_strength": 1.0, "sol_config": {"tau": 1.25},
                             "dynamic_length": False, "trace_denoise": False, "bucket_ladder": [37888, 120320]}}  # fmt: skip
    spec, cls, kwargs, env = harness._pipeline_build(defaults, [{"name": "t", "mode": "off"}])
    assert cls is harness._PIPELINE_CLASSES["hyperflow"] and spec.task == "t2va"
    assert kwargs["sol_config"] == MiniMaxH3SolConfig(tau=1.25) and kwargs["bucket_ladder"] == (37888, 120320)
    assert kwargs["dynamic_length"] is False and env == {}
    assert harness._pipeline_build({"pipeline": {"class": "base"}})[2] == {}
    assert harness._pipeline_build({"pipeline": {"class": "fast", "lora_path": "/a", "vsa_sparsity": 0}})[3] == {
        "MINIMAX_H3_VSA_SPARSITY": "0.0"
    }


def test_harness_classes_and_default_steps():
    harness = _harness()
    from ....pipelines.minimax_h3.pipeline_minimax_h3_c2s import (
        MiniMaxH3C2SFlashPipeline,
        MiniMaxH3C2SMixin,
        MiniMaxH3C2SPDDPipeline,
    )
    from ....pipelines.minimax_h3.pipeline_minimax_h3_flash import FLASH_DEFAULT_FORWARDS, MiniMaxH3FlashPipeline
    from ....pipelines.minimax_h3.pipeline_minimax_h3_pdd import MiniMaxH3PDDPipeline

    flash, pdd = harness._PIPELINE_CLASSES["flash"], harness._PIPELINE_CLASSES["pdd"]
    assert flash is MiniMaxH3C2SFlashPipeline  # the pipeline module's own C2S classes, not bench-only ones
    assert pdd is MiniMaxH3C2SPDDPipeline
    assert issubclass(flash, MiniMaxH3C2SMixin) and issubclass(flash, MiniMaxH3FlashPipeline)
    assert issubclass(pdd, MiniMaxH3C2SMixin) and issubclass(pdd, MiniMaxH3PDDPipeline)
    assert pdd.c2s_references and pdd.c2s_vsa_full_grid and flash.c2s_references and not flash.c2s_vsa_full_grid
    # The default step counts without an instance: Flash's is a constant, PDD's reads the export's contract.
    assert flash._c2s_default_num_inference_steps(object()) == FLASH_DEFAULT_FORWARDS + 1 == 7
    assert flash._base_partitions("t2va") == ("text_encoder", "vae", "audio_vae")
    assert pdd._base_partitions("ref2va") == ("text_encoder", "vae", "audio_vae")
    assert harness._PIPELINE_CLASSES["base"]._base_partitions("ref2va")[0] == "transformer_ref"


if __name__ == "__main__":
    sys.exit(S.run_as_script(globals()))
