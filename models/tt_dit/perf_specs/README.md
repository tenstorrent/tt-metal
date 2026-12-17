# tt-dit perf specs

Each folder here is one perf spec, run by `models/tt_dit/tools/model_perf.py` (the harness is in
`models/tt_dit/perf/`). The design doc is "Perf specs: tt-dit perf and accuracy harness".

```
perf_specs/
  machines.json                          # machine_spec by name
  <model>/<case>/<machine>/
    test_config.json                     # a ReferenceFreeModelPerfSpec
    vs_<name>/reference_config.json      # optional: the reference side
    vs_<name>/reference_perf_spec.json   # its comparison bounds
```

## Running

From the repo root:

```bash
# reference-free
python -m models.tt_dit.tools.model_perf --test_config models/tt_dit/perf_specs/wan2_2/t2v_720p/wh-galaxy-4x8/test_config.json

# against a reference (read from the cache; add --rerun_reference the first time)
D=models/tt_dit/perf_specs/wan2_2/t2v_720p_dbcache/bh-galaxy-4x8
python -m models.tt_dit.tools.model_perf --test_config $D/test_config.json \
    --reference_config $D/vs_uncached/reference_config.json --reference_perf_spec $D/vs_uncached/reference_perf_spec.json

# every config for one model and machine, through pytest
pytest models/tt_dit/tests/test_model_perf.py -k "wan2_2 and wh-galaxy-4x8"
```

Every run writes `result.json` (default `runs/<test id>/<timestamp>/`): each metric's value, bounds
and status, the resolved accuracy mode, the machine, the commit (from `GITHUB_SHA`, so CI runs only)
and where the reference came from.
Exit code 0 is pass, 1 fail, 2 error.

`--generate_baseline` runs without gating and writes `proposed_perf_spec.json` (and
`proposed_reference_perf_spec.json`) next to `result.json`. Copy the proposal into the config by
hand, in the same PR as the change that moved the numbers; the tool never edits a config.

Reference outputs are cached in the golden cache directory, `$TT_DIT_TEST_GOLDEN_CACHE_DIR`, which the
tt-dit tests use too. The tests cache nothing when it is unset; the harness defaults it to
`~/.cache/tt_dit/golden`. Harness references live under `perf_references/`. The Wan2.2 block's torch
reference is a golden entry shared with `test_wan_transformer_block`, keyed by its shape and seed, not
the mesh.

The harness opens the config's mesh itself, from the CLI and from pytest alike, and closes it before
computing metrics.

## VBench and CLIP

`quality.vbench.*` and `quality.clip` are scored by `models/tt_dit/vbench_tt` (see its README) from
the clips written as MP4. On a Blackhole machine they run on the device; elsewhere VBench's own CPU
models run. `VBENCH_SCORER=cpu|tt` overrides the choice. The device scorer opens a mesh of its own,
which needs L1_SMALL, so it cannot share the model's mesh:

- Single host: the harness closes the model's mesh, then scores in the same process.
- Multi-host (e.g. `bh-quad-4x32`), or when the caller passes its own mesh: the run writes the clips and
  `pending_scores.json`, and its verdict is `pending` (exit code 0). Finish the run on the first host,
  once every rank has exited:

  ```bash
  python -m models.tt_dit.tools.model_perf --score_run runs/<test id>/<timestamp>
  ```

  This scores the clips, checks their bounds and rewrites `result.json` with the final verdict and exit
  code. In CI the step follows the `tt-run` command, as `vbench_bundle evaluate` does for the Wan2.2
  tests.

## Trade-offs

`models/tt_dit/tools/perf_tradeoff.py` compares the configurations of a model: one row per config
(model, component, accuracy mode and its settings, machine, input and output), the reference-free
metrics as one column group and each reference's comparison metrics as another, headed by what they
are compared against. Values are the specs' `baseline` fields; pass a run's `result.json` (or its
output directory) to use measured values instead.

```bash
python -m models.tt_dit.tools.perf_tradeoff table --machine bh-qb-2x2                # markdown to stdout
python -m models.tt_dit.tools.perf_tradeoff plot --machine bh-qb-2x2 --out tradeoff.png
python -m models.tt_dit.tools.perf_tradeoff report models/tt_dit/perf_specs runs/<id>/<timestamp> --out report.html
```

Plots put speed (`time.total_s`, else `time.speedup`) against each quality metric, one per (model,
component, machine, case), with time increasing to the right. Frontier points are drawn filled:
the configurations that no other is both faster than and better than. `--speed` and `--quality`
pick the axes. A reference plots at its identity values (pcc 1, speedup 1).

Tables and plots show the `nocache` accuracy mode (the model's defaults, i.e. main) as "baseline
main"; `--label MODE=TEXT` renames any mode for display. Spec ids and the reference cache keep the
spec's own `name`.

## Config fields

| Field | Meaning |
|---|---|
| `model_name` | Model family, e.g. `wan2.2`. |
| `model_component` | `{"name": "pipeline"}`, `{"name": "transformer_block"}`, ...; `overrides` are rejected until a model exposes them. |
| `accuracy_mode` | A dict of the model's precision and speed settings, spelled out; `{}` is the model's defaults. An optional `name` labels it in ids. Each runner lists the keys it accepts. |
| `machine_spec` | A name from `machines.json` (or an inline object). A Tenstorrent arch runs the tt model, any other arch the torch model. |
| `input_spec` | The model's inputs plus `case`. `{"file": path}` values are read from a file. Wan2.2 takes `prompt`, or `prompts` (a list of `{"text", "id", "vbench", "text_targets"}`, inline or a JSON file such as `wan2_2/prompts/*.json`) for one clip per prompt and seed. |
| `output_spec` | `kind`, `metrics` (patterns such as `sanity.*`, `quality.vbench.*`), `timing` (`warmup_runs`, `timed_runs`), `save`. |
| `perf_spec` | Metric name -> `{"low", "high", "baseline", "gate": "hard" or "report", "unit", "note"}`. |

`note` is allowed at the top level and on any bound.

## Metrics

- `time.<section>_s` for every pipeline section, `time.total_s` for the whole call; always collected.
- `sanity.shape_ok`, `sanity.std`, `sanity.mean_frame_delta`, `sanity.first_frame_pcc` (i2v),
  `sanity.frozen_fraction`, `sanity.blank_fraction`, `sanity.seed_similarity` (near 1: every seed gave
  the same video).
- `quality.clip`, `quality.vbench.<dimension>`, `quality.colorfulness`, `quality.lab_b`. The VBench
  dimensions are subject_consistency, background_consistency, motion_smoothness, dynamic_degree,
  imaging_quality, temporal_flickering, aesthetic_quality (LAION aesthetic predictor) and
  overall_consistency (ViCLIP video-text alignment with the prompt), plus VBench's prompt-adherence
  dimensions object_class, multiple_objects, color, spatial_relationship and human_action, which score
  only clips whose `prompts` entry carries the VBench prompt (each is the mean over its own prompts'
  clips). `quality.vbench.*` means the dimensions bounded in `perf_spec`, else all of them;
  `quality.*` does not include VBench. Each clip's scores are in `result.json`'s
  `info.per_clip_scores`.
- `artifact.flicker`, `artifact.sharpness`, `artifact.spatial_seam`, `artifact.temporal_seam`: cheap
  detectors for the ways lossy optimizations fail (see `perf/video_metrics.py`). Their levels depend
  on the content; read them against a reference through the `_ratio` metrics below.
- Comparison (reference-based only): `acc.pcc`, `acc.ccc`, `acc.rmse_rel` for tensors; for video
  `quality.psnr`, `quality.pcc`, `quality.lab_b_delta`, `quality.colorfulness_delta`, the drift metrics
  `quality.ssim`, `quality.temporal_drift` and `quality.lpips` (only when the reference perf_spec names
  it; `quality.dists` likewise, at ~15x LPIPS's cost), `_worst` (worst frame of any clip) for PSNR,
  SSIM and LPIPS, `artifact.<detector>_ratio` (test / reference, 1 is as the reference), and the
  paired embedding similarities `quality.viclip_cos` (ViCLIP clip embedding) and `quality.clip_cos`
  (CLIP ViT-L/14, frame by frame), with `_worst`, cosine with the reference clip, 1 identical (only when
  the reference perf_spec names them; the scorer computes them, so they use its device);
  `time.speedup` and `time.speedup_<section>` when both sides ran on the same machine.

Every evaluation step is timed: `result.json` has `eval_timings_s` (seconds per metric, plus `total`).
On Wan2.2 480p (4 clips of 81 frames) the host metrics take ~18 s, 10 s of it LPIPS; on the QuietBox
2x2 the device scorer adds ~11 s for temporal_flickering, aesthetic_quality and overall_consistency,
most of it the first call's kernel compile.

To add newly defined metrics to runs already made, from their saved clips (only VBench and CLIP
metrics need the scorer's device):

```bash
python -m models.tt_dit.tools.model_perf --rescore_run <output_dir>   # [--overwrite]
```

It adds only metrics the run lacks unless `--overwrite`: the run measured on raw frames, the saved
clips are MP4, so recomputed values move slightly.

## Adding a model

Write `models/tt_dit/perf/runners/<model>.py` with a `Runner` subclass per component, registered with
`@register("<model_name>", "<component>")`, and add the module to `MODEL_MODULES` in
`models/tt_dit/perf/runner.py`. `runners/wan2_2.py` is the worked example.
