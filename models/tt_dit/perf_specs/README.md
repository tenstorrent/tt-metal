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

# or in two steps: run each spec on its own, then compare the two saved runs (no device)
python -m models.tt_dit.tools.model_perf --test_config $D/vs_uncached/reference_config.json --output_dir runs/ref
python -m models.tt_dit.tools.model_perf --test_config $D/test_config.json --output_dir runs/test
python -m models.tt_dit.tools.model_perf --test_run runs/test --reference_run runs/ref \
    --reference_perf_spec $D/vs_uncached/reference_perf_spec.json      # writes runs/test/vs_ref/result.json

# every config for one model and machine, through pytest
pytest models/tt_dit/tests/test_model_perf.py -k "wan2_2 and wh-galaxy-4x8"
```

Every run writes `result.json` (default `runs/<test id>/<timestamp>/`): each metric's value, bounds
and status, the resolved accuracy mode, the machine, the commit (from `GITHUB_SHA`, so CI runs only)
and where the reference came from.
Exit code 0 is pass, 1 fail, 2 error.

`--generate_baseline` runs without gating and writes `proposed_perf_spec.json` next to `result.json`,
and with a reference a `proposed_reference/` folder: `reference_config.json` and a proposed
`reference_perf_spec.json`, the reference-based spec ready to copy to `vs_<name>/`. With
`--generate_baseline` the reference needs no `--reference_perf_spec` yet; the first run proposes one.
Copy the proposal into the config by hand, in the same PR as the change that moved the numbers; the
tool never edits a config.

A run directory also keeps the outputs and `meta.json`: for video and image the exact frames
(`output_<i>.mkv`, lossless FFV1) and an `output_<i>.mp4` to watch; for a tensor, `output.pt`. Comparison
metrics (PSNR, SSIM, LPIPS, ...) read the exact frames on both sides; quality metrics (VBench, CLIP) score
MP4s as the gate tests do. A reference cached before exact outputs (MP4 only) has to be rerun. Two runs
made separately can be compared later: `--test_run` with `--reference_run` (or
`--reference_config`, for the cached reference), or `harness.compare_results(reference_dir, test_dir,
reference_perf_spec)` from Python, with `harness.run(spec)` for each side. The comparison's verdict
covers its bounds only; each run's own `result.json` has its reference-free verdict. Outputs are
always saved for now, including a block's `output.pt` (hundreds of megabytes).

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

## Config fields

| Field | Meaning |
|---|---|
| `model_name` | Model family, e.g. `wan2.2`. |
| `model_component` | `{"name": "pipeline"}`, `{"name": "transformer_block"}`, ...; `overrides` are rejected until a model exposes them. |
| `accuracy_mode` | A dict of the model's precision and speed settings, spelled out; `{}` is the model's defaults. An optional `name` labels it in ids. Each runner lists the keys it accepts. |
| `machine_spec` | A name from `machines.json`. A Tenstorrent arch runs the tt model, any other arch the torch model. |
| `input_spec` | The model's inputs plus `case`. `{"file": path}` values are read from a file. |
| `output_spec` | `kind`, `metrics` (patterns such as `sanity.*`, `quality.vbench.*`), `timing` (`warmup_runs`, `timed_runs`). `save` is not read for now: outputs are always saved. |
| `perf_spec` | Metric name -> `{"low", "high", "baseline", "gate": "hard" or "report", "unit", "note"}`. |

`note` is allowed at the top level and on any bound.

## Metrics

- `time.<section>_s` for every pipeline section, `time.total_s` for the whole call; always collected.
- `sanity.shape_ok`, `sanity.std`, `sanity.mean_frame_delta`, `sanity.first_frame_pcc` (i2v).
- `quality.clip`, `quality.vbench.<dimension>`, `quality.colorfulness`, `quality.lab_b`.
  `quality.vbench.*` means the dimensions bounded in `perf_spec`, else all five; `quality.*` does not
  include VBench.
- Comparison (reference-based only): `acc.pcc`, `acc.ccc`, `acc.rmse_rel` for tensors;
  `quality.psnr`, `quality.pcc`, `quality.lab_b_delta`, `quality.colorfulness_delta` for video;
  `time.speedup` and `time.speedup_<section>` when both sides ran on the same machine.

## Adding a model

Write `models/tt_dit/perf/runners/<model>.py` with a `Runner` subclass per component, registered with
`@register("<model_name>", "<component>")`, and add the module to `MODEL_MODULES` in
`models/tt_dit/perf/runner.py`. `runners/wan2_2.py` is the worked example.
