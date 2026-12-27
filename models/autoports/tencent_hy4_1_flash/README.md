# Hy4.1-flash on a QB2 (four Blackhole chips)

Start and stop the server: `serve/launch_server.sh`, `serve/stop_server.sh` (serve/NOTES.md). Results: REPORT.md. Design: DESIGN.md, DECODE16.md, PREFILL.md, SPECULATIVE.md.
Below, `<work>` is `/home/ttuser/bringup-hy41-opus56/work` (for the server and the images another folder with `HY41_WORK`; a constant in `ref/gptq.py`). Commands run in the checkout's `python_env`.

## Weights
The devices read one image file per layer (`tt/weights/image.py`, layout in `tt/weights/layout.py`), made from the original weights in the Hugging Face cache: bf16 or bfp8, the 512 routed
experts of layers 1 to 41 as bfp4. For the experts there are two sets of 4-bit values, same format, size and speed:

| `HY41_EXPERTS` | Values | Needs |
|---|---|---|
| not set, or `gptq2` (**default** since 2026-12-27) | fitted: rounding errors are balanced over the inputs (`ref/gptq.py`), KL to fp32 a third lower | `<work>/gptq/gptq2/layer_01..41.codes`, 84 GB |
| `plain` | the original weights rounded | the original weights only |

The start prints which images it opened: `weights: experts gptq2 (HY41_EXPERTS=not set), 43 images opened in ...`. Images that are missing are built then. If the fitted values are missing
too, the start stops before anything is loaded and says so; it never takes the plain ones instead.

**Build the images** (host only, no boards; 92 GB in `<work>/weights/`, 10 to 60 s per layer, depending on what else runs):

    python -m models.autoports.tencent_hy4_1_flash.tt.weights.image $(seq 0 42)
    PYTHONPATH=$PWD python models/autoports/tencent_hy4_1_flash/tests/test_image.py 0 1 20 41

**Get the fitted values.** Those in use lie in `<work>/gptq/gptq2` (41 files, options in `recipe.json`). They are not in the repository: copy the folder to keep them. To fit again from the original
weights, in `ref/`:

    HY41_EXPERTS=plain ../serve/launch_server.sh                                  # the model writes its own calibration text
    python calib_prompts.py check
    python calib_prompts.py serve --port 8000 --out <work>/calib_gen
    python calib_prompts.py more  --port 8000 --out <work>/calib_gen
    python calib_prompts.py finish --out <work>/calib_gen --tokens 250000
    ../serve/stop_server.sh
    export HY_CALIB=<work>/calib_gen HY_RECIPE=gptq2 HY_OPT='{"n0": 1500, "other": 1.0, "cap": 4000, "cap_from": 10}'
    python gptq.py calib --threads 6                                              # fp32 pass over the text, layer by layer
    python gptq.py run $(seq 1 41) --threads 6                                    # may run beside calib, it waits for each layer
    python gptq.py table                                                          # the decoder of the images against the fit's own

- Time: calibration text about 625,000 tokens from the server; the last two steps took 8 h on the clock on a busy host, CPUs only, no boards.
- Disk: 50 GB for the calibration, 84 GB for the values.
- The result is not the same bit for bit: the calibration replies are sampled. In the present fit layers 12 to 41 also used only 133,000 of the 254,000 tokens (`last_layer` in
  `<work>/calib_gen/sources.json`). A new fit has to pass the bounds of REPORT.md section 4 again.
- No text of an eval may be used (`check` looks for it). Details and measurements: ref/README.md, "The fit on generated text".
