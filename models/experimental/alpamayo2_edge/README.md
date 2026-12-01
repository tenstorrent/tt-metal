# Alpamayo 2 Edge

## Platforms:
    Blackhole (P100)

## Introduction
Functional bring-up of NVIDIA [Alpamayo 2 Edge](https://huggingface.co/nvidia/Alpamayo2-Edge) on one
Blackhole P100. The model takes 22 frames from six cameras, a navigation instruction and the ego
history. It writes a short chain-of-causation (CoT) text and predicts 64 future waypoints (6.4 s).

On the device:

- The SigLIP2 vision tower (27 blocks) and patch-merger projector, composed from tt_dit vision modules.
- The 28-layer Cosmos3 Edge LM: prefill and token-by-token CoT decode with a KV cache.
- The 28-layer action expert, which attends over the LM cache, and the action in/out projections.

On the host: input preparation, token sampling, the Fourier features and the Euler update of the
10-step flow, and the conversion of actions to a trajectory.

## Prerequisites

- Cloned [tt-metal repository](https://github.com/tenstorrent/tt-metal) for source code
- Installed: [TT-Metalium™ / TT-NN™](https://github.com/tenstorrent/tt-metal/blob/main/INSTALLING.md)
- Download the weights (OpenMDW-1.1 license, about 5 GB):

  ```bash
  export HF_HOME=/path/to/hf_data
  python -c 'from huggingface_hub import snapshot_download; snapshot_download("nvidia/Alpamayo2-Edge", revision="b92b6aa326bd3e2235db28f248ad5a30b5890e64")'
  ```

  Every entry point resolves the checkpoint at that revision (`common/config.py` `MODEL_REVISION`),
  the snapshot every number in this README was measured on. `ALPAMAYO_REVISION=<commit or branch>`
  selects another one; with `HF_HUB_OFFLINE=1` it must already be in the cache. After the download, set
  `HF_HUB_OFFLINE=1` to skip the network check.

## Demo

A smoke run needs no images: `--synthetic` feeds the tests' input from the official capture (see
[The official capture](#the-official-capture)), 22 seeded uniform-noise frames, a straight 10 m/s history and
"Continue straight.".

```bash
cd $TT_METAL_HOME
ALPAMAYO_CAPTURE=/path/to/official-capture-20261201 HF_HOME=/path/to/hf_data HF_HUB_OFFLINE=1 \
    python models/experimental/alpamayo2_edge/demo/demo.py --synthetic --seed 0
```

Your own input runs in two steps. The official package prepares it (prompt, image patches, history tokens, M-RoPE
positions) in the capture's Python 3.12 environment, which tt-metal's does not take; the demo then runs the prepared
file on the device. Put 22 RGB frames of one size in a directory, named `cam{id}_{t_ms}.png`. `t_ms` is the capture
time in milliseconds; only the times relative to the latest frame enter the prompt. The preparation checks the
per-camera counts before it loads any image and warns about files it skips. Use images you are allowed to use. No
images ship with this package.

| Camera id | Position (official `chat_template.CAMERA_DISPLAY_NAMES`) | Frames |
|---|---|---|
| 0 | front left | 3 |
| 1 | front | 5 |
| 2 | front right | 3 |
| 3 | rear left | 3 |
| 5 | rear right | 3 |
| 6 | front telephoto | 5 |

```bash
cd $TT_METAL_HOME
HF_HOME=/path/to/hf_data HF_HUB_OFFLINE=1 $VENV_DIR/alpamayo-official/bin/python \
    -m models.experimental.alpamayo2_edge.validation.prepare_inputs \
    --frames /path/to/frames --nav "Continue straight." --out inputs.pt
HF_HOME=/path/to/hf_data HF_HUB_OFFLINE=1 python models/experimental/alpamayo2_edge/demo/demo.py \
    --inputs inputs.pt --seed 0
```

The ego history defaults to driving straight at `--speed` (10 m/s); for a real history, pass
`--ego-history history.npz` with `xyz` [20, 3] and `rot` [20, 3, 3] to the preparation. The demo prints the CoT and
the 64 xyz waypoints. They are in meters, in the ego frame at the latest frame, 0.1 s apart.

On 22 uniform-noise frames, with `--seed 0` and "Continue straight.", the demo prints the CoT
`<NOMINAL>\n<|traj_future_start|>`. That is the same CoT the official model samples on the same input. The
predicted path runs nearly straight for 62.6 m.

## Performance

The demo's synthetic smoke run (`--synthetic --seed 0`, full depth, P100), after one untimed warmup run: the
whole `infer` (vision, prefill, the 6-token CoT, the 10-step flow and the trajectory) takes 1666 ms on average
over 3 runs (p50 1664 ms, 0.60 FPS).

Not optimized yet. With a long CoT the decode dominates. Full depth, warm, one sample, teacher-forced 128-token
CoT, on an idle host: vision 0.43 s, CoT 7.16 s, flow 0.66 s, 8.3 s in total. Decode runs untraced, at about 55 ms
per step including the logits readback and host sampling.

## Testing

- Use the following commands to run the device tests, one end-to-end test per invocation, which keeps each
  run at 2-5 minutes at full depth:

```sh
export ALPAMAYO_CAPTURE=/path/to/official-capture-20261201
HF_HOME=/path/to/hf_data HF_HUB_OFFLINE=1 pytest -s models/experimental/alpamayo2_edge/tests/pcc/
HF_HOME=/path/to/hf_data HF_HUB_OFFLINE=1 pytest -s \
    "models/experimental/alpamayo2_edge/tests/e2e/test_e2e.py::test_e2e_teacher_forced"
```
- Every device test compares against a capture of the official NVlabs model (fp32, SDPA, on the host) with a PCC
  floor of 0.99; the action-path gates also require a concordance correlation (CCC) of 0.99, and the trajectory
  gate is a position error (see [Measured accuracy](#measured-accuracy)).
- `pcc/test_vision.py`: vision block 0, the projector, and the tower at 16:9 and 4:3.
- `pcc/test_text.py`: the LM's ReLU² FFN, layer 0, prefill logits and K/V, cache sizing and the lm_head dtype.
- `pcc/test_decode.py`: a 128-step teacher-forced decode.
- `pcc/test_expert.py`: expert layer 0 and the 28-layer stack over the official prefix cache.
- `pcc/test_action.py`: the in-proj, the velocity at each of the 10 official steps' inputs, and the 10-step flow.
- `e2e/test_e2e.py`: the full pipeline: teacher-forced, free-running and two samples.
- Host only: `test_official_ports.py` (the host code ported from the official package, against the capture: CoT
  sampling, the in-proj's Fourier features, the Euler integrator, the expert's positions, the action decoder);
  `test_config.py`, `test_inputs.py`, `test_samples.py` and `test_forced_cot.py` (config, the prepared inputs and
  their file, the input preparation's frame reader, forced CoT); `test_generate_host.py` (CoT loop stop logic, cache
  sizing and host sampling); `test_random_checkpoint.py` (the random-weight checkpoint).

The teacher-forced tests force the same 128-token CoT (`validation/forced_cot.py`: 127 tokens of driving text and
the anchor) and the same flow noise through the TT path and the official model. The input is
the 16:9 synthetic sample (`validation/samples.py` `synthetic_sample`, seed `cases.SAMPLE_SEED`): 22 uniform-noise
frames and a straight 10 m/s history, with S = 3256 prompt tokens and a
3384-row prefix for the expert.

#### The official capture

The goldens are the official model's outputs, captured once in a separate Python 3.12 environment: the official
package declares Python 3.12, numpy 2 and torch 2.8, which tt-metal's environment does not take, so it never
enters it. `validation/capture_official.py` runs the official `inference.predict` with the CoT teacher-forced on
two samples, and the official modules on seeded inputs for the single-block tests, for the checkpoint and the
random weights, at full depth and at one layer; on the checkpoint at full depth it also runs one free-running
sample, and on every variant it checks the flow-sensitivity claim. It writes `.pt` files and a `manifest.json` with
every file's
SHA256; `validation/cases.py` pins the manifest's SHA256, and each file is checked before the tests or the demo's
`--synthetic` run read it. The capture takes about 35 minutes of CPU time.

```sh
uv venv --python 3.12 $VENV_DIR/alpamayo-official
uv pip install --python $VENV_DIR/alpamayo-official/bin/python \
    -r models/experimental/alpamayo2_edge/requirements-capture.txt
HF_HOME=/path/to/hf_data HF_HUB_OFFLINE=1 $VENV_DIR/alpamayo-official/bin/python \
    -m models.experimental.alpamayo2_edge.validation.capture_official --out /path/to/official-capture-20261201
```

The capture is a maintainer-provisioned asset, by default at
`/mnt/MLPerf/tt_dnn-models/nvidia/Alpamayo2-Edge/official-capture-20261201` (`validation/cases.py`);
`ALPAMAYO_CAPTURE` points elsewhere. Without it the tests that need it skip; with
`ALPAMAYO_REQUIRE_DEVICE_TESTS=1`, as in CI, they fail. A capture other than the pinned one always fails.

Every weight-dependent test under `tests/pcc/` runs twice: on the checkpoint and on seeded random weights of the
same names and shapes (`common/weights.py` `make_random_checkpoint`); `-k checkpoint` or `-k random` selects
one. Random weights put the activations in a different distribution than the trained ones, so a numerics problem
the trained weights happen to hide shows up in one of the two. The random checkpoint holds only an index;
`load_weights` draws each tensor from a generator seeded by the seed and the tensor name, so nothing large is
written. The 10-step flow test skips on random weights: their flow is chaotic. The capture checks it on the
official model alone: 0.4 % of seeded noise on each step's velocity moves the 10-step actions to PCC 0.989 on
random weights and 0.99997 on the checkpoint. The per-step velocity test covers the flow on random weights
instead. The end-to-end tests use the checkpoint only: their trajectory gate needs the trained flow, and sampling
from random weights picks the CoT anchor with a chance of about one in the vocabulary size per step.

### Reduced layer count

`ALPAMAYO_NUM_LAYERS=N` builds the vision tower, the LM and the expert with N layers each. The LM and
the expert always have the same depth. Use it for fast iteration. Results are only claimed at full
depth (27/28/28). The CoT at reduced depth is meaningless text, so the tests that pin a full-depth
result skip themselves. The capture holds N = 1; other depths skip the tests that need it.

### Measured accuracy

Full depth, PCC against the official model's fp32 capture. Besides PCC ≥ 0.99 on every block and end-to-end stage, the
action-path gates require a concordance correlation (CCC) ≥ 0.99, which catches the offset and scale errors PCC
cannot see; the trajectory gate is the position error below.

| Block | Test | PCC |
|---|---|---|
| Vision block 0 | random input, two windows | 99.9984 % |
| Projector | random input | 99.9987 % |
| Vision tower + projector, 16:9 cameras | the 16:9 synthetic sample, 11568 patches | 99.9152 % |
| Vision tower + projector, 4:3 cameras | 11904 patches | 99.8806 % |
| LM ReLU² FFN / layer 0 (S = 3256) | | 99.9989 % / 99.9997 % |
| LM prefill, last-token logits | official vision embeddings | 99.9770 % (argmax equal) |
| LM prefill K/V, layers 0 and 27 | | ≥ 99.9866 % |
| Teacher-forced decode logits, 128 steps | official vision embeddings | min 99.7587 %, mean 99.9489 % |
| Expert layer 0 / layer-0 update alone | official prefix cache | 99.9997 % / 99.8095 % |
| Expert, 28 layers | official prefix cache | 99.8916 % |
| Action in-proj / velocity at each of the 10 steps | official prefix cache | 99.9996 % / ≥ 99.9986 % |
| Actions after 10 Euler steps | official prefix cache | 99.9840 % (xyz error ≤ 5.13 cm) |
| **End to end**, vision embeddings | TT path throughout | 99.9152 % |
| End to end, prefill last-token logits | | 99.9705 % |
| End to end, decode logits, 128 steps | | min 99.7599 %, mean 99.9485 % |
| End to end, actions | | 99.9646 % |
| **End to end, xyz** | | 99.999977 % |
| Two samples (B = 2), xyz per sample | own noise per sample | 99.999976 % / 99.999998 % |

Forward motion dominates the xyz PCC, so it barely separates trajectories; the position error
below is the meaningful trajectory metric.

**Vision:** the tower stays at or above 0.99 at both camera aspect ratios: 99.915 % at 16:9 and
99.881 % at 4:3.

**Random weights** (seed 0, same inputs and thresholds):

| Block | PCC |
|---|---|
| Vision block 0 / projector | 99.9985 % / 99.9983 % |
| Vision tower + projector, 16:9 / 4:3 | 99.9864 % / 99.9864 % |
| LM ReLU² FFN / layer 0 | 99.9919 % / 99.9933 % |
| LM prefill, last-token logits / K/V, layers 0 and 27 | 99.9429 % / ≥ 99.9427 % |
| Teacher-forced decode logits, 128 steps | min 99.9368 %, mean 99.9420 % |
| Expert layer 0 / 28 layers | 99.9958 % / 99.9770 % |
| Action in-proj / velocity at each of the 10 steps | 99.9985 % / ≥ 99.9305 % |

On random weights the vision tower, the decode's worst step and the expert stack track the official model
more closely than on the trained ones; the prefill logits, LM layer 0 and the velocity less closely.

**Trajectory position error.** The max Euclidean error over the 64 waypoints, against the official model
with the same CoT and noise, always occurs at the last waypoint:

| Run | Max error |
|---|---|
| End to end, B = 1 | 5.63 cm |
| End to end, B = 2, samples 0 / 1 | 5.77 cm / 1.62 cm |
| Expert + flow only, over the official prefix | 5.13 cm |

The end-to-end tests assert a max error below **0.12 m**: about twice the 5.77 cm worst error in the table, rounded
up.

**Decode quality and the lm_head dtype.** These numbers were measured on the 128-step teacher-forced run, end
to end, with the head built in each dtype. KL is KL(softmax(official / 0.6) ‖ softmax(tt / 0.6)), averaged over the steps. CoT time is warm
and untraced: prefill plus 128 decode steps, measured on an idle host (the decode loop is host-bound).

| lm_head weights | argmax agreement | decode logits PCC min / mean | KL mean / max (nats) | CoT time |
|---|---|---|---|---|
| bf8 (default) | 95.3 % (6 of 128 steps differ) | 99.7599 % / 99.9485 % | 3.07e-3 / 3.26e-2 | 7.16 s |
| bf16 | 94.5 % (7 of 128 steps differ) | 99.9827 % / 99.9931 % | 2.30e-3 / 2.45e-2 | 7.17 s, +0.26 GB DRAM |

The logits come back from the device in bf16, and at these logit magnitudes a bf16 step is 0.03 to 0.06.

- With the bf16 head, every step that differs is a near-tie in the official model: its top-1 and top-2
  logits are 0.001 to 0.05 apart. Five of the seven are exact ties in the bf16 logits, which the argmax
  tie-break settles against the official choice; at the other two the TT logit of the official token is
  0.06 below the TT argmax.
- With the bf8 head, two differences are exact ties and four are real wrong picks, the TT logit of the
  official token 0.03 to 0.13 below the TT argmax. One of them, step 115, is not a near-tie: the official
  top-1 and top-2 are 0.27 apart.

The bf16 head removes the one wrong pick that is not a near-tie at no measurable CoT time, for 0.26 GB of DRAM, but
its argmax agreement is no higher, so bf8 stays the default.
Free-running CoTs can drift from the official ones at near-tie steps, and sampling at temperature 0.6 makes the
CoT stochastic anyway. Reading the logits back in fp32, or taking the argmax on the device, is the next lever to
measure.

## Project Structure

```
models/experimental/alpamayo2_edge/
├── common/                     # Checkpoint config and weights, the prepared-inputs file format; host code ported
│                               # from the official package: the vision sequence layout, CoT sampling and the action
│                               # path's host math
├── demo/                       # demo.py: camera frames or a synthetic smoke input -> CoT and 64 waypoints
├── tests/                      # Host tests, and the replay of the official capture
│   ├── e2e/                    # The full pipeline against the official capture
│   └── pcc/                    # Per block: vision, LM prefill and decode, expert, action
├── tt/                         # TTNN implementation; model_config.py holds the weight dtypes and fidelities. Each
│                               # block's from_checkpoint reads its checkpoint prefixes at the config's depth and
│                               # maps them to its keys with a static convert_state
├── validation/                 # The official capture and the demo's input preparation, which run in the capture
│                               # environment; the official model's loading and input preparation (official.py),
│                               # the synthetic sample and frame reader (samples.py), the forced CoT (forced_cot.py),
│                               # and what the capture holds (cases.py, manifest.py), shared with the tests
└── requirements-capture.txt    # The capture's Python 3.12 environment: the official package and its stack
```

## Model Structure

The official model (`validation/official.py` `load_official`, full depth), as `print(model)` shows it through
[tt-shield's torch-inspect](https://github.com/tenstorrent/tt-shield/tree/main/torch-inspect), the repeated layers
folded.

```
Alpamayo2Edge(
  (vlm): Cosmos3EdgeForConditionalGeneration(
    (model): Cosmos3EdgeModel(
      (visual): Cosmos3EdgeVisionModel(
        (embeddings): Cosmos3EdgeVisionEmbeddings(
          (patch_embedding): Linear(in_features=768, out_features=1152, bias=True)
          (position_embedding): Embedding(256, 1152)
        )
        (encoder): Cosmos3EdgeEncoder(
          (layers): ModuleList(
            (0-26): 27 x Cosmos3EdgeVisionEncoderLayer(
              (layer_norm1): LayerNorm((1152,), eps=1e-06, elementwise_affine=True)
              (self_attn): Cosmos3EdgeVisionAttention(
                (k_proj): Linear(in_features=1152, out_features=1152, bias=True)
                (v_proj): Linear(in_features=1152, out_features=1152, bias=True)
                (q_proj): Linear(in_features=1152, out_features=1152, bias=True)
                (out_proj): Linear(in_features=1152, out_features=1152, bias=True)
              )
              (layer_norm2): LayerNorm((1152,), eps=1e-06, elementwise_affine=True)
              (mlp): Cosmos3EdgeMLP(
                (activation_fn): GELUTanh()
                (fc1): Linear(in_features=1152, out_features=4304, bias=True)
                (fc2): Linear(in_features=4304, out_features=1152, bias=True)
              )
            )
          )
        )
        (post_layernorm): LayerNorm((1152,), eps=1e-06, elementwise_affine=True)
      )
      (projector): Cosmos3EdgePatchMerger(
        (norm): LayerNorm((1152,), eps=1e-06, elementwise_affine=True)
        (linear_fc1): Linear(in_features=4608, out_features=11520, bias=True)
        (act_fn): GELU(approximate='none')
        (linear_fc2): Linear(in_features=11520, out_features=2048, bias=True)
      )
      (language_model): Cosmos3EdgeTextModel(
        (embed_tokens): Embedding(135168, 2048, padding_idx=0)
        (layers): ModuleList(
          (0-27): 28 x Cosmos3EdgeTextDecoderLayer(
            (self_attn): Cosmos3EdgeTextAttention(
              (q_proj): Linear(in_features=2048, out_features=2048, bias=False)
              (k_proj): Linear(in_features=2048, out_features=1024, bias=False)
              (v_proj): Linear(in_features=2048, out_features=1024, bias=False)
              (o_proj): Linear(in_features=2048, out_features=2048, bias=False)
            )
            (mlp): Cosmos3EdgeTextMLP(
              (activation_fn): ReLUSquaredActivation()
              (fc1): Linear(in_features=2048, out_features=9216, bias=False)
              (fc2): Linear(in_features=9216, out_features=2048, bias=False)
            )
            (input_layernorm): Cosmos3EdgeTextRMSNorm((2048,), eps=1e-05)
            (post_attention_layernorm): Cosmos3EdgeTextRMSNorm((2048,), eps=1e-05)
          )
        )
        (norm): Cosmos3EdgeTextRMSNorm((2048,), eps=1e-05)
        (rotary_emb): Cosmos3EdgeTextRotaryEmbedding()
      )
    )
    (lm_head): Linear(in_features=2048, out_features=135168, bias=False)
  )
  (expert): ExpertModel(
    (expert): Cosmos3EdgeTextModel(
      (layers): ModuleList(
        (0-27): 28 x Cosmos3EdgeTextDecoderLayer(
          (self_attn): Cosmos3EdgeTextAttention(
            (q_proj): Linear(in_features=512, out_features=2048, bias=False)
            (k_proj): Linear(in_features=512, out_features=1024, bias=False)
            (v_proj): Linear(in_features=512, out_features=1024, bias=False)
            (o_proj): Linear(in_features=2048, out_features=512, bias=False)
          )
          (mlp): Cosmos3EdgeTextMLP(
            (activation_fn): ReLUSquaredActivation()
            (fc1): Linear(in_features=512, out_features=3840, bias=False)
            (fc2): Linear(in_features=3840, out_features=512, bias=False)
          )
          (input_layernorm): Cosmos3EdgeTextRMSNorm((512,), eps=1e-05)
          (post_attention_layernorm): Cosmos3EdgeTextRMSNorm((512,), eps=1e-05)
        )
      )
      (norm): Cosmos3EdgeTextRMSNorm((512,), eps=1e-05)
      (rotary_emb): Cosmos3EdgeTextRotaryEmbedding()
    )
    (action_space): UnicycleAccelCurvatureCourseActionSpace()
    (diffusion): FlowMatching()
    (action_in_proj): PerWaypointActionInProjV2(
      (sinus): ModuleList(
        (0-1): 2 x FourierEncoderV2()
      )
      (timestep_fourier_encoder): FourierEncoderV2()
      (encoder): MLPEncoder(
        (trunk): Sequential(
          (0): Linear(in_features=60, out_features=512, bias=True)
          (1): SiLU()
          (2): RMSNorm()
          (3): Linear(in_features=512, out_features=512, bias=True)
          (4): SiLU()
          (5): RMSNorm()
          (6): Linear(in_features=512, out_features=512, bias=True)
        )
      )
      (norm): LayerNorm((512,), eps=1e-05, elementwise_affine=True)
    )
    (action_out_proj): Linear(in_features=512, out_features=2, bias=True)
  )
)
```

## Details
- Entry point for the model is `Alpamayo2EdgeTT` in `models/experimental/alpamayo2_edge/tt/model.py`;
  `Alpamayo2EdgeTT.from_pretrained` loads the checkpoint and `infer` runs one prompt.
- Batch size: 1 per prompt; `infer(num_samples=N)` samples N trajectories of one prompt.
- Input: 22 frames from six cameras, a navigation instruction and 20 ego poses 0.1 s apart.
- Output: a chain-of-causation text and 64 xyz waypoints 0.1 s apart (6.4 s), in the ego frame at the latest frame.

The model's configuration, as `common/config.py` reads it from the checkpoint's `config.json` at the pinned
revision:

| Part | Configuration |
|---|---|
| Vision tower (SigLIP2) | 27 layers, hidden 1152, 16 heads, MLP 4304 (`gelu_pytorch_tanh`), patch 16, 2x2 patch merge, 16x16 position grid, LayerNorm eps 1e-6 |
| Projector (patch merger) | 4 merged patches (4608) → 11520 → 2048 |
| Language model (Cosmos3 Edge) | 28 layers, hidden 2048, 16 query / 8 KV heads of 128, ReLU² MLP 9216, vocabulary 135168, RMSNorm eps 1e-5, M-RoPE θ 1e8 with sections (24, 20, 20) |
| Action expert | 28 layers, hidden 512, 16 query / 8 KV heads of 128, MLP 3840, non-causal over the LM cache, same RoPE as the LM |
| Action | 64 waypoints 0.1 s apart, 2 action channels (acceleration, curvature), 10 Euler flow steps, in-proj with 20 Fourier features per channel (max frequency 100) and a 512-wide trunk, no classifier-free guidance |

### Known limits

- **Batch:** B = 1 is tested end to end, plus a two-sample smoke test (cache repeat, two-row decode,
  two-row expert). The decode takes at most 32 rows (`nlp_create_qkv_heads_decode`), and below 8 or a multiple of
  8 (the core layout of tt_dit's decode attention). One prompt per call.
- **Host round trips:** one logits readback per decode step, and two transfers per flow step for the
  Fourier features and the velocity.
- **Decode is untraced.** No performance work has been done yet.
- **Inputs are synthetic only:** uniform-noise frames and a straight history. Driving quality (minADE)
  is not measured. Which permissively licensed driving dataset to use for it is still open.
- **Weights:** the vision tower linears are bf16 (the tt_dit `Linear` default), the projector's too
  (`PROJECTOR_WEIGHT_DTYPE`). The LM
  linears are bf8 (the tt_dit encoder default). The expert and the action projections are bf16.
  `tt/model_config.py` holds the choices the port can change.

### tt_dit internals this package relies on

The package reuses tt_dit by import and subclassing. These private members are the coupling points
to re-check when tt_dit changes:

- `Cache._k_cache`, `_v_cache`, `_device` and `_position` (`tt/text.py` `AlpamayoCache`: per-layer
  access, `repeat_to`, `from_kv`, `deallocate`).
- `TransformerEncoder._get_pos_embeds`, `_decode_step`, `_last_token_logits` and `_device`
  (`tt/text.py` `TtLanguageModel.prefill` and `decode_step`).
