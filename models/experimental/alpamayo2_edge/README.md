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

  Every entry point loads this revision (`common/config.py` `MODEL_REVISION`); all numbers in this README were
  measured on it. After the download, set `HF_HUB_OFFLINE=1`. To try another revision, set
  `ALPAMAYO_REVISION=<commit or branch>`.

## Demo

A smoke run needs no images: `--synthetic` runs the tests' input, 22 seeded uniform-noise frames, a straight 10 m/s
history and "Continue straight.", which it reads from the official capture (`ALPAMAYO_CAPTURE`, see
[Testing](#testing)).

```bash
cd $TT_METAL_HOME
ALPAMAYO_CAPTURE=/path/to/official-capture-20261201 HF_HOME=/path/to/hf_data HF_HUB_OFFLINE=1 \
    python models/experimental/alpamayo2_edge/demo/demo.py --synthetic --seed 0
```

Your own input runs in two steps:

1. **Prepare** the input with the official package, in a Python 3.12 environment with `requirements-capture.txt`
   installed. It writes the prompt, image patches, history tokens and M-RoPE positions to one file.
2. **Run** that file on the device with the demo.

Put 22 RGB frames of one size in a directory, named `cam{id}_{t_ms}.png`, where `t_ms` is the capture time in
milliseconds (only times relative to the latest frame matter). Use images you are allowed to use; none ship with
this package.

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

The ego history defaults to driving straight at 10 m/s (`--speed`). For a real history, pass
`--ego-history history.npz` with `xyz` [20, 3] and `rot` [20, 3, 3]. The demo prints the CoT and the 64 xyz
waypoints: meters, in the ego frame at the latest frame, 0.1 s apart.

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

### What you need

| | Where | Set with |
|---|---|---|
| Checkpoint | the Hugging Face cache, see [Prerequisites](#prerequisites) | `HF_HOME` |
| Official capture (the golden outputs, 1.7 GB) | `/mnt/MLPerf/tt_dnn-models/nvidia/Alpamayo2-Edge/official-capture-20261201` | `ALPAMAYO_CAPTURE` |

Without the capture, the tests that need it skip; set `ALPAMAYO_REQUIRE_DEVICE_TESTS=1` to make them fail instead.
A capture other than the pinned one always fails. If it is not provisioned on your machine,
[generate it](#the-official-capture).

### Running

Run the block tests together and the end-to-end tests one at a time; each run takes 2 to 5 minutes at full depth.

```sh
export HF_HOME=/path/to/hf_data HF_HUB_OFFLINE=1 ALPAMAYO_CAPTURE=/path/to/official-capture-20261201
pytest models/experimental/alpamayo2_edge/tests --ignore=models/experimental/alpamayo2_edge/tests/e2e
pytest "models/experimental/alpamayo2_edge/tests/e2e/test_e2e.py::test_e2e_teacher_forced"
```

### What is tested

Every device test compares the TT output with the official model's output on the same input. The gates are a PCC of
at least 0.99; the action path also needs a concordance correlation (CCC) of 0.99, and the trajectory a position
error below 0.12 m (see [Measured accuracy](#measured-accuracy)).

| File | Checks |
|---|---|
| `pcc/test_vision.py` | vision block 0, the projector, the tower at 16:9 and 4:3 |
| `pcc/test_text.py` | LM ReLU² FFN, layer 0, prefill logits and K/V; the KV cache's host load, repeat and size checks |
| `pcc/test_decode.py` | 128-step teacher-forced decode |
| `pcc/test_expert.py` | expert attention mask, layer 0, the 28-layer stack |
| `pcc/test_action.py` | action in-proj, the velocity at each of the 10 flow steps, the 10-step flow |
| `e2e/test_e2e.py` | the full pipeline: teacher-forced, free-running, two samples |
| `test_official_ports.py` | host code ported from the official package: CoT sampling, Fourier features, Euler steps, expert positions, the action decoder |
| `test_generate_host.py` | the CoT loop's stop logic, cache sizing and sampling, with a scripted LM |
| `test_config.py`, `test_inputs.py`, `test_samples.py`, `test_forced_cot.py`, `test_random_checkpoint.py` | config, the inputs file, the frame reader, the forced CoT, the random-weight checkpoint |

The teacher-forced tests force the same 128-token CoT (127 tokens of driving text, then the trajectory anchor) and
the same flow noise through both models, so the outputs differ only by the TT numerics. The input is a synthetic
16:9 sample: 22 uniform-noise frames and a straight 10 m/s history (3256 prompt tokens).

**Random weights.** Every weight-dependent test in `tests/pcc/` runs twice: on the checkpoint and on seeded random
weights of the same shapes (`-k checkpoint` or `-k random` picks one). A numerics problem the trained weights hide
shows up on the random ones. Two exceptions run on the checkpoint only: the 10-step flow, because the random flow is
chaotic (0.4 % noise per step already drops the official model's own actions below 0.99), and the end-to-end tests,
because random weights almost never sample the trajectory anchor.

### The official capture

The golden outputs come from the official NVlabs model, run once on the CPU in its own Python 3.12 environment
(`requirements-capture.txt`). `validation/capture_official.py` runs it on the test inputs, for the checkpoint and the random weights, at full
depth and at one layer, and writes the outputs with a `manifest.json` of their SHA256. `validation/cases.py` pins
that manifest, so the tests and the demo's `--synthetic` run only accept this exact capture.

Generating it takes about 35 minutes of CPU time:

```sh
uv venv --python 3.12 $VENV_DIR/alpamayo-official
# The torch CPU index lacks some dependencies' current versions, so uv has to look on every index.
uv pip install --python $VENV_DIR/alpamayo-official/bin/python --index-strategy unsafe-best-match \
    -r models/experimental/alpamayo2_edge/requirements-capture.txt
HF_HOME=/path/to/hf_data HF_HUB_OFFLINE=1 $VENV_DIR/alpamayo-official/bin/python \
    -m models.experimental.alpamayo2_edge.validation.capture_official --out /path/to/official-capture-20261201
```

### Reduced layer count

`ALPAMAYO_NUM_LAYERS=N` builds the vision tower, the LM and the expert with N layers each, for fast iteration. The
capture has golden outputs for N = 1. Results are only claimed at full depth (27/28/28); at reduced depth the tests
that pin a full-depth result skip.

### Measured accuracy

Full depth, PCC against the official model's fp32 outputs. CCC, the extra gate on the action path, also catches
offset and scale errors that PCC cannot see.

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

Forward motion dominates the xyz PCC, so it barely separates trajectories; the position error below is the
meaningful trajectory metric.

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

**Decode quality.** On the 128-step teacher-forced run, end to end (`test_e2e_teacher_forced` logs these). KL is
KL(softmax(official / 0.6) ‖ softmax(tt / 0.6)), averaged over the steps. CoT time is warm and untraced: prefill plus
128 decode steps, measured on an idle host (the decode loop is host-bound).

| argmax agreement | decode logits PCC min / mean | KL mean / max (nats) | CoT time |
|---|---|---|---|
| 95.3 % (6 of 128 steps differ) | 99.7599 % / 99.9485 % | 3.07e-3 / 3.26e-2 | 7.16 s |

The logits come back from the device in bf16, and at these logit magnitudes a bf16 step is 0.03 to 0.06. Two of the
differences are exact ties and four are real wrong picks, the TT logit of the official token 0.03 to 0.13 below the
TT argmax. One of them, step 115, is not a near-tie: the official top-1 and top-2 are 0.27 apart. Free-running CoTs
can drift from the official ones at near-tie steps, and sampling at temperature 0.6 makes the CoT stochastic anyway.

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
- **Weights:** bf16 in the vision tower, the projector, the expert and the action projections; bf8 in the LM
  (the tt_dit encoder default). `tt/model_config.py` holds the choices the port can change.

### tt_dit internals this package relies on

The package reuses tt_dit by import and subclassing. These private members and replaced submodules are the coupling
points to re-check when tt_dit changes:

- `Cache._k_cache`, `_v_cache`, `_device` and `_position` (`tt/text.py` `AlpamayoCache`: per-layer
  access, `repeat_to`, `from_kv`, `deallocate`).
- `TransformerEncoder._get_pos_embeds`, `_decode_step`, `_last_token_logits` and `_device`
  (`tt/text.py` `TtLanguageModel.prefill` and `decode_step`).
- `TransformerEncoder.layers[i].ff`, which `TtLanguageModel` replaces with the ReLU² feed-forward, and
  `Qwen3VlVisionPatchMerger.merged_size`, `linear_fc1` and `linear_fc2`, which `TtProjector` reads and replaces to
  widen fc1; both rely on the parent's `forward` calling those attributes and on parameters being allocated when
  loaded.
