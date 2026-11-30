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
10-step flow, and the conversion of actions to a trajectory. [`reference/host_ops.md`](reference/host_ops.md)
lists each host step with its call site and the reason it stays on the host.

## Prerequisites

- Cloned [tt-metal repository](https://github.com/tenstorrent/tt-metal) for source code
- Installed: [TT-Metalium™ / TT-NN™](https://github.com/tenstorrent/tt-metal/blob/main/INSTALLING.md)
- Installed: the model's Python requirements, transformers 5.17 for the checkpoint's Cosmos3 Edge VLM:

  ```bash
  pip install -r models/experimental/alpamayo2_edge/requirements.txt
  ```
- Download the weights (OpenMDW-1.1 license, about 5 GB):

  ```bash
  export HF_HOME=/path/to/hf_data
  python -c 'from huggingface_hub import snapshot_download; snapshot_download("nvidia/Alpamayo2-Edge", revision="b92b6aa326bd3e2235db28f248ad5a30b5890e64")'
  ```

  Every entry point resolves the checkpoint at that revision (`reference/config.py` `MODEL_REVISION`),
  the snapshot every number in this README was measured on. `ALPAMAYO_REVISION=<commit or branch>`
  selects another one; with `HF_HUB_OFFLINE=1` it must already be in the cache. After the download, set
  `HF_HUB_OFFLINE=1` to skip the network check.

## Demo

A smoke run needs no images: `--synthetic` feeds the tests' input, 22 seeded uniform-noise frames, a straight
10 m/s history and "Continue straight.".

```bash
cd $TT_METAL_HOME
HF_HOME=/path/to/hf_data HF_HUB_OFFLINE=1 python models/experimental/alpamayo2_edge/demo/demo.py --synthetic --seed 0
```

For your own input, put 22 RGB frames in a directory, named `cam{id}_{t_ms}.png`. `t_ms` is the capture time in
milliseconds; only the times relative to the latest frame enter the prompt. The demo checks the
per-camera counts before it loads any image and warns about files it skips. Use images you are
allowed to use. No images ship with this package.

| Camera id | Position (`reference/chat.py`) | Frames |
|---|---|---|
| 0 | front left | 3 |
| 1 | front | 5 |
| 2 | front right | 3 |
| 3 | rear left | 3 |
| 5 | rear right | 3 |
| 6 | front telephoto | 5 |

```bash
cd $TT_METAL_HOME
HF_HOME=/path/to/hf_data HF_HUB_OFFLINE=1 python models/experimental/alpamayo2_edge/demo/demo.py \
    --frames /path/to/frames --nav "Continue straight." --seed 0
```

The demo prints the CoT and the 64 xyz waypoints. They are in meters, in the ego frame at the
latest frame, 0.1 s apart. The ego history defaults to driving straight at `--speed` (10 m/s). For a
real history, pass `--ego-history history.npz` with `xyz` [20, 3] and `rot` [20, 3, 3].

On 22 uniform-noise frames, with `--seed 0` and "Continue straight.", the demo prints the CoT
`<NOMINAL>\n<|traj_future_start|>`. That is the same CoT the official stack samples on the same kind
of input. The predicted path runs nearly straight for 62.6 m.

## Performance

The demo's synthetic smoke run (`--synthetic --seed 0`, full depth, P100), after one untimed warmup run: the
whole `infer` (vision, prefill, the 6-token CoT, the 10-step flow and the trajectory) takes 1666 ms on average
over 3 runs (p50 1664 ms, 0.60 FPS).

Not optimized yet. With a long CoT the decode dominates. Full depth, warm, one sample, teacher-forced 128-token
CoT: vision 0.43 s, CoT 7.66 s, flow
0.66 s, 8.7 s in total. Decode runs untraced, at about 60 ms per step including the logits readback and host
sampling.

## Testing

- Use the following commands to run the device tests, one end-to-end test per invocation, which keeps each
  run at 2-5 minutes at full depth:

```sh
HF_HOME=/path/to/hf_data HF_HUB_OFFLINE=1 pytest -s models/experimental/alpamayo2_edge/tests/pcc/
HF_HOME=/path/to/hf_data HF_HUB_OFFLINE=1 pytest -s \
    "models/experimental/alpamayo2_edge/tests/e2e/test_e2e.py::test_e2e_teacher_forced"
```
- Every device test compares against the pure-torch reference in `reference/` with a PCC floor of 0.99; the
  action-path gates also require a concordance correlation (CCC) of 0.99, and the trajectory gate is a position
  error (see [Measured accuracy](#measured-accuracy)).
- `pcc/test_vision.py`: vision block 0, the projector, and the tower at 16:9 and 4:3.
- `pcc/test_text.py`: the LM's ReLU² FFN, layer 0, prefill logits and K/V, cache sizing and the lm_head dtype.
- `pcc/test_decode.py`: a 128-step teacher-forced decode.
- `pcc/test_expert.py`: expert layer 0 and the 28-layer stack over the reference prefix.
- `pcc/test_action.py`: the in-proj, the velocity at each of the 10 steps' reference inputs, the 10-step flow,
  and the reference flow's sensitivity (host only).
- `e2e/test_e2e.py`: the full pipeline: teacher-forced, free-running and two samples; the lm_head dtype
  measurement runs only with `ALPAMAYO_MEASURE=1`.
- Host only: `test_config.py`, `test_inputs.py` and `test_forced_cot.py` (config, input preparation, forced
  CoT); `test_reference_vision.py`, `test_reference_text.py` and `test_reference_model.py` (the reference
  against upstream code and fixtures; the action-space fixture is downloaded once into the golden cache, and
  its test skips without network); `test_generate_host.py` (CoT loop stop logic and host sampling);
  `test_random_checkpoint.py` (the random-weight checkpoint).

The teacher-forced tests force the same 128-token CoT (`reference/forced_cot.py`: 127 tokens of driving text and
the anchor) and the same flow noise through the TT path and the reference. The input is `synthetic_sample(0)`:
22 uniform-noise frames and a straight 10 m/s history, with S = 3256 prompt tokens and a 3384-row prefix for
the expert. `reference/README.md` shows that the reference matches the official transformers + NVlabs stack
(worst 1 − PCC 3.3e-12, xyz within 3.8e-6 m).

Every weight-dependent test under `tests/pcc/` runs twice: on the checkpoint and on seeded random weights of the
same names and shapes (`reference/weights.py` `make_random_checkpoint`); `-k checkpoint` or `-k random` selects
one. Random weights put the activations in a different distribution than the trained ones, so a numerics problem
the trained weights happen to hide shows up in one of the two. The random checkpoint holds only an index;
`load_weights` draws each tensor from a generator seeded by the seed and the tensor name, so nothing large is
written. The 10-step flow test skips on random weights: their flow is chaotic. `test_flow_sensitivity` shows it
on the reference alone: 0.4 % of seeded noise on each step's velocity moves the 10-step actions to PCC 0.988 on
random weights and 0.99995 on the checkpoint. The per-step velocity test covers the flow on random weights
instead. The end-to-end tests use the checkpoint only: their trajectory gate needs the trained flow, and sampling
from random weights picks the CoT anchor with a chance of about one in the vocabulary size per step.

The CPU reference goldens are cached on disk in `$ALPAMAYO_CACHE_DIR`, by default
`${XDG_CACHE_HOME:-~/.cache}/alpamayo2_edge`. Keep it private to your user. Entries are keyed on the inputs, the
checkpoint's `config.json` and weight index, the depths, the torch version, and the sources of `reference/*.py`
and of the test file that computes the golden. The first full-depth run of a golden takes a few minutes of CPU
time.

### Reduced layer count

`ALPAMAYO_NUM_LAYERS=N` builds the vision tower, the LM and the expert with N layers each. The LM and
the expert always have the same depth. Use it for fast iteration. Results are only claimed at full
depth (27/28/28). The CoT at reduced depth is meaningless text, so the tests that pin a full-depth
result skip themselves.

### Measured accuracy

Full depth, PCC against the fp32 reference. Besides PCC ≥ 0.99 on every block and end-to-end stage, the
action-path gates require a concordance correlation (CCC) ≥ 0.99, which catches the offset and scale errors PCC
cannot see; the trajectory gate is the position error below.

| Block | Test | PCC |
|---|---|---|
| Vision block 0 | random input, two windows | 99.9984 % |
| Projector | random input | 99.9988 % |
| Vision tower + projector, 16:9 cameras | `synthetic_sample(0)`, 11568 patches | 99.9152 % |
| Vision tower + projector, 4:3 cameras | 11904 patches | 99.8806 % |
| LM ReLU² FFN / layer 0 (S = 3256) | | 99.9989 % / 99.9997 % |
| LM prefill, last-token logits | reference vision embeddings | 99.9742 % (argmax equal) |
| LM prefill K/V, layers 0 and 27 | | ≥ 99.9866 % |
| Teacher-forced decode logits, 128 steps | reference vision embeddings | min 99.7604 %, mean 99.9490 % |
| Expert layer 0 / layer-0 update alone | reference prefix cache | 99.9997 % / 99.8095 % |
| Expert, 28 layers | reference prefix cache | 99.8868 % |
| Action in-proj / velocity at each of the 10 steps | reference prefix cache | 99.9996 % / ≥ 99.9985 % |
| Actions after 10 Euler steps | reference prefix cache | 99.9848 % (xyz error ≤ 4.92 cm) |
| **End to end**, vision embeddings | TT path throughout | 99.9152 % |
| End to end, prefill last-token logits | | 99.9769 % |
| End to end, decode logits, 128 steps | | min 99.7574 %, mean 99.9484 % |
| End to end, actions | | 99.9628 % |
| **End to end, xyz** | | 99.999979 % |
| Two samples (B = 2), xyz per sample | own noise per sample | 99.999976 % / 99.999997 % |

Forward motion dominates the xyz PCC, so it barely separates trajectories; the position error
below is the meaningful trajectory metric.

**Vision:** the tower stays at or above 0.99 at both camera aspect ratios: 99.915 % at 16:9 and
99.881 % at 4:3.

**Random weights** (seed 0, same inputs and thresholds):

| Block | PCC |
|---|---|
| Vision block 0 / projector | 99.9985 % / 99.9983 % |
| Vision tower + projector, 16:9 / 4:3 | 99.9864 % / 99.9864 % |
| LM ReLU² FFN / layer 0 | 99.9918 % / 99.9933 % |
| LM prefill, last-token logits / K/V, layers 0 and 27 | 99.9405 % / ≥ 99.9428 % |
| Teacher-forced decode logits, 128 steps | min 99.9368 %, mean 99.9424 % |
| Expert layer 0 / 28 layers | 99.9958 % / 99.9771 % |
| Action in-proj / velocity at each of the 10 steps | 99.9985 % / ≥ 99.8987 % |

On random weights the vision tower, the decode's worst step and the expert stack track the reference
more closely than on the trained ones; the prefill logits, LM layer 0 and the velocity less closely.

**Trajectory position error.** The max Euclidean error over the 64 waypoints, against the reference
with the same CoT and noise, always occurs at the last waypoint:

| Run | Max error |
|---|---|
| End to end, B = 1 | 5.49 cm |
| End to end, B = 2, samples 0 / 1 | 5.85 cm / 2.21 cm |
| Expert + flow only, over the reference prefix | 4.92 cm |

The end-to-end tests assert a max error below **0.13 m**, about twice the worst error measured
when the bound was set (6.4 cm), rounded.

**Decode quality and the lm_head dtype.** These numbers are from the 128-step teacher-forced run, end
to end. KL is KL(softmax(ref / 0.6) ‖ softmax(tt / 0.6)), averaged over the steps. CoT time is warm
and untraced: prefill plus 128 decode steps, measured on an idle host (the decode loop is host-bound).

| lm_head weights | argmax agreement | decode logits PCC min / mean | KL mean / max (nats) | CoT time |
|---|---|---|---|---|
| bf8 (default) | 96.9 % (4 of 128 steps differ) | 99.7574 % / 99.9484 % | 2.76e-3 / 2.42e-2 | 7.66 s |
| bf16 | 96.9 % (4 of 128 steps differ) | 99.9861 % / 99.9931 % | 2.04e-3 / 1.55e-2 | 7.79 s (+1.7 %), +0.26 GB DRAM |

The steps that differ are near-ties in the reference: its top-1 and top-2 logits are 0.02 to 0.05
apart. The logits come back from the device in bf16, and at these logit magnitudes a bf16 step
(0.03 to 0.06) is as large as those margins.

- With the bf16 head, two of the four differences are exact ties in the bf16 logits, which the argmax
  tie-break settles against the reference; at the other two the TT logit of the reference's token is
  0.06 and 0.13 below the TT argmax.
- With the bf8 head, one difference is an exact tie and three are real wrong picks: the TT logit of the
  reference's token is 0.03 to 0.13 below the TT argmax.

The bf16 head therefore improves the logits but not the agreement. Keeping bf8 is a cost/benefit call:
bf16 costs 1.7 % CoT time and 0.26 GB of DRAM. Free-running CoTs can drift from the reference's at
near-tie steps, and sampling at temperature 0.6 makes the CoT stochastic anyway. Reading the logits back
in fp32, or taking the argmax on the device, is the next lever to measure.

## Project Structure

```
models/experimental/alpamayo2_edge/
├── demo/               # demo.py: camera frames or a synthetic smoke input -> CoT and 64 waypoints
├── reference/          # Pure-torch reference (the golden for every test), input preparation, host-op inventory
├── tests/              # Host tests for the config, inputs, CoT loop and the reference against upstream
│   ├── e2e/            # The full pipeline against the reference
│   └── pcc/            # Per block: vision, LM prefill and decode, expert, action
└── tt/                 # TTNN implementation; model_config.py holds the weight dtypes and fidelities
```

## Model Structure

The reference's modules (`reference/model.py` `ReferenceModel.from_pretrained`, full depth), as `print(model)` shows
them through [tt-shield's torch-inspect](https://github.com/tenstorrent/tt-shield/tree/main/torch-inspect), the
repeated layers folded. The reference keeps them as attributes of a plain class, so torch-inspect wraps them in one
module.

```
Alpamayo2Edge(
  (vision): VisionTower(
    (patch_embedding): Linear(in_features=768, out_features=1152, bias=True)
    (blocks): ModuleList(
      (0-26): 27 x VisionBlock(
        (layer_norm1): LayerNorm(1152)
        (layer_norm2): LayerNorm(1152)
        (q_proj): Linear(in_features=1152, out_features=1152, bias=True)
        (k_proj): Linear(in_features=1152, out_features=1152, bias=True)
        (v_proj): Linear(in_features=1152, out_features=1152, bias=True)
        (out_proj): Linear(in_features=1152, out_features=1152, bias=True)
        (fc1): Linear(in_features=1152, out_features=4304, bias=True)
        (fc2): Linear(in_features=4304, out_features=1152, bias=True)
      )
    )
    (post_layernorm): LayerNorm(1152)
    (proj_norm): LayerNorm(1152)
    (linear_fc1): Linear(in_features=4608, out_features=11520, bias=True)
    (linear_fc2): Linear(in_features=11520, out_features=2048, bias=True)
  )
  (lm): LanguageModel(
    (text): TextModel(
      (embed_tokens): Embedding(135168, 2048)
      (layers): ModuleList(
        (0-27): 28 x DecoderLayer(
          (input_layernorm): RMSNorm()
          (post_attention_layernorm): RMSNorm()
          (self_attn): Attention(
            (q_proj): Linear(in_features=2048, out_features=2048, bias=False)
            (k_proj): Linear(in_features=2048, out_features=1024, bias=False)
            (v_proj): Linear(in_features=2048, out_features=1024, bias=False)
            (o_proj): Linear(in_features=2048, out_features=2048, bias=False)
          )
          (mlp): MLP(
            (fc1): Linear(in_features=2048, out_features=9216, bias=False)
            (fc2): Linear(in_features=9216, out_features=2048, bias=False)
          )
        )
      )
      (norm): RMSNorm()
    )
    (lm_head): Linear(in_features=2048, out_features=135168, bias=False)
  )
  (expert): TextModel(
    (layers): ModuleList(
      (0-27): 28 x DecoderLayer(
        (input_layernorm): RMSNorm()
        (post_attention_layernorm): RMSNorm()
        (self_attn): Attention(
          (q_proj): Linear(in_features=512, out_features=2048, bias=False)
          (k_proj): Linear(in_features=512, out_features=1024, bias=False)
          (v_proj): Linear(in_features=512, out_features=1024, bias=False)
          (o_proj): Linear(in_features=2048, out_features=512, bias=False)
        )
        (mlp): MLP(
          (fc1): Linear(in_features=512, out_features=3840, bias=False)
          (fc2): Linear(in_features=3840, out_features=512, bias=False)
        )
      )
    )
    (norm): RMSNorm()
  )
  (action_in_proj): ActionInProj(
    (sinus): ModuleList(
      (0-1): 2 x FourierEncoder()
    )
    (timestep_fourier_encoder): FourierEncoder()
    (encoder): Module(
      (trunk): Sequential(
        (0): Linear(in_features=60, out_features=512, bias=True)
        (1): SiLU()
        (2): _RMSNorm()
        (3): Linear(in_features=512, out_features=512, bias=True)
        (4): SiLU()
        (5): _RMSNorm()
        (6): Linear(in_features=512, out_features=512, bias=True)
      )
    )
    (norm): LayerNorm(512)
  )
  (action_out_proj): Linear(in_features=512, out_features=2, bias=True)
)
```

## Details
- Entry point for the model is `Alpamayo2EdgeTT` in `models/experimental/alpamayo2_edge/tt/model.py`;
  `Alpamayo2EdgeTT.from_pretrained` loads the checkpoint and `infer` runs one prompt.
- Batch size: 1 per prompt; `infer(num_samples=N)` samples N trajectories of one prompt.
- Input: 22 frames from six cameras, a navigation instruction and 20 ego poses 0.1 s apart.
- Output: a chain-of-causation text and 64 xyz waypoints 0.1 s apart (6.4 s), in the ego frame at the latest frame.

The model's configuration, as `reference/config.py` reads it from the checkpoint's `config.json` at the pinned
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
  two-row expert). The tt_dit decode supports B < 8 or a multiple of 8. One prompt per call.
- **Host round trips:** one logits readback per decode step, and two transfers per flow step for the
  Fourier features and the velocity (`reference/host_ops.md`).
- **Decode is untraced.** No performance work has been done yet.
- **Inputs are synthetic only:** uniform-noise frames and a straight history. Driving quality (minADE)
  is not measured. Which permissively licensed driving dataset to use for it is still open.
- **Weights:** the vision tower and projector linears are bf16 (the tt_dit `Linear` default). The LM
  linears are bf8 (the tt_dit encoder default). The expert and the action projections are bf16.
  `tt/model_config.py` holds the choices the port can change.

### tt_dit internals this package relies on

The package reuses tt_dit by import and subclassing. These private members are the coupling points
to re-check when tt_dit changes:

- `Cache._k_cache`, `_v_cache`, `_device` and `_position` (`tt/text.py` `AlpamayoCache`: per-layer
  access, `repeat_to`, `from_reference`, `deallocate`).
- `TransformerEncoder._get_pos_embeds`, `_decode_step`, `_last_token_logits` and `_device`
  (`tt/text.py` `TtLanguageModel.prefill` and `decode_step`).
- `Module._prepare_torch_state`, the load hook every module here overrides.
