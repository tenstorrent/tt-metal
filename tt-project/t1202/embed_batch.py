"""Is the 1e-5 between the host's 256-row call and the authors' few-row call float32 rounding? (task #1202 step 2)

Run with the reference venv, isolated, from another folder (as embed_authors.py). The authors' own time embedder
is fed the same timestep alone and inside the pipeline's 256-row stack (12 rows of LightX2V's 4 forwards, zeros
after), and both are set beside the same module in float64.
"""
import json
from pathlib import Path

import torch
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from safetensors import safe_open

MODEL = Path("/home/smarton/models/minimax-h3/transformer")
KEYS = ("linear_1.weight", "linear_1.bias", "linear_2.weight", "linear_2.bias")
config = json.loads((MODEL / "config.json").read_text())
index = json.loads((MODEL / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
state = {}
for key in KEYS:
    with safe_open(str(MODEL / index[f"time_embedder.{key}"]), framework="pt") as shard:
        state[key] = shard.get_tensor(f"time_embedder.{key}")
time_proj = Timesteps(num_channels=config["freq_dim"], flip_sin_to_cos=True, downscale_freq_shift=0)


def embedder(dtype):
    module = TimestepEmbedding(
        in_channels=config["freq_dim"], time_embed_dim=config["time_embed_hidden_dim"], out_dim=config["time_embed_dim"]
    )
    module.load_state_dict(state, strict=True)
    return module.to(dtype).eval()


def rel(a, b):
    return float((a.double() - b.double()).pow(2).mean().sqrt() / b.double().pow(2).mean().sqrt())


saved = torch.load("/home/smarton/fasth3/data/t1202/authors-temb.pt", weights_only=True, map_location="cpu")["clips"]["ex4"]
levels = [torch.tensor([float(s["timestep"][0]), float(s["timestep"][0 if k == 0 else 1]), 0.999], dtype=torch.float32) for k, s in enumerate(saved)]
stack = torch.nn.functional.pad(torch.cat(levels), (0, 256 - 12))
f32, f64 = embedder(torch.float32), embedder(torch.float64)
with torch.no_grad():
    stacked = f32(time_proj(stack).to(torch.float32))
    exact = f64(time_proj(stack.double()).to(torch.float64))
    print("forward embedder t | authors alone vs authors in the 256-row stack | alone vs float64 | stack vs float64")
    for k in range(4):
        for slot, name in enumerate(("video", "audio")):
            row = 3 * k + slot
            alone = f32(time_proj(stack[row : row + 1]).to(torch.float32))[0]
            print(f"{k + 1} {name} {float(stack[row]):.6f} | {rel(alone, stacked[row]):.3e} | {rel(alone, exact[row]):.3e} | {rel(stacked[row], exact[row]):.3e}")
