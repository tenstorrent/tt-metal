"""The authors' float32 time embedding at each LightX2V forward, from the authors' diffusers (task #1202 step 2).

Run with the reference venv, isolated, from another folder:
  cd /tmp && fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I embed_authors.py
Builds only time_proj and time_embedder as the authors' __init__ does (src-diffusers/
models_transformers_transformer_minimax_h3.py), loads their four float32 tensors from the base checkpoint and
feeds them the timestep tensor the reference run's forward hook saved. No full model, no forward.
"""
import hashlib
import json
from pathlib import Path

import torch
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from safetensors import safe_open

MODEL = Path("/home/smarton/models/minimax-h3/transformer")
REFS = {"c4": Path("/home/smarton/fasth3/data/t1124/ref-r3"), "ex4": Path("/home/smarton/fasth3/data/t1124/ref-ex4-lx")}
OUT = Path("/home/smarton/fasth3/data/t1202/authors-temb.pt")
KEYS = ("linear_1.weight", "linear_1.bias", "linear_2.weight", "linear_2.bias")


def sha(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


config = json.loads((MODEL / "config.json").read_text())
index = json.loads((MODEL / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
state, stored = {}, {}
for key in KEYS:
    with safe_open(str(MODEL / index[f"time_embedder.{key}"]), framework="pt") as shard:
        tensor = shard.get_tensor(f"time_embedder.{key}")
    stored[key] = str(tensor.dtype)
    state[key] = tensor

time_proj = Timesteps(num_channels=config["freq_dim"], flip_sin_to_cos=True, downscale_freq_shift=0)
time_embedder = TimestepEmbedding(
    in_channels=config["freq_dim"], time_embed_dim=config["time_embed_hidden_dim"], out_dim=config["time_embed_dim"]
)
time_embedder.load_state_dict(state, strict=True)
time_embedder = time_embedder.to(torch.float32).eval()

out = {"stored_dtype": stored, "weights_sha256": {key: sha(time_embedder.state_dict()[key]) for key in KEYS}, "clips": {}}
with torch.no_grad():
    for clip, folder in REFS.items():
        rows = []
        for k in range(4):
            saved = torch.load(folder / f"forward{k:02d}.pt", weights_only=True, map_location="cpu")
            timestep = saved["timestep"].reshape(-1)
            temb = time_embedder(time_proj(timestep).to(torch.float32))
            rows.append({"timestep": timestep.clone(), "timestep_dtype": str(timestep.dtype), "temb": temb.clone()})
            print(clip, "forward", k + 1, "timestep", [repr(float(t)) for t in timestep], timestep.dtype, "temb", tuple(temb.shape), temb.dtype)
        out["clips"][clip] = rows
torch.save(out, OUT)
print("stored dtypes", stored)
print("weights sha256", out["weights_sha256"])
print("wrote", OUT)
