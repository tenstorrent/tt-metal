# ssport_kv.py (12-02): the hook-side extraction, called by ssport_live._extract_done right after the prefill call that finished
# a registered prompt (user p live, its book holds E tokens). Returns what remote_runtime._write_blob writes:
#   lo / hi (= E), win [40, 128, 512] bf16 (positions E-128 .. E-1 of every layer, in order),
#   ent{L} [n_L, 512] / key{L} [n_L, 128] bf16 for the sources L = 2, 8, 14 (ratio 2) and 20 (ratio 1): entry rows lo / r .. E / r
# Reads through ssport_extract.py (the mapping agent's extract.user_state: pool rows via their gather_pool_rows, the key slab after
# flush_key_exports). Re-imported on every call (ssport_live._kvmod), so it can be fixed while the server runs.
import importlib.util
import os

import torch

SOURCES = ((2, 2), (8, 2), (14, 2), (20, 1))


def _x():
    spec = importlib.util.spec_from_file_location(
        "ssport_extract", os.path.join(os.path.dirname(__file__), "ssport_extract.py")
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def extract(model, p, lo, E):
    X = _x()
    st = X.user_state(model, int(p), int(E), keep=128, ent_from=int(lo))  # latents and keys from lo
    win = st["window"]
    assert int(win.shape[0]) == 40 and int(win.shape[1]) >= 128, tuple(win.shape)
    blob = {
        "lo": int(lo),
        "hi": int(E),
        "win": win[:, -128:].to(torch.bfloat16).clone(),
    }  # clone: torch.save writes a view's whole storage
    for L, r in SOURCES:
        e0, e1 = int(lo) // r, int(E) // r
        blob[f"ent{L}"] = st["latent"][L][: e1 - e0].to(torch.bfloat16).clone()
        blob[f"key{L}"] = st["index_k"][L][: e1 - e0].to(torch.bfloat16).clone()
    m = st["meta"]
    blob["meta"] = {
        k: m[k] for k in ("user", "mesh_row", "in_row", "read_device", "pool_dtype", "ring_rows", "seconds")
    }
    blob["checks"] = {
        "window": st["checks"]["window"],
        "latent": {int(k): v for k, v in st["checks"]["latent"].items()},
        "index_k": {int(k): v for k, v in st["checks"]["index_k"].items()},
    }
    return blob
