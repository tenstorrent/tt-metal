"""mystic1392.py: the Mystic V5 LoRA as weight deltas in the tree's (diffusers) key layout. Task #1392 part B, arm AU.

The file (ComfyUI layout: diffusion_model.blocks.N.attn.qkv_proj / attn.out_proj / mlp.fc1 / mlp.fc2, audio_patch_proj,
final_layer.audio_out; 202 pairs of rank 16, F32) carries no alpha tensors and no usable alpha in its metadata, so a
pair's delta is strength * B @ A, as ComfyUI applies a pair with no alpha. The tree's own converter renames the
targets, splits a stacked qkv delta into to_q / to_k / to_v and swaps fc1's gate / value halves: 302 keys.
The file is untrusted data: read with safetensors only.

Task #1393: load_premerged reads the merged weights premerge1392.py made on CPU before the device job.
"""
import json
import os

MYSTIC = "/home/sulphur/models/mystic-h3/MysticXXX_MMH3-V5.safetensors"
MYSTIC_SHA256 = "4168917daeb6e570a004bc6994f73d091b9f3e887f7e946bd00c0f2f7573e5f3"
MYSTIC_KEYS = 302  # 50 blocks x (to_q, to_k, to_v, to_out.0, ff.net.0.proj, ff.net.2) + audio_proj_in + audio_proj_out
PREFIX = "diffusion_model."


def mystic_deltas(path=MYSTIC, scale=1.0):
    from safetensors import safe_open

    from models.tt_dit.models.transformers.minimax_h3.convert_comfy_minimax_h3 import convert_comfy_state_dict

    with safe_open(path, "pt") as f:
        keys = list(f.keys())
        assert all(k.startswith(PREFIX) and (k.endswith(".lora_A.weight") or k.endswith(".lora_B.weight")) for k in keys), keys[:3]
        for base in sorted({k[len(PREFIX):].rsplit(".lora_", 1)[0] for k in keys}):
            a = f.get_tensor(f"{PREFIX}{base}.lora_A.weight").float()
            b = f.get_tensor(f"{PREFIX}{base}.lora_B.weight").float()
            yield from convert_comfy_state_dict({base + ".weight": scale * (b @ a)}).items()


def load_premerged(folder, expect):
    """The merged state premerge1392.py wrote to `folder`, and its index.

    `expect` holds the built_from fields the caller's own load would have used (adapter digest and strength,
    Mystic sha256 and strength, the tree's commit); a folder made from anything else is refused. Each shard's
    size is checked against the index; the content was read back and compared when the folder was made.
    """
    from safetensors.torch import load_file

    index = json.loads(open(os.path.join(folder, "index.json")).read())
    built = index["built_from"]
    differs = {k: (built.get(k), v) for k, v in expect.items() if built.get(k) != v}
    assert not differs, f"the pre-merged folder {folder} was built from other inputs: {differs}"
    state = {}
    for shard in index["shards"]:
        path = os.path.join(folder, shard["file"])
        assert os.path.getsize(path) == shard["bytes"], (path, os.path.getsize(path), shard["bytes"])
        part = load_file(path)
        assert len(part) == shard["tensors"] and not set(part) & set(state), path
        state.update(part)
    assert len(state) == index["tensors"], (len(state), index["tensors"])
    return state, index
