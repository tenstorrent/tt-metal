#!/usr/bin/env python3
"""check1109.py TREE map | dry STRENGTH | expect STRENGTH [STRENGTH...]   (host CPU, read only; python -I through fasth3-cpu)
map: the fuse hook of drive_t1109.py on a few real tensors: fuse_state at 0.25 on tensors of the Turbo file, then the
  tree's convert_comfy_state_dict, against the same tensors of the served 0.25 file through the same converter;
  and that each of the three proof tensors reaches the loader under comfy_key_to_diffusers(key) unchanged.
expect: the sha of the three proof tensors at a strength, as fuse_state leaves them (compare with setup.jsonl)."""
import importlib.util
import json
import os
import sys

import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("fuse1109", os.path.join(HERE, "fuse1109.py"))
fz = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fz)


def subset(path, keys):
    with safe_open(path, framework="pt") as f:
        return {k: f.get_tensor(k) for k in keys}


def main():
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    tree, mode = sys.argv[1], sys.argv[2]
    if mode == "expect":
        for s in sys.argv[3:]:
            state = subset(fz.TURBO, fz.PICKS)
            info = fz.fuse_state(state, fz.LORA, float(s), partial=True)
            print("EXPECT1109 " + json.dumps({"strength": float(s), "before": info["before"], "after": info["after"]}), flush=True)
        return
    if mode == "dry":  # the driver's load hooks on the whole Turbo file, with a stand-in for the device load
        import time
        import types
        from safetensors.torch import load_file

        sys.path.insert(0, tree)
        from models.tt_dit.models.transformers.minimax_h3 import convert_comfy_minimax_h3 as comfy_h3

        strength, seen, record = float(sys.argv[3]), {}, {}

        def load_model(tt_model, **kw):  # cache.load_model on a miss: the reader's dict goes to the device
            seen.update(create_cache=kw["create_cache"], keys=len(kw["get_torch_state_dict"]()))

        cache = types.SimpleNamespace(load_model=load_model)
        remove = fz.install(comfy_h3, cache, strength, fz.LORA, record)
        t0 = time.time()

        def read():  # pipeline._read_transformer_state for a comfy_pruned file
            state = comfy_h3.convert_comfy_state_dict(load_file(fz.TURBO))
            state.pop(comfy_h3.CURVE_TABLE_KEY)
            return state

        cache.load_model(None, model_name="minimax-h3", subfolder="comfy_pruned_v1t_40222982712_resident_adaln", get_torch_state_dict=read)
        remove()
        assert cache.load_model is load_model and seen["create_cache"] is False, seen
        want = fz.fuse_state(subset(fz.TURBO, fz.PICKS), fz.LORA, strength, partial=True)["after"]
        assert record["handed"] == want and record["fuses"][0]["targets"] == 202, (record, want)
        print("DRY1109 " + json.dumps({"strength": strength, "handed": record["handed"], "fuse_s": record["fuses"][0]["fuse_s"],
                                       "read_s": record["read_s"], "keys": seen["keys"], "total_s": round(time.time() - t0, 1)}), flush=True)
        print("DRY1109 ok", flush=True)
        return
    sys.path.insert(0, tree)
    from models.tt_dit.models.transformers.minimax_h3 import convert_comfy_minimax_h3 as comfy_h3

    keys = [*fz.PICKS, "blocks.0.attn.qkv_proj.weight", "blocks.0.mlp.fc1.weight", "blocks.0.attn.out_proj.weight",
            "audio_patch_proj.weight", "final_layer.audio_out.weight"]
    mine = subset(fz.TURBO, keys)
    info = fz.fuse_state(mine, fz.LORA, 0.25, partial=True)
    assert info["targets"] == len(keys), info
    a = comfy_h3.convert_comfy_state_dict(mine)
    b = comfy_h3.convert_comfy_state_dict(subset(fz.M025, keys))
    assert sorted(a) == sorted(b), (sorted(a), sorted(b))
    same = {k: bool(a[k].dtype == b[k].dtype and torch.equal(a[k], b[k])) for k in a}
    handed = {k: (comfy_h3.comfy_key_to_diffusers(k), fz.sha(a[comfy_h3.comfy_key_to_diffusers(k)]) == info["after"][k]) for k in fz.PICKS}
    print("MAP1109 " + json.dumps({"converted_keys": sorted(a), "equal_to_served_025": same, "handed": handed, "info": info}), flush=True)
    assert all(same.values()) and all(v[1] for v in handed.values())
    print("MAP1109 ok", flush=True)


if __name__ == "__main__":
    main()
