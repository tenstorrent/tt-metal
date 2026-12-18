"""Write a vLLM-loadable copy of the Qwen4-35B-A3B config.json (pass its folder as --hf-config-path).

The checkpoint says model_type "qwen4_moe", which transformers 5.16 / vLLM 0.32 do not know; the same
schema is registered as "qwen4_exp" (Qwen4ExpConfig). Text-only serving: drop the M-RoPE fields so vLLM
does not treat the model as uses_mrope (it would then expect (logits, rope_deltas) from prefill).
usage: python make_served_config.py <snapshot_dir> <out_dir>
"""
import json
import os
import sys

snap, out = sys.argv[1], sys.argv[2]
d = json.load(open(os.path.join(snap, "config.json")))
d["model_type"] = "qwen4_exp"
d["text_config"]["model_type"] = "qwen4_exp_text"
d["vision_config"]["model_type"] = "qwen4_exp_vision"
rp = d["text_config"].get("rope_parameters", {})
rp.pop("mrope_section", None)
rp.pop("mrope_interleaved", None)
os.makedirs(out, exist_ok=True)
json.dump(d, open(os.path.join(out, "config.json"), "w"), indent=2)
print("wrote", os.path.join(out, "config.json"))
