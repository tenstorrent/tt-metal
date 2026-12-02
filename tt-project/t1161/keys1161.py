"""Which modules the LightX2V adapter touches outside the block stack, and the c4 prompt's token ids."""
import collections, json, sys
import torch
from safetensors import safe_open

adapter, prompt_file, model = sys.argv[1:4]
groups = collections.Counter()
with safe_open(adapter, "pt") as f:
    keys = list(f.keys())
for k in keys:
    parts = k.split(".")
    head = ".".join(parts[:3]) if "blocks" in parts[:3] else ".".join(parts[:2])
    if "transformer_blocks" in k or (".blocks." in k and "refiner" not in k):
        head = "blocks"
    groups[head] += 1
print("adapter keys", len(keys))
for g, n in sorted(groups.items()):
    print(" ", g, n)
print("text-side keys:", [k for k in keys if "context" in k or "refiner" in k or "text" in k][:40])
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(model + "/tokenizer", local_files_only=True)
prompt = open(prompt_file).read()
ids = tok(prompt, add_special_tokens=False)["input_ids"]
print("tokens", len(ids), "first", ids[:8], "last", ids[-8:], "prompt chars", len(prompt), "ends with newline", prompt.endswith("\n"))
state = torch.load(sys.argv[4], weights_only=False)["values"]
print("ref prompt == file:", state["prompt"] == prompt, "| ref prompt == file.strip():", state["prompt"] == prompt.strip(), "| embeds", tuple(state["prompt_embeds"].shape), state["prompt_embeds"].dtype, "tags", tuple(state["text_token_tags"].shape), state["text_token_tags"].unique().tolist())
json.dump({"ids": ids}, open("c4-ids.json", "w"))
