"""KL and top-1 against fp32 of the hidden states written by test_prefill_texts.py (final norm and head in fp32 on the host).
Does not import ttnn: run it outside of a device job. Usage: OUT.pt [..]"""
import os, sys
import torch
from safetensors import safe_open

M = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(M, "reference"))
import compare  # noqa: E402

REF = os.path.join(os.environ["HOME"], "bringup-muse-opus56/work/ref", os.environ.get("PF_REF", "short"))


def score(path, norm, head):
    res = {}
    for name, x in torch.load(path).items():
        with safe_open(f"{REF}/{name}.safetensors", "pt") as f:
            h = x[f.get_tensor("pos").long()].float()
        h = h * (h.pow(2).mean(-1, keepdim=True) + 1e-5).rsqrt() * norm
        res[name] = compare.compare_text(REF, name, 20 * torch.tanh(h @ head.T * 0.19611613513818404 / 20))
    print(path)
    return compare.report(res)


if __name__ == "__main__":
    import glob, json

    root = glob.glob(os.path.join(os.environ["HF_HOME"], "hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/*"))[0]
    files = json.load(open(f"{root}/model.safetensors.index.json"))["weight_map"]
    get = lambda n: safe_open(f"{root}/{files[n]}", "pt").get_tensor(n).float()  # noqa: E731
    norm, head = get("model.language_model.norm.weight"), get("lm_head.weight")
    for p in sys.argv[1:]:
        score(p, norm, head)
