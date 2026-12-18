import sys
import time

import torch

torch.set_num_threads(12)
sys.path.insert(0, "/home/ttuser/bringup-gemma4-12b-p300/tt-metal/models/autoports/google_gemma_4_12b_it/reference")
from ref_model import *
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(SNAP)
prompts = [
    "The capital of France is Paris, and the Eiffel Tower was completed in 1889. Explain how the tower's iron lattice resists wind loads.",
    "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\n# Write unit tests for the above",
    "<start_of_turn>user\nWhat is 17*23? Think step by step.<end_of_turn>\n<start_of_turn>model\n",
]
ids = [tok(p, return_tensors="pt").input_ids[0] for p in prompts]
# long-ish prompt to exercise sliding window (>1024)
long = tok(
    ("Alpha beta gamma delta. " * 10 + "The quick brown fox jumps over the lazy dog. ") * 60, return_tensors="pt"
).input_ids[0][:1300]
ids.append(long)
print([len(x) for x in ids])
mode = sys.argv[1]
if mode == "hf":
    from transformers import AutoConfig
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForCausalLM

    cfg = AutoConfig.from_pretrained(SNAP).text_config
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        m = Gemma4UnifiedForCausalLM(cfg)
    f = safe_open(SNAP + "/model.safetensors", "pt")
    sd = {}
    for k in f.keys():
        if k.startswith("model.language_model."):
            sd["model." + k[len("model.language_model.") :]] = f.get_tensor(k).float()
    sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    print(m.load_state_dict(sd, assign=True, strict=False))
    m.eval()
    m = m.float()
    # buffers (layer_scalar loaded; rotary non persistent on meta?) -> rebuild rotary
    m.model.rotary_emb = type(m.model.rotary_emb)(cfg)
    m.model.embed_tokens.embed_scale = torch.tensor(cfg.hidden_size**0.5)
    outs = []
    with torch.no_grad():
        for x in ids:
            outs.append(m(input_ids=x[None]).logits[0])
    torch.save(outs, "/tmp/claude-1000/s/350587075281/scratchpad/hf_logits.pt")
else:
    hf = torch.load("/tmp/claude-1000/s/350587075281/scratchpad/hf_logits.pt")
    res = {}
    for es in ["exact", "bf16"]:
        r = RefModel(embed_scale=es)
        for n, (x, h) in enumerate(zip(ids, hf)):
            t = time.time()
            lg, _ = r.forward(x)
            rel = ((lg - h).norm() / h.norm()).item()
            mx = (lg - h).abs().max().item()
            pa = torch.log_softmax(h, -1)
            pb = torch.log_softmax(lg, -1)
            kl = (pa.exp() * (pa - pb)).sum(-1)
            top1 = (lg.argmax(-1) == h.argmax(-1)).float().mean().item()
            print(
                es,
                n,
                len(x),
                "relL2 %.3e maxabs %.3e KLmean %.2e KLmax %.2e top1 %.3f  %.1fs"
                % (rel, mx, kl.mean(), kl.max(), top1, time.time() - t),
                flush=True,
            )
        del r
