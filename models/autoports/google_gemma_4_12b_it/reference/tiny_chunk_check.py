"""Tiny random Gemma4Unified text model (same layer structure, small sizes, sliding window 64): chunked scoring with a
DynamicCache must equal the one-shot forward past the window. Checks the HF chunk/cache/mask logic used by fp32_ref.score_sequence."""
import torch
from transformers import AutoConfig, DynamicCache
from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForCausalLM

torch.set_num_threads(1)
torch.manual_seed(0)
cfg = AutoConfig.from_pretrained(
    "google/gemma-4-12B-it", revision="43c9d014b231474fa7212dbb48a762566c2b255d"
).text_config
for k, v in dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=6,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    global_head_dim=32,
    num_global_key_value_heads=1,
    sliding_window=64,
    vocab_size=300,
    vocab_size_per_layer_input=300,
    layer_types=["sliding_attention"] * 5 + ["full_attention"],
).items():
    setattr(cfg, k, v)
cfg.per_layer_config = {5: {"head_dim": 32, "num_key_value_heads": 1}}
cfg._attn_implementation = "sdpa"
m = Gemma4UnifiedForCausalLM(cfg).eval()
for L in m.model.layers:
    L.layer_scalar.fill_(0.7)
ids = torch.randint(0, 300, (1, 400))
with torch.no_grad():
    ref = m.model(input_ids=ids, use_cache=False).last_hidden_state
    for chunk in (100, 64, 33):
        cache = DynamicCache(config=cfg)
        outs = [
            m.model(input_ids=ids[:, s : s + chunk], past_key_values=cache, use_cache=True).last_hidden_state
            for s in range(0, 400, chunk)
        ]
        d = (torch.cat(outs, 1) - ref).abs().max().item()
        print(f"chunk {chunk}: max |chunked - one-shot| = {d:.2e}")
        assert d / ref.abs().max().item() < 1e-4, d
cfg.sliding_window = 63  # control: the test must be sensitive to the window
m2 = Gemma4UnifiedForCausalLM(cfg).eval()
m2.load_state_dict(m.state_dict())
with torch.no_grad():
    r2 = m2.model(input_ids=ids, use_cache=False).last_hidden_state
print("control (window 63 vs 64, one-shot): max diff", (r2 - ref).abs().max().item())
assert (r2 - ref).abs().max().item() > 1e-2
print("OK")
