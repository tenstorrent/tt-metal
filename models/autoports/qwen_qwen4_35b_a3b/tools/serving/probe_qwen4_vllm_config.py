"""CPU-only probe: can vLLM 0.32 load the Qwen4-35B-A3B config, tokenizer, chat template and parsers?

Run under devjob.sh (importing vllm loads the TT platform plugin, which imports ttnn).
usage: python probe_qwen4_vllm_config.py <snapshot_dir> <served_config_dir>
"""

import json
import sys
import traceback

snap, cfg_dir = sys.argv[1], sys.argv[2]


def step(name, fn):
    try:
        out = fn()
        print(f"[OK]   {name}: {out}")
        return out
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] {name}: {type(e).__name__}: {str(e)[:400]}")
        traceback.print_exc(limit=2)
        return None


from vllm.transformers_utils.config import get_config, get_hf_text_config, uses_mrope  # noqa: E402

step("get_config(original snapshot)", lambda: type(get_config(snap, trust_remote_code=True)).__name__)
cfg = step("get_config(served config dir)", lambda: get_config(cfg_dir, trust_remote_code=True))
if cfg is not None:
    t = get_hf_text_config(cfg)
    print("  text_config:", type(t).__name__, "layers", t.num_hidden_layers, "uses_mrope", uses_mrope(cfg))
    print("  architectures:", cfg.architectures)

from vllm.tokenizers.registry import get_tokenizer  # noqa: E402

msgs = [{"role": "user", "content": "What is 2+2? <think>"}]
tok = step("get_tokenizer(snapshot, trust_remote_code)", lambda: get_tokenizer(snap, trust_remote_code=True))
if tok is not None:
    print("  class", type(tok).__name__, "chat_template attr:", bool(getattr(tok, "chat_template", None)))
    step("Qwen4Tokenizer.apply_chat_template(tokenize=True)", lambda: tok.apply_chat_template(msgs, tokenize=True)[:40])
    step(
        "Qwen4Tokenizer.apply_chat_template(tokenize=False)",
        lambda: repr(tok.apply_chat_template(msgs, tokenize=False)),
    )
compat = step("get_tokenizer(tokenizer-compat)", lambda: get_tokenizer(f"{snap}/tokenizer-compat"))
if compat is not None:
    print(
        "  class",
        type(compat).__name__,
        "response_template:",
        bool(getattr(compat, "response_template", None) or compat.init_kwargs.get("response_template")),
    )
    txt = step(
        "compat.apply_chat_template(tokenize=False)",
        lambda: compat.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
    )
    if tok is not None and txt is not None:
        a = tok.apply_chat_template(msgs, tokenize=True)
        a = a["input_ids"] if isinstance(a, dict) else a
        b = compat.encode(txt, add_special_tokens=False)
        print("  ids Qwen4Tokenizer:", list(a))
        print("  ids compat        :", b)
        print("  identical:", list(a) == b)
        msgs2 = [{"role": "user", "content": "What is 2+2?"}]
        a2 = tok.apply_chat_template(msgs2, tokenize=True)
        a2 = a2["input_ids"] if isinstance(a2, dict) else a2
        b2 = compat.encode(
            compat.apply_chat_template(msgs2, tokenize=False, add_generation_prompt=True), add_special_tokens=False
        )
        print("  identical without literal <think> in user text:", list(a2) == b2)

from vllm.reasoning import ReasoningParserManager  # noqa: E402
from vllm.tool_parsers import ToolParserManager  # noqa: E402

sample = "Let me add.\n</think>\n\n<tool_call>\n<function=add>\n<parameter=a>\n2\n</parameter>\n<parameter=b>\n2\n</parameter>\n</function>\n</tool_call>"
for rp in ("qwen3", "hf"):
    for t_ in (("compat", compat), ("qwen4tok", tok)):
        if t_[1] is None:
            continue
        step(
            f"reasoning parser {rp} with {t_[0]}",
            lambda: type(ReasoningParserManager.get_reasoning_parser(rp)(t_[1])).__name__,
        )
for tp in ("qwen3_coder", "qwen3_xml", "hf"):
    for t_ in (("compat", compat), ("qwen4tok", tok)):
        if t_[1] is None:
            continue
        step(f"tool parser {tp} with {t_[0]}", lambda: type(ToolParserManager.get_tool_parser(tp)(t_[1])).__name__)
print(json.dumps({"done": True}))
