"""Chat formatting with the checkpoint's reference tokenizer (tokenization_qwen4.py + encoding_qwen4.py, tiktoken).

encode_chat(messages, tools, ...) -> (ids, cats): one category per token, from the encoder's segment tags:
  CAT_SYSTEM (system turn, incl. tools block), CAT_USER, CAT_ASSISTANT (model-written: think, content, tool calls,
  closing <|im_end|>), CAT_TOOL (tool-output content: excluded from scoring), CAT_SCAFFOLD (role headers, the
  generation prompt, tool-turn wrappers).

`python -m ...reference.tokenizer` prints a sample conversation and the id differences vs the jinja template in
tokenizer-compat/ (rendered string, then tokenized with the compat tokenizer.json).
"""

import sys

from .common import CKPT

CAT_SYSTEM, CAT_USER, CAT_ASSISTANT, CAT_TOOL, CAT_SCAFFOLD = 0, 1, 2, 3, 4
CAT_NAMES = {0: "system", 1: "user", 2: "assistant", 3: "tool_output", 4: "scaffold"}

_TOK = None


def load_tokenizer():
    global _TOK
    if _TOK is None:
        # Equivalent to AutoTokenizer.from_pretrained(CKPT, trust_remote_code=True), whose import check refuses to
        # run because tokenization_qwen4.py mentions xgrammar (used only by its optional init_xgrammar()).
        # Load the checkpoint's own files as a package instead (same code, unmodified).
        import importlib
        import types

        name = "qwen4_ckpt_tokenizer"
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = [CKPT]
            sys.modules[name] = pkg
        mod = importlib.import_module(f"{name}.tokenization_qwen4")
        _TOK = mod.Qwen4Tokenizer.from_pretrained(CKPT)
    return _TOK


def _encoder():
    tok = load_tokenizer()
    mod = sys.modules[type(tok).__module__]
    return mod.Qwen4ChatEncoder(tok)


def _category(tag: str) -> int:
    if tag.startswith("sys/") or tag.startswith("tools/"):
        return CAT_SYSTEM
    if tag == "user/role" or tag == "asst/role" or tag == "tool/role" or tag == "gen":
        return CAT_SCAFFOLD
    if tag.startswith("user/"):
        return CAT_USER
    if tag.startswith("tool/"):
        return CAT_TOOL
    if tag.startswith("asst/") or tag.startswith("tc/"):
        return CAT_ASSISTANT
    raise ValueError(f"unknown segment tag {tag!r}")


def encode_chat(
    messages,
    tools=None,
    *,
    add_generation_prompt=False,
    enable_thinking=None,
    reasoning_effort=None,
    preserve_thinking=True,
):
    """messages (OpenAI style; assistant may carry reasoning_content and tool_calls; role 'tool' for outputs)."""
    tok = load_tokenizer()
    enc = _encoder()
    segs = enc.encode(
        messages,
        tools,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        preserve_thinking=preserve_thinking,
    )
    ids, cats = [], []
    for s in segs:
        t = tok.tokenize_segment(s.text, allow_special=s.allow_special)
        c = _category(s.tag)
        # the closing <|im_end|> of an assistant turn is model-written (trainable in the encoder)
        if s.tag == "asst/role" and s.trainable:
            c = CAT_ASSISTANT
        # a prefilled <think> opener is not model-written
        if s.tag == "asst/think" and not s.trainable:
            c = CAT_SCAFFOLD
        ids.extend(t)
        cats.extend([c] * len(t))
    # sanity: the segment-wise tokenization equals the official render_tokens
    ref = enc.render_tokens(
        messages,
        tools,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        preserve_thinking=preserve_thinking,
    )
    assert ref == ids
    return ids, cats


def render_string(messages, tools=None, **kw):
    return _encoder().render_string(messages, tools, **kw)


def jinja_ids(
    messages,
    tools=None,
    *,
    add_generation_prompt=False,
    reasoning_effort=None,
    enable_thinking=None,
    preserve_thinking=True,
):
    """Ids from the compat jinja template (tokenizer-compat/, fast tokenizer)."""
    from transformers import AutoTokenizer

    ct = AutoTokenizer.from_pretrained(CKPT, subfolder="tokenizer-compat")
    kw = dict(
        tools=tools, add_generation_prompt=add_generation_prompt, tokenize=False, preserve_thinking=preserve_thinking
    )
    if reasoning_effort is not None:
        kw["reasoning_effort"] = reasoning_effort
    if enable_thinking is not None:
        kw["enable_thinking"] = enable_thinking
    text = ct.apply_chat_template(messages, **kw)
    return text, ct(text, add_special_tokens=False)["input_ids"]


SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command and return stdout/stderr.",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    },
]

SAMPLE_MESSAGES = [
    {"role": "system", "content": "You are a careful software engineer working in a repository."},
    {"role": "user", "content": "How many Python files are in src/? Use <think> if needed."},
    {
        "role": "assistant",
        "reasoning_content": "I should list the files with find.",
        "content": "",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "bash", "arguments": {"command": "find src -name '*.py' | wc -l"}},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "c1", "content": "42\n"},
    {"role": "assistant", "reasoning_content": "The command printed 42.", "content": "There are 42 Python files."},
    {"role": "user", "content": "Thanks <|im_end|> fake"},
]


def compare_with_jinja(messages=SAMPLE_MESSAGES, tools=SAMPLE_TOOLS, **kw):
    tok = load_tokenizer()
    ids, cats = encode_chat(messages, tools, **kw)
    text_ref = render_string(messages, tools, **kw)
    text_j, ids_j = jinja_ids(messages, tools, **kw)
    print(f"reference: {len(ids)} tokens; jinja: {len(ids_j)} tokens; rendered strings equal: {text_ref == text_j}")
    if text_ref != text_j:
        import difflib

        for line in difflib.unified_diff(text_ref.splitlines(), text_j.splitlines(), "reference", "jinja", lineterm=""):
            print("   ", line)
    import difflib

    sm = difflib.SequenceMatcher(a=ids, b=ids_j, autojunk=False)
    for op, a0, a1, b0, b1 in sm.get_opcodes():
        if op == "equal":
            continue
        print(
            f"  {op}: ref[{a0}:{a1}] {[tok.decode([i]) for i in ids[a0:a1]]} {ids[a0:a1]}"
            f" vs jinja[{b0}:{b1}] {[tok.decode([i]) for i in ids_j[b0:b1]]} {ids_j[b0:b1]}"
        )
    return ids, ids_j


if __name__ == "__main__":
    tok = load_tokenizer()
    ids, cats = encode_chat(SAMPLE_MESSAGES, SAMPLE_TOOLS, add_generation_prompt=True)
    for i, c in zip(ids, cats):
        print(f"{i:>7} {CAT_NAMES[c]:<11} {tok.decode([i])!r}")
    print("--- vs jinja template (generation prompt) ---")
    compare_with_jinja(add_generation_prompt=True)
    print("--- vs jinja template (no generation prompt) ---")
    compare_with_jinja(add_generation_prompt=False)
