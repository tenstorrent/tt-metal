#!/usr/bin/env python3
"""Host-only accuracy study (no device): noise floor of the fp32 reference and the cost of weight-precision configs,
on a fixed ~1.3k-token chat (science reasoning, Python code, agentic bash tool call + tool output).

  python tests/host_acc_study.py build            # tokens + segment masks -> cache/qwen4_goldens/acc_text_tokens.pt
  python tests/host_acc_study.py run ref          # fp32 golden logits -> cache/qwen4_goldens/acc_text.pt
  python tests/host_acc_study.py run <config>     # one config vs the golden -> logs/host_acc_study/<config>.json
  python tests/host_acc_study.py report           # merge -> logs/host_acc_study.json + tables

Weight rounding matches ttnn's host packing (tt_metal/impl/data_format/blockfloat_common.cpp, convert_u32_to_bfp with
truncate_bfp_mantissa=false, used by ttnn.from_torch(dtype=bfloat8_b/bfloat4_b)): shared exponent = max exponent of
16 consecutive values of a tile face row of the stored [K, N] = W^T tensor, i.e. 16 consecutive output columns n of one
input row k; mantissa rounded to nearest (ties to even), clamped to the max magnitude (no exponent bump).
bfp8_b: value = m * 2^(e-6), |m| <= 127; bfp4_b: value = m * 2^(e-2), |m| <= 7.
Device-side facts emulated (tt/weights.py): router gate / shared_expert_gate bf16; norm vectors bf16 holding (1 + w)
for the Gemma-style norms; A_log / dt_bias fp32; conv weights bf16 (= checkpoint, exact).
"""
import json
import os
import sys
import time
import zlib

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "reference"))
from qwen4_ref import DEFAULT_CKPT, Qwen4Ref, load_tokenizer  # noqa: E402

GD = "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens"
TOK_F = f"{GD}/acc_text_tokens.pt"
REF_F = f"{GD}/acc_text.pt"
RUN_D = f"{GD}/acc_runs"
LOG_D = os.path.join(MODEL, "logs", "host_acc_study")
OUT_JSON = os.path.join(MODEL, "logs", "host_acc_study.json")

# ---------------------------------------------------------------------------------------------------------------
# text set (written for this study; plain, no copyrighted material)
# ---------------------------------------------------------------------------------------------------------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a bash command in the repository root and return its stdout and stderr.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "The command to run."}},
                "required": ["command"],
            },
        },
    }
]

SCI_Q = (
    "A particle of mass m is in the ground state of a one-dimensional infinite square well that spans 0 <= x <= L. "
    "At t = 0 the right wall is suddenly moved to x = 2L, so the well now spans 0 <= x <= 2L, and the wave function "
    "has no time to change during the move. What is the probability that a subsequent energy measurement finds the "
    "particle in the ground state of the new, wider well?\n\n"
    "(A) 0.25\n(B) 0.36\n(C) 0.50\n(D) 0.72\n\n"
    "Think step by step and give the letter of the correct choice at the end."
)
SCI_R = (
    "Sudden approximation: the state right after the move is still the old ground state, so the probability is the "
    "squared overlap with the new ground state. Old: psi1 = sqrt(2/L) sin(pi x/L) on [0, L], zero elsewhere. New: "
    "phi1 = sqrt(1/L) sin(pi x/(2L)) on [0, 2L]. The overlap only gets contributions from [0, L]. Use sin a sin b = "
    "(cos(a-b) - cos(a+b))/2 with a-b = pi x/(2L) and a+b = 3 pi x/(2L). The integral of cos(pi x/(2L)) from 0 to L "
    "is 2L/pi, and the integral of cos(3 pi x/(2L)) is -2L/(3 pi). So the integral of the product is "
    "(2L/pi + 2L/(3 pi))/2 = 4L/(3 pi). Multiply by the normalisations sqrt(2)/L: overlap = 4 sqrt(2)/(3 pi), about "
    "0.600. Squared: 32/(9 pi^2), about 0.360. That matches B, and 0.72 would be the mistake of not squaring the "
    "amplitude (well, 0.60 is not 0.72 either, so D is just a distractor)."
)
SCI_A = (
    "In the sudden approximation the wave function is unchanged by the move, so the probability is\n\n"
    "P = |<phi1|psi1>|^2, with psi1(x) = sqrt(2/L) sin(pi x/L) on [0, L] and phi1(x) = sqrt(1/L) sin(pi x/2L) on "
    "[0, 2L].\n\n"
    "The overlap integral is\n\n"
    "<phi1|psi1> = (sqrt(2)/L) * integral_0^L sin(pi x/L) sin(pi x/2L) dx = (sqrt(2)/L) * 4L/(3 pi) = 4 sqrt(2)/(3 pi) "
    "= 0.600,\n\n"
    "so P = 32/(9 pi^2) = 0.360.\n\n"
    "The answer is (B)."
)
CODE_Q = (
    "Write a Python function merge_intervals(intervals) that takes a list of [start, end] pairs and returns the "
    "merged list of non-overlapping intervals sorted by start. Touching intervals such as [1, 3] and [3, 5] should "
    "merge. Include a few asserts as tests."
)
CODE_R = (
    "Sort by start, then sweep once keeping the last merged interval; merge when the next start is <= the current "
    "end. Need to copy the pairs so the input is not mutated. Empty input returns an empty list."
)
CODE_A = '''Here is a version that sorts once and sweeps the list:

```python
from typing import List


def merge_intervals(intervals: List[List[int]]) -> List[List[int]]:
    """Merge overlapping or touching [start, end] intervals."""
    if not intervals:
        return []
    ordered = sorted((list(iv) for iv in intervals), key=lambda iv: iv[0])
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        last = merged[-1]
        if start <= last[1]:
            last[1] = max(last[1], end)
        else:
            merged.append([start, end])
    return merged


if __name__ == "__main__":
    assert merge_intervals([]) == []
    assert merge_intervals([[1, 3]]) == [[1, 3]]
    assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
    assert merge_intervals([[1, 3], [3, 5]]) == [[1, 5]]
    assert merge_intervals([[5, 7], [1, 2], [2, 4]]) == [[1, 4], [5, 7]]
    data = [[4, 9], [1, 2]]
    merge_intervals(data)
    assert data == [[4, 9], [1, 2]], "input must not be mutated"
    print("all tests passed")
```

Sorting costs O(n log n) and the sweep is O(n). The input list is copied, so the caller's data is left unchanged.'''
AG_Q = (
    "In this repository, which Python files under src/ import the requests library? I want to replace it with httpx, "
    "so list them and tell me how many there are."
)
AG_R = "Search src/ for both 'import requests' and 'from requests' forms, restricted to .py files, and list the files."
AG_CMD = 'grep -rlE "^(import requests|from requests)" src --include="*.py" | sort'
AG_OUT = (
    "src/client/http_session.py\n"
    "src/client/retry.py\n"
    "src/integrations/github_api.py\n"
    "src/integrations/slack_notify.py\n"
    "src/tools/download_assets.py\n"
    "src/tools/healthcheck.py"
)
AG_R2 = "Six files. Group them by directory for the answer."
AG_A = (
    "Six Python files under src/ import requests:\n\n"
    "- src/client/http_session.py\n- src/client/retry.py\n- src/integrations/github_api.py\n"
    "- src/integrations/slack_notify.py\n- src/tools/download_assets.py\n- src/tools/healthcheck.py\n\n"
    "The two files in src/client/ are probably the core of the HTTP layer, so I would start there: httpx.Client "
    "covers most of the requests.Session API, but retry handling differs (httpx uses transports instead of "
    "HTTPAdapter), so retry.py will need the most changes."
)


def messages():
    return [
        {"role": "user", "content": SCI_Q},
        {"role": "assistant", "reasoning_content": SCI_R, "content": SCI_A},
        {"role": "user", "content": CODE_Q},
        {"role": "assistant", "reasoning_content": CODE_R, "content": CODE_A},
        {"role": "user", "content": AG_Q},
        {
            "role": "assistant",
            "reasoning_content": AG_R,
            "content": "",
            "tool_calls": [
                {"id": "call_0", "type": "function", "function": {"name": "bash", "arguments": {"command": AG_CMD}}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": AG_OUT},
        {"role": "assistant", "reasoning_content": AG_R2, "content": AG_A},
    ]


def build():
    tok = load_tokenizer()
    msgs = messages()
    kw = dict(tools=TOOLS, add_generation_prompt=False, tokenize=True)
    # Prefix-render to find each message's token span (ids are produced by the tokenizer, not by re-tokenizing text).
    full = list(_ids(tok.apply_chat_template(msgs, **kw)))
    role = torch.zeros(len(full), dtype=torch.long)  # 0 prompt/system/user/template, 1 assistant-written, 2 tool output
    section = torch.zeros(len(full), dtype=torch.long)  # 0 science, 1 code, 2 agentic
    bounds = []
    for i in range(1, len(msgs) + 1):
        ids = list(_ids(tok.apply_chat_template(msgs[:i], **kw)))
        assert ids == full[: len(ids)], f"prefix render {i} is not a prefix of the full render"
        bounds.append(len(ids))
    starts = [None] + bounds[:-1]
    sect_of_msg = [0, 0, 1, 1, 2, 2, 2, 2]
    im_start = tok.convert_tokens_to_ids("<|im_start|>")

    first = None
    for i, m in enumerate(msgs):
        s = starts[i] if starts[i] is not None else _sys_len(full, im_start)
        if first is None:
            first = s
        e = bounds[i]
        section[s:e] = sect_of_msg[i]
        if m["role"] == "assistant":
            # model-written = everything after "<|im_start|>assistant\n<think>" (reasoning, </think>, content, calls,
            # <|im_end|>); the 3-4 template header tokens stay prompt
            hdr = _ids(tok("<|im_start|>assistant\n<think>", add_special_tokens=False))
            hdr = list(hdr["input_ids"] if hasattr(hdr, "keys") else hdr)
            assert full[s : s + len(hdr)] == hdr, (full[s : s + len(hdr)], hdr)
            role[s + len(hdr) : e] = 1
        elif m["role"] == "tool":
            hdr = list(_ids(tok("<|im_start|>tool\n", add_special_tokens=False)))
            assert full[s : s + len(hdr)] == hdr
            role[s + len(hdr) : e] = 2
    # trailing "\n" after an assistant <|im_end|> belongs to the template: mark as prompt
    for i, m in enumerate(msgs):
        if m["role"] == "assistant" and bounds[i] - 1 < len(full):
            j = bounds[i] - 1
            if tok.decode([full[j]]) == "\n":
                role[j] = 0
    section[:first] = 0
    counts = {
        "total": len(full),
        "assistant": int((role == 1).sum()),
        "tool_output": int((role == 2).sum()),
        "prompt": int((role == 0).sum()),
        "per_section": [int((section == k).sum()) for k in range(3)],
    }
    torch.save(
        {"tokens": torch.tensor(full, dtype=torch.long), "role": role, "section": section, "counts": counts}, TOK_F
    )
    print(json.dumps(counts))


def _ids(x):
    if hasattr(x, "keys"):
        x = x["input_ids"]
    return list(x)


def _sys_len(full, im_start):
    # start of the first non-system message = second <|im_start|>
    n = 0
    for i, t in enumerate(full):
        if t == im_start:
            n += 1
            if n == 2:
                return i
    raise RuntimeError


# ---------------------------------------------------------------------------------------------------------------
# rounding
# ---------------------------------------------------------------------------------------------------------------
def bfp(w_nk, mbits=7):
    """ttnn bfp{8,4}_b rounding of a weight stored as W^T [K, N]: groups of 16 along N within each row k."""
    wt = w_nk.float().T.contiguous()
    K, N0 = wt.shape
    N = (N0 + 15) // 16 * 16
    if N != N0:
        wt = torch.nn.functional.pad(wt, (0, N - N0))
    g = wt.reshape(K, N // 16, 16)
    mx = g.abs().amax(-1, keepdim=True)
    e = torch.floor(torch.log2(mx.clamp_min(1e-38)))
    step = torch.pow(2.0, e - (mbits - 1))
    lim = 2**mbits - 1
    q = torch.clamp(torch.round(g / step), -lim, lim) * step  # torch.round = half to even, as ttnn
    q = torch.where(mx > 0, q, torch.zeros_like(q))
    return q.reshape(K, N)[:, :N0].T.contiguous()


def bf16(t):
    return t.bfloat16().float()


HC = ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight")
ATTN = (
    "linear_attn.in_proj_",
    "linear_attn.out_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.indexer.index_qk_proj",
    "self_attn.o_proj",
)
SHARED = ("shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj")
PLE = ("ple.key_proj", "ple.value_proj")
LMH = ("lm_head",)
NORM_1P = (
    "hc_norm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "q_layernorm.weight",
    "k_layernorm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
)


def cls_of(name):
    for c, frags in (("hc", HC), ("attn", ATTN), ("shared", SHARED), ("ple", PLE), ("lm_head", LMH)):
        if any(f in name for f in frags):
            return c
    return None


B8 = lambda t: bfp(t, 7)  # noqa: E731
B4 = lambda t: bfp(t, 3)  # noqa: E731
DENSE = ("hc", "attn", "shared", "ple", "lm_head")

# config: dense = {class: fn or None}, experts = fn or None, plus flags
CONFIGS = {
    "ref": {},
    # --- noise floor ----------------------------------------------------------------------------------------
    "n_same": {},  # identical rerun: must be exactly 0 (probe sanity)
    "n_reorder": {"threads": 6, "attn_q_chunk": 128},  # fp32, different reduction order / chunking
    "n_hyper_bf16": {"hyper_bf16": True},  # hyper state rounded to bf16 after embed, PLE and every combine
    "n_hc_noise1e-3": {"hc_noise": 1e-3, "seed": 0},  # w *= 1 + 1e-3 N(0,1) on HC weights
    "n_hc_noise1e-3_s1": {"hc_noise": 1e-3, "seed": 1},
    "n_hc_noise_bfp8rms": {"hc_noise": "bfp8rms", "seed": 0},  # Gaussian with the bfp8 error's RMS, per matrix
    "n_norm_bf16": {"norm_bf16": True},  # (1 + w) norm vectors stored bf16 as on device
    # --- precision configs ----------------------------------------------------------------------------------
    "a_all_bfp8": {"dense": {c: B8 for c in DENSE}, "experts": B8},
    "b_exp8_dense16": {"experts": B8},
    "c_exp4_dense16": {"experts": B4},
    "d_exp8_dense8_hc16": {"dense": {c: B8 for c in DENSE if c != "hc"}, "experts": B8},
    "e_exp8_attn8": {"dense": {"attn": B8}, "experts": B8},
    # --- ablations / device emulation ----------------------------------------------------------------------
    "x_hc_bfp8_only": {"dense": {"hc": B8}},
    "x_dense_bfp8_only": {"dense": {c: B8 for c in DENSE}},
    "x_exp4_dense8": {"dense": {c: B8 for c in DENSE}, "experts": B4},
    "x_dev_all_bfp8": {"dense": {c: B8 for c in DENSE}, "experts": B8, "hyper_bf16": True, "norm_bf16": True},
    # --- mechanism: dose response and routing flips -----------------------------------------------------------
    "n_hc_noise1e-4": {"hc_noise": 1e-4, "seed": 0},
    "n_hc_noise1e-5": {"hc_noise": 1e-5, "seed": 0},
    "n_hc_noise1e-3_fixroute": {"hc_noise": 1e-3, "seed": 0, "fixroute": True},  # routing forced to fp32 ref's
    "n_hyper_bf16_fixroute": {"hyper_bf16": True, "fixroute": True},
    "a_all_bfp8_fixroute": {"dense": {c: B8 for c in DENSE}, "experts": B8, "fixroute": True},
    "b_exp8_dense16_fixroute": {"experts": B8, "fixroute": True},
    "c_exp4_dense16_fixroute": {"experts": B4, "fixroute": True},
    "d_exp8_dense8_hc16_fixroute": {"dense": {c: B8 for c in DENSE if c != "hc"}, "experts": B8, "fixroute": True},
    "e_exp8_attn8_fixroute": {"dense": {"attn": B8}, "experts": B8, "fixroute": True},
    "x_dev_all_bfp8_fixroute": {
        "dense": {c: B8 for c in DENSE},
        "experts": B8,
        "hyper_bf16": True,
        "norm_bf16": True,
        "fixroute": True,
    },
    "x_dense_bfp8_only_fixroute": {"dense": {c: B8 for c in DENSE}, "fixroute": True},
}
ROUTE_F = f"{GD}/acc_text_router_ids.pt"


class Lazy:
    def __init__(self, t, fn):
        self.t, self.fn, self.shape = t, fn, t.shape

    def __getitem__(self, e):
        return self.fn(self.t[e])


class Q(Qwen4Ref):
    def __init__(self, cfg, **kw):
        super().__init__(**kw)
        self.qc = cfg
        self.routes = {}
        if cfg.get("fixroute"):
            self.ref_routes = torch.load(ROUTE_F)

    def W(self, name):
        full = self.p + name if not name.startswith("lm_head") else name
        if full in self._cache:
            return self._cache[full]
        t = self.w.get(full).float()
        c = cls_of(name)
        if c is not None and t.dim() == 2:
            fn = self.qc.get("dense", {}).get(c)
            if fn is not None:
                t = fn(t)
            hn = self.qc.get("hc_noise")
            if c == "hc" and hn is not None:
                gen = torch.Generator().manual_seed(self.qc.get("seed", 0) * 1000003 + zlib.crc32(full.encode()))
                n = torch.randn(t.shape, generator=gen)
                if hn == "bfp8rms":
                    sd = float((B8(t) - t).pow(2).mean().sqrt())
                    t = t + sd * n
                else:
                    t = t * (1.0 + hn * n)
        if self.qc.get("norm_bf16") and name.endswith(NORM_1P) and t.dim() == 1:
            t = bf16(1.0 + t) - 1.0  # device stores (1 + w) in bf16
        self._cache[full] = t
        return t

    def raw(self, name):
        t = super().raw(name)
        fn = self.qc.get("experts")
        if fn is not None and (name.endswith("experts.gate_up_proj") or name.endswith("experts.down_proj")):
            return Lazy(t, fn)
        return t

    def hc_combine(self, h, out, inj):
        y = super().hc_combine(h, out, inj)
        return bf16(y) if self.qc.get("hyper_bf16") else y

    def ple(self, li, h, tokens, st, dump=None):
        y = super().ple(li, h, tokens, st, dump)
        return bf16(y) if self.qc.get("hyper_bf16") else y

    def embed(self, tokens):
        return super().embed(tokens)  # bf16 table: exact in bf16 already

    def moe(self, li, x, dump=None):
        """Same math as Qwen4Ref.moe; records the routed ids, optionally forces the fp32 reference's routing."""
        c = self.cfg
        pf = f"layers.{li}.mlp."
        rl = x @ self.W(pf + "gate.weight").T
        probs = torch.softmax(rl, -1)
        topv, topi = probs.topk(c.topk, -1)
        self.routes[li] = topi.to(torch.int16)
        if self.qc.get("fixroute"):
            topi = self.ref_routes[li].long()
            topv = probs.gather(-1, topi)
        if c.norm_topk:
            topv = topv / topv.sum(-1, keepdim=True)
        sh = (
            torch.nn.functional.silu(x @ self.W(pf + "shared_expert.gate_proj.weight").T)
            * (x @ self.W(pf + "shared_expert.up_proj.weight").T)
        ) @ self.W(pf + "shared_expert.down_proj.weight").T
        sh = sh * torch.sigmoid(x @ self.W(pf + "shared_expert_gate.weight").T)
        gu = self.raw(pf + "experts.gate_up_proj")
        dn = self.raw(pf + "experts.down_proj")
        out = torch.zeros_like(x)
        for e in torch.unique(topi).tolist():
            tok, slot = torch.where(topi == e)
            hgu = x[tok] @ gu[e].float().T
            g_, u_ = hgu.chunk(2, -1)
            y = (torch.nn.functional.silu(g_) * u_) @ dn[e].float().T
            out.index_add_(0, tok, y * topv[tok, slot, None])
        return out + sh


# ---------------------------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------------------------
def per_pos(ref, lg):
    lp = torch.log_softmax(ref.double(), -1)
    lq = torch.log_softmax(lg.double(), -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    agree = ref.argmax(-1) == lg.argmax(-1)
    return kl.float(), agree


def summarize(kl, agree, sel):
    k = kl[sel].double()
    if k.numel() == 0:
        return None
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(0, k.numel(), (2000, k.numel()), generator=g)
    bm = k[idx].mean(1)
    return {
        "n": int(k.numel()),
        "kl_mean": float(k.mean()),
        "kl_mean_ci95": [float(bm.quantile(0.025)), float(bm.quantile(0.975))],
        "kl_p95": float(k.quantile(0.95)),
        "kl_max": float(k.max()),
        "top1": float(agree[sel].float().mean()),
    }


def all_stats(kl, agree, role, section):
    T = kl.numel()
    pos = torch.arange(T)
    tgt_role = torch.cat([role[1:], torch.tensor([-1])])  # position t is scored on the token it predicts (t+1)
    tgt_sec = torch.cat([section[1:], torch.tensor([-1])])
    valid = tgt_role >= 0
    head = valid & (tgt_role != 2)
    out = {"headline": summarize(kl, agree, head)}
    for nm, (lo, hi) in {"b0_255": (0, 256), "b256_511": (256, 512), "b512p": (512, 10**9)}.items():
        out[nm] = summarize(kl, agree, head & (pos >= lo) & (pos < hi))
    out["assistant"] = summarize(kl, agree, valid & (tgt_role == 1))
    out["prompt"] = summarize(kl, agree, valid & (tgt_role == 0))
    out["tool_output"] = summarize(kl, agree, valid & (tgt_role == 2))
    for k, nm in enumerate(("science", "code", "agentic")):
        out[f"sec_{nm}"] = summarize(kl, agree, head & (tgt_sec == k))
    return out


def run(cfg_name):
    t0 = time.time()
    cfg = CONFIGS["ref" if cfg_name == "ref_routes" else cfg_name]
    d = torch.load(TOK_F)
    m = Q(cfg, threads=cfg.get("threads", 7), attn_q_chunk=cfg.get("attn_q_chunk", 256))
    st = m.new_state()
    lg = m.forward(d["tokens"], st, logits_positions="all")
    tf = time.time() - t0
    if cfg_name == "ref_routes":
        torch.save(m.routes, ROUTE_F)
        print(f"[ref_routes] saved {ROUTE_F}")
        return
    if cfg_name == "ref":
        torch.save(m.routes, ROUTE_F)
        torch.save({**d, "logits": lg.clone(), "note": "fp32 reference logits (all positions, fp32)"}, REF_F)
        print(f"[ref] saved {REF_F} T={lg.shape[0]} {tf:.0f}s")
        return
    ref = torch.load(REF_F)["logits"]
    kl, agree = per_pos(ref, lg)
    res = {
        "config": cfg_name,
        "spec": {k: (str(v) if not isinstance(v, (int, float, str, bool)) else v) for k, v in cfg.items()},
        "wall_s": round(time.time() - t0, 1),
        "stats": all_stats(kl, agree, d["role"], d["section"]),
    }
    if os.path.exists(ROUTE_F):
        rr = torch.load(ROUTE_F)
        # (token, layer) pairs whose routed expert SET differs from the fp32 reference's (before any forcing)
        dd = torch.stack(
            [(rr[li].long().sort(-1).values != m.routes[li].long().sort(-1).values).any(-1) for li in sorted(rr)]
        )  # [L, T]
        res["route_set_changed_frac"] = float(dd.float().mean())
        res["tokens_with_any_route_change_frac"] = float(dd.any(0).float().mean())
        first = dd.float().argmax(0)[dd.any(0)]
        res["first_route_change_layer_median"] = float(first.float().median()) if first.numel() else None
    os.makedirs(RUN_D, exist_ok=True)
    os.makedirs(LOG_D, exist_ok=True)
    torch.save({"logits": lg.half(), "kl": kl, "agree": agree}, f"{RUN_D}/{cfg_name}.pt")
    json.dump(res, open(f"{LOG_D}/{cfg_name}.json", "w"), indent=1)
    h = res["stats"]["headline"]
    print(
        f"[{cfg_name}] KL mean {h['kl_mean']:.4f} p95 {h['kl_p95']:.4f} top1 {h['top1']:.4f} n={h['n']} "
        f"({res['wall_s']:.0f}s)"
    )


def report():
    rows = {}
    for f in sorted(os.listdir(LOG_D)):
        if f.endswith(".json"):
            r = json.load(open(os.path.join(LOG_D, f)))
            rows[r["config"]] = r
    d = torch.load(TOK_F)
    # per-position KL correlation with a reference noise run (do the same positions blow up?)
    kls = {k: torch.load(f"{RUN_D}/{k}.pt")["kl"] for k in rows}
    corr = {}
    base = "n_hc_noise1e-3"
    if base in kls:
        for k, v in kls.items():
            a, b = kls[base][:-1].double(), v[:-1].double()
            corr[k] = float(torch.corrcoef(torch.stack([a.log1p(), b.log1p()]))[0, 1])
    out = {"tokens": d["counts"], "configs": rows, "spearmanish_corr_log1p_kl_vs_" + base: corr}
    if os.path.exists(OUT_JSON):
        old = json.load(open(OUT_JSON))
        for k in ("start_utc", "end_utc", "notes"):
            if k in old:
                out[k] = old[k]
    json.dump(out, open(OUT_JSON, "w"), indent=1)
    cols = ["headline", "b0_255", "b256_511", "b512p", "assistant", "prompt", "tool_output"]
    print("config | " + " | ".join(cols) + "   (KL mean / p95 / top1)")
    for k, r in rows.items():
        s = r["stats"]
        cells = []
        for c in cols:
            x = s.get(c)
            cells.append("-" if x is None else f"{x['kl_mean']:.4f}/{x['kl_p95']:.3f}/{100 * x['top1']:.1f}")
        sec = " ".join(f"{s[q]['kl_mean']:.4f}" for q in ("sec_science", "sec_code", "sec_agentic"))
        print(
            f"{k} | " + " | ".join(cells) + f" | ci95 {s['headline']['kl_mean_ci95'][0]:.4f}-"
            f"{s['headline']['kl_mean_ci95'][1]:.4f} | corr {corr.get(k, float('nan')):.2f}"
            f" | route_chg {r.get('route_set_changed_frac', float('nan')):.3f}"
            f" | sci/code/agent KL {sec}"
        )


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "run":
        run(sys.argv[2])
    elif cmd == "report":
        report()
    else:
        raise SystemExit(__doc__)
