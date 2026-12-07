"""fp32 teacher-forced next-token logits for the accuracy cases (layer-streamed CPU reference).

  python -m models.autoports.qwen_qwen4_35b_a3b.reference.accuracy.make_reference reasoning code agentic long

Output /home/ubuntu/bringup/ref/accuracy/<case>.pt:
  token_ids   int64 [N]       the whole text
  categories  uint8 [N]       0 system, 1 user, 2 assistant (model-written), 3 tool output, 4 scaffold
  positions   int64 [M]       positions p whose logits are stored: logits[j] = next-token logits after token_ids[p]
  target_ids  int64 [M]       token_ids[p + 1]
  scored      bool  [M]       target is system/user/assistant text (tool output and role/scaffold tokens excluded)
  logits      fp16  [M, V]    full-vocabulary fp32-reference logits (rounded to fp16)
  ref_nll     float32 [M]     fp32 NLL of the target under the reference (sanity)
Case `long`: 32768-token prompt + 300 model-written tokens; stored positions = the 300 positions predicting the
response (last positions) plus 256 evenly spaced earlier positions from 2048 up (scored = user text there).
Case `long2`: the same shape on a second text (texts.long2_chat: pydantic / rich modules + the port's own greedy
response, frozen in reference/data/long2_response.json); every response position is stored.
  --phase prompt (before the response exists): run the 32768-token prompt only, keep each layer's state and the
  logits at the stored prompt positions in <out>/<case>_prompt_state/; --phase resume: extend those states over the
  response only (no recompute of the prompt) and write <case>.pt as a whole-text run would.
A TT logits file has the same keys (token_ids, positions, logits; others optional).
Case `long131` (run_spec accuracy_long): texts.long131_prompt (131200 tokens, huggingface_hub download path + hf_api)
+ the port's greedy response (texts.LONG131_RESPONSE, tools/acc131k.py gen); stored = every response
position (all >= 131072) + 256 prompt positions evenly spaced over 32768 .. 131198.
Timings per (layer, chunk) are written to <case>.timing.json for extrapolation to longer contexts.
"""

import argparse
import json
import os
import time

from ..common import OUT, assert_no_ttnn, setup_torch

torch = setup_torch()

from .. import model as M  # noqa: E402
from .. import texts  # noqa: E402
from ..weights import Checkpoint  # noqa: E402

LONG_PROMPT, LONG_RESP, LONG_SAMPLES = 32768, 300, 256
LONG_CASES = ("long", "long2", "long3", "long131")
# per long case: (prompt tokens, first sampled prompt position)
LONG_SPEC = {"long": (LONG_PROMPT, 2048), "long2": (LONG_PROMPT, 2048), "long3": (LONG_PROMPT, 2048),
             "long131": (texts.LONG131_N, 32768)}  # fmt: skip


def long_early(name="long"):
    P, lo = LONG_SPEC[name]
    return torch.linspace(lo, P - 2, LONG_SAMPLES).long().unique()


def case_tokens(name):
    if name == "long":
        ids, cats = texts.long_chat(LONG_PROMPT, LONG_RESP)
    elif name == "long2":
        ids, cats = texts.long2_chat(LONG_PROMPT)
    elif name == "long3":
        ids, cats = texts.long3_chat(LONG_PROMPT)
    elif name == "long131":
        ids, cats = texts.long131_chat()
    else:
        ids, cats = texts.ACCURACY_CASES[name]()
    ids, cats = torch.tensor(ids), torch.tensor(cats, dtype=torch.uint8)
    N = len(ids)
    scored_cat = (cats == 0) | (cats == 1) | (cats == 2)
    if name in LONG_CASES:
        last = torch.arange(LONG_SPEC[name][0] - 1, N - 1)
        positions = torch.cat([long_early(name), last])
    else:
        positions = torch.arange(N - 1)
    scored = scored_cat[positions + 1]
    if name not in LONG_CASES:  # drop positions that never get scored to keep files small
        keep = scored
        positions, scored = positions[keep], scored[keep]
    return ids, cats, positions, scored


def run(name, chunk, phase="all"):
    """phase all: the whole text; prompt / resume (long cases): see the module docstring"""
    sdir = f"{OUT}/accuracy/{name}_prompt_state"
    P0 = 0  # first position this run computes
    if phase == "prompt":
        assert name in LONG_CASES
        ids, _ = (texts.long2_prompt(LONG_PROMPT) if name == "long2" else texts.long3_prompt(LONG_PROMPT)
                  if name == "long3" else texts.long131_prompt() if name == "long131"
                  else texts.long_chat(LONG_PROMPT, 0))  # fmt: skip
        ids = torch.tensor(ids)
        positions = torch.cat([long_early(name), torch.tensor([len(ids) - 1])])
        os.makedirs(sdir, exist_ok=True)
    else:
        ids, cats, positions, scored = case_tokens(name)
    N = len(ids)
    if phase == "resume":
        pre = torch.load(f"{sdir}/prompt.pt")
        P0 = len(pre["prompt_ids"])
        assert torch.equal(ids[:P0], pre["prompt_ids"]), "the prompt changed since --phase prompt"
        assert torch.equal(positions[positions < P0], pre["positions"])
    ckpt = Checkpoint()
    cfg = M.Cfg()
    table = ckpt.ngram_table()
    head = M.Head(cfg, ckpt)
    stream = head.embed_stream(ids[P0:])
    timing = {"N": N, "chunk": chunk, "phase": phase, "P0": P0, "layers": []}
    t0 = time.time()
    for L in range(cfg.num_layers):
        tl = time.time()
        W = ckpt.layer(L)
        t_load = time.time() - tl
        st, outs, chunks = (torch.load(f"{sdir}/L{L}.pt") if phase == "resume" else {}), [], []
        for s in range(P0, N, chunk):
            e = min(N, s + chunk)
            tc = time.time()
            outs.append(M.run_layer(cfg, L, W, stream[s - P0 : e - P0], ids[s:e], s, st, table))
            chunks.append([s, e, time.time() - tc])
        stream = torch.cat(outs)
        if phase == "prompt":
            torch.save(st, f"{sdir}/L{L}.pt")
        del outs, W, st
        timing["layers"].append({"layer": L, "type": cfg.layer_types[L], "load_s": t_load, "chunks": chunks})
        print(
            f"[{name}] layer {L} {cfg.layer_types[L]} {time.time() - tl:.0f}s (total {time.time() - t0:.0f}s)",
            flush=True,
        )
    th = time.time()
    logits = []
    mine = positions[positions >= P0]
    for i in range(0, len(mine), 512):
        x, _ = M.gated_residual(cfg, stream[mine[i : i + 512] - P0], head.W, "", None, inject=False)
        logits.append(torch.nn.functional.linear(x, head.lm_head))
    logits = torch.cat(logits)
    timing["head_s"] = time.time() - th
    timing["total_s"] = time.time() - t0
    if phase == "prompt":
        torch.save(dict(prompt_ids=ids, positions=positions, logits=logits, timing=timing), f"{sdir}/prompt.pt")
        print(f"[{name}] prompt state + {len(positions)} prompt-position logits in {sdir}, {timing['total_s']:.0f}s")
        assert_no_ttnn()
        return
    if phase == "resume":
        logits = torch.cat([pre["logits"], logits])
        timing["prompt_total_s"] = pre["timing"]["total_s"]
    nll = -torch.log_softmax(logits.double(), -1)[torch.arange(len(positions)), ids[positions + 1]].float()
    out = dict(
        token_ids=ids,
        categories=cats,
        positions=positions,
        target_ids=ids[positions + 1],
        scored=scored,
        logits=logits.half(),
        ref_nll=nll,
    )
    os.makedirs(f"{OUT}/accuracy", exist_ok=True)
    torch.save(out, f"{OUT}/accuracy/{name}.pt")
    json.dump(timing, open(f"{OUT}/accuracy/{name}.timing.json", "w"), indent=1)
    top1 = logits.argmax(-1) == ids[positions + 1]
    print(
        f"[{name}] N={N} stored={len(positions)} scored={int(scored.sum())} total {timing['total_s']:.0f}s; "
        f"fp32 ref NLL(scored)={nll[scored].mean():.3f} top1-vs-text(scored)={top1[scored].float().mean():.3f}"
    )
    assert_no_ttnn()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--chunk", type=int, default=0, help="prefill chunk (0: 8192 for long, whole text otherwise)")
    ap.add_argument(
        "--phase",
        default="all",
        choices=["all", "prompt", "resume", "skeleton"],
        help="long cases: see above; skeleton: <case>_skel.pt without logits",
    )
    a = ap.parse_args()
    for c in a.cases:
        if a.phase == "skeleton":  # positions / categories only (device runs before the logits exist)
            ids, cats, positions, scored = case_tokens(c)
            os.makedirs(f"{OUT}/accuracy", exist_ok=True)
            torch.save(dict(token_ids=ids, categories=cats, positions=positions, target_ids=ids[positions + 1],
                            scored=scored), f"{OUT}/accuracy/{c}_skel.pt")  # fmt: skip
            print(f"[{c}] skeleton {OUT}/accuracy/{c}_skel.pt: N={len(ids)} stored={len(positions)}")
            continue
        run(c, a.chunk or (8192 if c in LONG_CASES else 1 << 20), a.phase)
