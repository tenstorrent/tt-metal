"""Whole model, TT vs TT: NEMOCHONK_MQA_SEL32 on vs off (lead: no fp32 model reference; decides the SEL32 default).

Teacher-forced on one long natural text (tt-metal tech_reports markdown without table rows, local, tokenized with the checkpoint's
tekken.json): prompts = prefixes of the text ending at LENS, each prefilled as served (chunks of 8192, the server's
max_num_batched_tokens), last-position logits, then teacher-forced traced decode steps (the text's next tokens fed,
logits every step: DEC_LONG steps after the 32768 prompt, DEC steps after the others). Per prompt: off, then on
(same slot, prefill from 0 rewrites the state). KL(on || off) of the softmaxes and top-1 agreement, per position
bucket (prefill rows and decode rows separately and together).
Decision (lead): KL mean < ~1e-4 and top-1 > 99.5 % -> keep bf16 selection; else SEL32 becomes the default.
Needs NEMOCHONK_MQA_FP8IDX=1 and NEMOCHONK_MQA_SEL32=1 at start (loads the SEL32 weights); toggled per run here.
Run (snapjob): python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill.test_sel32_model
"""
import glob
import os
import sys
import time

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.common import close_mesh, heartbeat, open_mesh
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.generator import NemoGenerator
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill import sel32 as SEL

CHUNK = 8192
LENS = [1024, 2047, 2600, 3500, 4096, 5000, 6500, 8192, 9300, 11000, 12288, 14000, 16384, 18500, 21000, 24576, 26000,
        29000, 32768]
DEC, DEC_LONG = 12, 100
BUCKETS = [(0, 2048), (2048, 4096), (4096, 8192), (8192, 16384), (16384, 32768), (32768, 65536)]


def text_ids(n):
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tk = MistralTokenizer.from_file(os.path.join(ckpt.CKPT, "tekken.json")).instruct_tokenizer.tokenizer
    root = os.path.join(os.environ.get("TT_METAL_HOME", "/home/ttuser/bringup-nemochonk-claude/tt-metal"),
                        "tech_reports")
    files = sorted(glob.glob(os.path.join(root, "**", "*.md"), recursive=True))
    text = ""
    for f in files:
        with open(f, errors="ignore") as fh:  # prose and code: markdown table rows dropped (number-dense)
            text += "\n".join(ln for ln in fh.read().split("\n") if not ln.lstrip().startswith("|")) + "\n\n"
        if len(text) > 6 * n:
            break
    ids = tk.encode(text, bos=True, eos=False)
    assert len(ids) >= n, (len(ids), n, len(files))
    return torch.tensor(ids[:n], dtype=torch.int64).reshape(1, -1)


def run_prompt(g, ids, L, ndec, pt):
    """-> list of (position, logits fp32 [V]) : the prefill's last row (position L-1), then ndec decode rows."""
    out = []
    s = 0
    while s < L:
        e = min(L, s + CHUNK)
        g.prefill(ids, [s], [e], [0], pt, [e == L])
        s = e
    out.append((L - 1, g.read_logits_rows([0])[0].float().clone()))
    for k in range(ndec):
        p = L + k  # feed the text's token at p, logits predict p + 1
        g.refresh_inputs(torch.tensor([int(ids[0, p])], dtype=torch.int32), torch.tensor([p], dtype=torch.int32),
                         pt[:, : g.W])
        g.decode(sample=False)
        out.append((p, g.read_logits_rows([0])[0].float().clone()))
    return out


def main():
    assert os.environ.get("NEMOCHONK_MQA_SEL32", "0") != "0" and os.environ.get("NEMOCHONK_MQA_FP8IDX", "0") != "0"
    need = max(LENS) + DEC_LONG + 1
    ids = text_ids(need)
    print(f"TEXT {ids.shape[1]} tokens", flush=True)
    mesh = open_mesh()
    rows = []  # (position, kind, kl, top1 equal, top1 off == text, top1 on == text)
    try:
        with heartbeat("sel32_model"):
            g = NemoGenerator(mesh, max_batch=1, max_seq_len=65536)
            g.allocate_caches(320)
            g.prepare_traces()
            pt = torch.arange(0, 320, dtype=torch.int32).reshape(1, -1)
            g.set_sampling(top_k=1, top_p=0.0, temperature=0.0, seed=0)
            for L in LENS:
                nd = DEC_LONG if L == max(LENS) else DEC
                res, tm = {}, {}
                stats = {}
                for mode in ("0", "1"):
                    os.environ["NEMOCHONK_MQA_SEL32"] = mode
                    SEL.STATS = {} if mode == "1" else None
                    t = time.perf_counter()
                    res[mode] = run_prompt(g, ids, L, nd, pt)
                    tm[mode] = time.perf_counter() - t
                    if mode == "1":
                        stats = dict(SEL.STATS)
                SEL.STATS = None
                kls = []
                for (p, lo), (p1, ln) in zip(res["0"], res["1"]):
                    assert p == p1
                    a, b = torch.log_softmax(ln, -1), torch.log_softmax(lo, -1)
                    kl = float((a.exp() * (a - b)).sum())
                    nxt = int(ids[0, p + 1])
                    rows.append((p, "prefill" if p == L - 1 else "decode", kl, int(lo.argmax()) == int(ln.argmax()),
                                 int(lo.argmax()) == nxt, int(ln.argmax()) == nxt))
                    kls.append(kl)
                print(f"PROMPT {L}: prefill row KL {kls[0]:.3e} top1 {'=' if rows[-len(kls)][3] else '!='}; decode "
                      f"{nd} rows KL mean {sum(kls[1:]) / max(1, nd):.3e} max {max(kls[1:] or [0]):.3e}; time off "
                      f"{tm['0']:.1f} s on {tm['1']:.1f} s; SEL32 counters {stats}", flush=True)
    finally:
        os.environ["NEMOCHONK_MQA_SEL32"] = "1"
        close_mesh(mesh)

    def summ(sel, name):
        if not sel:
            return
        kl = torch.tensor([r[2] for r in sel])
        t1 = sum(r[3] for r in sel) / len(sel)
        acc0 = sum(r[4] for r in sel) / len(sel)
        acc1 = sum(r[5] for r in sel) / len(sel)
        print(f"KL {name}: n {len(sel)} mean {kl.mean():.3e} p95 {kl.quantile(0.95):.3e} max {kl.max():.3e} top1 "
              f"agree {100 * t1:.2f} %; next-token acc off {100 * acc0:.2f} % on {100 * acc1:.2f} %", flush=True)

    for lo, hi in BUCKETS:
        for kind in ("prefill", "decode", None):
            summ([r for r in rows if lo <= r[0] < hi and (kind is None or r[1] == kind)],
                 f"[{lo},{hi}) {kind or 'all'}")
    summ(rows, "all")
    summ([r for r in rows if r[0] >= 2048], "past 2048")
    past = [r for r in rows if r[0] >= 2048]
    klm = sum(r[2] for r in past) / max(1, len(past))
    t1 = sum(r[3] for r in past) / max(1, len(past))
    keep_bf16 = klm < 1e-4 and t1 > 0.995
    print(f"DECISION past 2048: KL mean {klm:.3e} top1 agree {100 * t1:.2f} % -> "
          f"{'keep bf16 selection' if keep_bf16 else 'SEL32 default (accuracy fix)'}", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
