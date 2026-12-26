# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Per-layer fp32 goldens (safetensors). See README.md for the keys.

python goldens.py --out /home/ttuser/bringup-muse-opus56/work/ref/goldens [--layers 0,1,2,3,7,27,51]
"""

import argparse
import json
from pathlib import Path

import model as ref
import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

QUESTION = (
    "A sealed container holds 2.0 mol of an ideal monatomic gas at 300 K. It expands reversibly and adiabatically "
    "to twice its volume. What is the final temperature, and how much work does the gas do?"
)
REASONING = (
    "Reversible adiabatic process: T V^(gamma-1) = const. For a monatomic gas gamma = 5/3, so gamma - 1 = 2/3.\n\n"
    "T2 = 300 * (1/2)^(2/3) = 300 * 0.62996 = 188.99 K.\n\nWork done by the gas = -Delta U = n Cv (T1 - T2) = "
    "2.0 * 1.5 * 8.314 * (300 - 188.99) = 24.942 * 111.01 = 2768.8 J.\n\nSo about 2.77 kJ. Let me double-check the "
    "exponent: ln(0.5) = -0.6931, times 0.6667 = -0.4621, exp = 0.6300. Yes.\n\nThe user asks for both the "
    "temperature and the work, so I give both with the formula."
)


def texts(tok):
    kw = dict(tokenize=False, current_date="2026-12-25")
    msgs = [{"role": "user", "content": QUESTION}]
    msgs.append({"role": "assistant", "reasoning_content": REASONING, "content": "T2 = 189 K and W = 2.77 kJ."})
    short = tok.apply_chat_template(msgs, **kw)
    code = Path(json.__file__).with_name("decoder.py").read_text()
    msgs = [{"role": "user", "content": "Review this module and explain how the scanner handles errors.\n\n" + code}]
    long = tok.apply_chat_template(msgs, add_generation_prompt=True, **kw)
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    s, l = enc(short), enc(long)
    return {"short": s[-256:] if len(s) > 256 else s, "long": l[:3008]}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/home/ttuser/bringup-muse-opus56/work/ref/goldens")
    p.add_argument("--layers", default="0,1,2,3,7,27,51")
    a = p.parse_args()
    torch.set_num_threads(ref.THREADS)
    keep = [int(x) for x in a.layers.split(",")]
    tok = AutoTokenizer.from_pretrained(ref.snapshot_dir())
    W = ref.Weights()
    T = texts(tok)
    out = Path(a.out)
    xs, common = {}, {}
    for name, ids in T.items():
        (out / name).mkdir(parents=True, exist_ok=True)
        ids = torch.tensor(ids)
        xs[name] = W.embed(ids)
        common[name] = {"ids": ids, "embedding": xs[name]}
        (out / name / "text.txt").write_text(tok.decode(ids))
        print(name, len(ids), "tokens")
    inputs = []
    for i in range(ref.CFG.n_layers):
        w = W.layer(i)
        inputs.append(xs["short"])
        for name in xs:
            tap = {} if i in keep else None
            xs[name], _ = ref.decoder_layer(xs[name], w, i, tap=tap)
            if tap is not None:
                if name == "long":
                    tap.pop("ffn_gate"), tap.pop("ffn_up")
                # attention output: [T, 32*128], heads concatenated; q [32, T, 128], k/v [2, T, 128]
                save_file(
                    {k: v.contiguous().clone() for k, v in tap.items()}, str(out / name / f"layer_{i:02d}.safetensors")
                )
        print("layer", i, flush=True)
    save_file({"layer_inputs": torch.stack(inputs)}, str(out / "short" / "all_layer_inputs.safetensors"))
    nw, head = W.final_norm(), W.lm_head()
    for name, h in xs.items():
        raw = ref.raw_logits(h, nw, head)
        c = common[name] | {"last_hidden": h, "final_norm": ref.rms(h, ref.CFG.eps) * nw, "logits_raw": raw}
        c["logits"] = ref.softcap(raw)
        if name == "long":  # full-vocab logits only for the last 512 positions
            c["logits_raw"], c["logits"] = raw[-512:].clone(), c["logits"][-512:].clone()
        save_file({k: v.contiguous() for k, v in c.items()}, str(out / name / "common.safetensors"))
        lp = ref.softcap(raw).log_softmax(-1)[:-1]
        print(name, "NLL", -lp.gather(1, common[name]["ids"][1:, None]).mean().item())


if __name__ == "__main__":
    main()
