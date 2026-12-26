# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""drafter.py against installed code, on random features of 2300 tokens (past the window) and two blocks:

1. the whole forward with the convolutions switched to identity == transformers' MuseGlimmerAssistantModel (DFlash without
   convolutions; one start per call, as its cache works);
2. the grouped convolution and the selector's scores == vLLM's qwen3_dflash2 functions (its torch path).
"""

import ast
import sys
import sysconfig
from pathlib import Path

import drafter as D
import model as ref
import torch
from transformers.models.muse_glimmer_assistant import MuseGlimmerAssistantConfig, MuseGlimmerAssistantModel


@torch.no_grad()
def main():
    torch.set_num_threads(ref.THREADS)
    torch.manual_seed(0)
    d = D.Drafter(ref.Weights())
    feats = torch.randn(2300, 5 * 6656)
    ids = torch.randint(0, 200000, (2301,))
    starts = torch.tensor([700, 2300])
    kept = dict(d.w)
    for i in range(D.LAYERS):
        for c in ("attention_conv", "mlp_conv"):
            base = torch.zeros(2, 2, 6656)
            base[:, 0] = 1
            d.w[f"layers.{i}.{c}.base_kernel"] = base
            d.w[f"layers.{i}.{c}.kernel_projection"] = torch.zeros(1664, 6656)
    mine = d.block(ids[starts], starts, 16, d.context(feats))
    # HF's window is one position longer (distance <= sliding_window); vLLM's and ours is < window
    hf = MuseGlimmerAssistantModel._from_config(
        MuseGlimmerAssistantConfig(sliding_window=D.WINDOW - 1), attn_implementation="eager", dtype=torch.float32
    ).eval()
    names = {"encoder.fc.weight": "fc", "encoder.output_norm_enc.weight": "hidden_norm"}
    sd = {n: d.w[names.get(n, n.removesuffix(".weight"))] for n in hf.state_dict()}
    hf.load_state_dict(sd)
    for b, s in enumerate(starts.tolist()):
        x = torch.full((1, 16), D.MASK)
        x[0, 0] = ids[s]
        y = hf(
            noise_embeds=d.emb[x].float(),
            context_hidden_states=feats[None, :s],
            position_ids=torch.arange(s + 16)[None],
            attention_mask=torch.ones(1, s + 16, dtype=torch.long),
            past_key_values=cache(hf.config, s),
        ).last_hidden_state[0, 1:]
        print(f"start {s}: max diff {(y - mine[b]).abs().max():.2e}, rel {(y - mine[b]).norm() / y.norm():.2e}")
    d.w = kept

    _grouped_conv, _score_edges = vllm_functions("_grouped_conv", "_score_edges")
    x, base = torch.randn(2, 16, 6656), d.w["layers.0.mlp_conv.base_kernel"][1]
    delta = ref.matmul_t(x.flatten(0, 1), d.w["layers.0.mlp_conv.kernel_projection"]).view(2, 16, 2, 2, 416)[:, :, 1]
    y = _grouped_conv(x.flatten(0, 1), delta.flatten(0, 1), base, 16, 416, 16, 2).view(2, 16, -1)
    print(f"conv: max diff {(y - D.conv(x, delta, base)).abs().max():.2e}")
    h = torch.randn(2, 15, 6656)
    cand, raw, sc = d.select(h, ids[starts], scaled=None)
    S = "candidate_selector."
    g = ref.matmul_t(h.flatten(0, 1), d.w[S + "hidden_projection"]).view(2, 15, -1)
    y = _score_edges(d.w[S + "predecessor_codebook"], d.w[S + "successor_codebook"], cand, raw, g, ids[starts], D.TOPK)
    print(f"selector: max diff {(y - sc[False]).abs().max():.2e} of {y.abs().max():.1f}")
    assert not {"ttnn", "vllm"} & set(sys.modules)


def vllm_functions(*names):
    """These functions out of the file's source. Never import vllm here: in python_env its TT plugin imports ttnn, and this
    folder is CPU only."""
    f = Path(sysconfig.get_paths()["purelib"]) / "vllm/model_executor/models/qwen3_dflash2.py"
    body = [n for n in ast.parse(f.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    env = {"torch": torch, "F": torch.nn.functional}
    exec(compile(ast.Module(body, []), str(f), "exec"), env)
    return [env[n] for n in names]


def cache(config, n):
    from transformers.cache_utils import DFlashCache

    c = DFlashCache(config=config)
    c.activate_past_recording()
    c.set_previous_accepted_tokens(n)
    return c


if __name__ == "__main__":
    main()
