"""Task 1859: one module group of the Flash transformer in bf16, everything else fp32 (CPU, the authors' code).

Used by ref1859.py. apply(model, groups, say) takes the model loaded in fp32 (the checkpoint itself is bf16, so a
group cast back to bf16 loses nothing in its weights: only its arithmetic changes).

Groups:
  t   time_embedder, endpoint_time_embedder
  nr  norm1 and norm2 of each block (RMSNorm)
  nm  adaln_proj of each block and the scale/shift arithmetic after each norm (the two gates are made here too)
  no  norm_out (its RMSNorm, its linear, its scale/shift)
  n   nr + nm + no
  a   attn of each block (to_q/to_k/to_v or to_qkv, norm_q, norm_k, the attention, to_out)
  f   ff of each block
  p   proj_out
  c   context_embedder, token_refiner
  i   proj_in, audio_proj_in, audio_proj_out
  r   the residual stream: the packed sequence and both residual adds of each block (not a module group; it is what
      the all-bf16 run has beyond n + a + f + c)
"n,a,f,c,r" is the set the natively bf16 run has; no group at all must give the fp32 run bit for bit.
"""
import torch
from torch import nn

BF, FP = torch.bfloat16, torch.float32
KNOWN = ("t", "n", "nr", "nm", "no", "a", "f", "p", "c", "i", "r")


class InBf16(nn.Module):
    """A projection in bf16 whose callers still see an fp32 module (they cast its input by its first parameter)."""

    def __init__(self, inner):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1, dtype=FP), requires_grad=False)  # first parameter: fp32
        self.inner = inner.to(BF)

    def forward(self, x):
        return self.inner(x.to(BF)).to(FP)


def make_forward(block, NR, NM, A, F, R):
    """The block forward of diffusers' transformer_minimax_h3.py with a dtype per segment."""

    def forward(hidden_states, temb, adaln_indices, rotary_emb, attention_mask=None):
        h = hidden_states.to(R)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(temb)

        residual = h
        n = block.norm1(h.to(NR)).to(NM)
        n = n * (1.0 + scale_msa.index_select(0, adaln_indices)) + shift_msa.index_select(0, adaln_indices)
        attn_output = block.attn(n.to(A), rotary_emb, attention_mask)
        h = residual + gate_msa.index_select(0, adaln_indices).to(R) * attn_output.to(R)

        residual = h
        n = block.norm2(h.to(NR)).to(NM)
        n = n * (1.0 + scale_mlp.index_select(0, adaln_indices)) + shift_mlp.index_select(0, adaln_indices)
        ff_output = block.ff(n.to(F))
        h = residual + gate_mlp.index_select(0, adaln_indices).to(R) * ff_output.to(R)
        return h

    return forward


def apply(model, groups, say):
    g = set(groups)
    if g - set(KNOWN):
        raise SystemExit(f"--bf16-group: unknown {sorted(g - set(KNOWN))}; known {KNOWN}")
    if "n" in g:
        g |= {"nr", "nm", "no"}
    if next(model.parameters()).dtype != FP:
        raise SystemExit("--bf16-group needs the transformer loaded in float32")

    def dt(key):
        return BF if key in g else FP

    NR, NM, A, F, R = dt("nr"), dt("nm"), dt("a"), dt("f"), dt("r")
    if "t" in g:
        model.time_embedder.to(BF)
        model.endpoint_time_embedder.to(BF)
    if "c" in g:
        model.context_embedder.to(BF)
        model.token_refiner.to(BF)
    # the refiner's output sets the dtype of the packed sequence (text_embeds.new_zeros)
    model.token_refiner.register_forward_hook(lambda module, args, output: output.to(R))
    if "no" in g:
        model.norm_out.to(BF)

    def norm_out_input(module, args, kwargs):  # norm_out does not cast its input itself
        d = next(module.parameters()).dtype
        if args:
            return (args[0].to(d),) + tuple(args[1:]), kwargs
        kwargs = dict(kwargs)
        kwargs["hidden_states"] = kwargs["hidden_states"].to(d)
        return args, kwargs

    model.norm_out.register_forward_pre_hook(norm_out_input, with_kwargs=True)
    if "p" in g:
        model.proj_out = InBf16(model.proj_out)
    if "i" in g:
        model.proj_in = InBf16(model.proj_in)
        model.audio_proj_in = InBf16(model.audio_proj_in)
        model.audio_proj_out = InBf16(model.audio_proj_out)

    patched = dropped = 0
    for block in model.transformer_blocks:
        if not hasattr(block, "attn"):  # DroppedBlock: identity
            dropped += 1
            continue
        if NR is BF:
            block.norm1.to(BF)
            block.norm2.to(BF)
        if NM is BF:
            block.adaln_proj.to(BF)
        if A is BF:
            block.attn.to(BF)
        if F is BF:
            block.ff.to(BF)
        block.forward = make_forward(block, NR, NM, A, F, R)
        patched += 1

    count = {"bf16": 0, "fp32": 0}
    for p in model.parameters():
        count["bf16" if p.dtype == BF else "fp32"] += p.numel()
    tops = {name: str(next(child.parameters()).dtype).replace("torch.", "")
            for name, child in model.named_children() if any(True for _ in child.parameters())}
    say(f"bisect1859: groups {sorted(g) or 'none'}; blocks patched {patched}, dropped {dropped}; "
        f"segment dtypes norm {NR} modulation {NM} attn {A} ff {F} residual {R}; "
        f"parameters in bf16 {count['bf16'] / 1e9:.3f} B, in fp32 {count['fp32'] / 1e9:.3f} B; "
        f"first parameter of each top module {tops}")
