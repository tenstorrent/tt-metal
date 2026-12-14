# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The host control of the drafter (spec hy4_specs/dfly2_device_spec.md sections 3.0, 5 and WP2): the reference
drafter (reference/dfly2.py) computing with the values the device stores, against the same drafter in fp32.

Device formats, each as fused/dfly2/weights.py stores it (pure torch; the BFP values equal ttnn's host packing of an
fp32 tensor bit for bit: fused/dfly2/tests/test_weights_host.py):

    attention   BFP8 of the right operands [in, out] the projection programs read: q_a, kv_a, gate, o_proj; q_b with
                q_a_layernorm's weight folded into it (the control's q_a_layernorm becomes ones); kv_b's key side as
                [nope, kv_lora] per head, its value side as [kv_lora, v] per head
    dense MLP   two BFP4 terms of gate, up, down (fused/moe layout.two_terms)
    halves      BFP8 of H'', G_h', U_h', D as [in, out] right operands
    tables      BF16
    norms, the fusion gate, the sinks: fp32 (runtime parameters)

    latent rows (WP5) the FP8 pack of the scratch rows a draft layer appends and its block's rows read back
                (``latent_pack``: the append's mode, "nearest" or "truncate" with the reader's latent_scale; the
                reader's flush of FP8 subnormals), through reference/dfly2.py forward_layers(latents=); the history
                rows as the store holds them are the caller's (fused/dfly2 section.py store_rows)
    x, z        (WP5) BF16 (``bf16``): x as the host feeds it, z as the hub takes it (``z_control``)
    A, B, c     (WP7) the correction as the device computes it (``device_halves``, ``device_step``): A and B from the
                32 chips' BF16 partials summed into the root's BF16 F and scaled by the BF16 z's own scalar (RS-stat on
                z, RS-scale) into BF16; m = silu(TG + A) * (TU + B) fp32 from BF16 inputs, BF16 (the hand-over); D m the
                same partial form; c = z + D m fp32; the step head's input bf16(c r(c)) (the head site with its norm's
                weight ones, fused/dfly2 correction.py)
    draft head  (WP7) the LM head stream the steps read (``head_values``): "bf16" the checkpoint's BF16 (the HEAD's
                stream), "bfp8" its BFP8 copy (EndsHead's head_stream(dtype=bfloat8_b): ttnn's host packing of the
                BF16 values, runs of 16 consecutive ids)

    keys        (WP5, spec section 10) ``key_bits``: the RoPE part of every key the draft layers' attention reads (the
                history rows and the block's own rows) cut toward zero to that many significant bits (``rope_cut``):
                the LoFi QK^T multiply reads K as its SrcA operand with 5 bits; the FP8 latent part (<= 4 bits) passes.
                ON (5) wherever the control stands for the device's draft section; None, the plain control (reported)

What it does not model: the device's arithmetic (accumulation order; of the multiplier's fidelity only the keys' cut,
``key_bits``: not the queries', not the other matmuls'), the BF16 of the sublayers' outputs between programs, our
picks against the reference's (U5). Spec section 5's ownership table.

WP2's proof against the fp32 reference (spec revision 3, ruling (c)) is ``tensor_bound`` / ``bound_failures``: a
tensor bound on random inputs (z PCC, c PCC with ``prev`` forced to the reference's ids, no differing id that the
logit margin does not explain); the free-running fraction of equal ids is reported only (``agreement`` too). The
id-agreement gate of 95 % is WP9's, on real rows. The scalar of the fusion and the correction is either the row's own 1 / RMS (the first form) or
one constant (the fallback of spec 3.4; on random rows its figure prices nothing: U15).
"""

from __future__ import annotations

import copy

import torch

from models.experimental.hy4_preview.reference import dfly2 as D

BITS = {"bfp8": 7, "bfp4": 3}


def bfp_values(t: torch.Tensor, fmt: str) -> torch.Tensor:
    """The values fp32 ``t`` takes in BFP8 / BFP4 tiles when ttnn packs it on the host, bit for bit: every run of 16
    consecutive elements of the last dim (a row of a tile face) shares the largest exponent of the run; an element's
    24-bit mantissa (hidden bit included) is shifted right by its exponent's distance to the shared one, which drops
    the shifted-out bits, and then rounded to 7 (BFP8) or 3 (BFP4) bits, to nearest, ties to even, and clamped
    (tt_metal/impl/data_format/blockfloat_common.cpp convert_u32_to_bfp). Zeros and denormals are 0. (The shift
    before the rounding is why this is not round-to-nearest of the value: an element just above a tie whose excess
    lies in the shifted-out bits rounds as a tie.)"""
    bits = BITS[fmt]
    assert t.shape[-1] % 16 == 0, tuple(t.shape)
    u = t.float().contiguous().reshape(*t.shape[:-1], -1, 16).view(torch.int32).long() & 0xFFFFFFFF
    exp = (u >> 23) & 0xFF
    negative = (u >> 31) == 1
    mantissa = torch.where(exp == 0, torch.zeros_like(u), (u & 0x7FFFFF) | (1 << 23))
    shared = exp.amax(-1, keepdim=True)
    mantissa = mantissa >> (shared - exp).clamp(max=63)
    shift = 24 - bits
    low = mantissa & ((1 << shift) - 1)
    q = mantissa >> shift
    tie = 1 << (shift - 1)
    q = q + ((low > tie) | ((low == tie) & ((q & 1) == 1))).long()
    q = q.clamp(max=2**bits - 1)
    value = q.double() * torch.exp2((shared - 127 + 1 - bits).double())
    return torch.where(negative, -value, value).float().reshape(t.shape)


def stored_right(w: torch.Tensor, fmt: str) -> torch.Tensor:
    """W [out, in] as stored in the tiles of its right operand W^T [in, out] (runs along the output columns)."""
    return bfp_values(w.t(), fmt).t()


def two_terms(w: torch.Tensor) -> torch.Tensor:
    """W [out, in] as two BFP4 terms of its right operand: q1 + BFP4(W - q1)."""
    q1 = stored_right(w, "bfp4")
    return q1 + stored_right(w - q1, "bfp4")


def bf16(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16).float()


# ---- the FP8 pack of the latent rows (spec section 5's table, WP5) -------------------------------------------------
LATENT, ROPE, SCALE_BLOCK = 512, 64, 128  # a store row: 4 power-of-two scales of 128 e4m3 values, then BF16 RoPE
E4M3_MAX, E4M3_MIN_NORMAL = 448.0, 2.0**-6


def e4m3(v: torch.Tensor, mode: str) -> torch.Tensor:
    """e4m3 values of ``v`` (already divided by its scale): "truncate" toward zero (the prefill stack's pack, the
    append's append="truncate"), "nearest" (append="nearest": the append adds half a step of the value's binade to
    its magnitude and the packer cuts, layer_attn/kernels/attn_append_compute.cpp calculate_e4m3_half_step, i.e.
    round half AWAY from zero; a BF16 value has 4 bits below e4m3's mantissa, so 1 in 16 is a tie); clamped at 448;
    the subnormal step 2^-9 below 2^-6. fused/layer_attn/tests/host_fp8_rows.py e4m3 (the host model the append's
    FP8 rows were measured against) is the same in "truncate" and differs at the ties in "nearest" (it rounds them
    to even); tests/test_section_host.py holds both."""
    a = v.abs().double()
    e = torch.floor(torch.log2(a.clamp(min=E4M3_MIN_NORMAL)))
    step = torch.where(a < E4M3_MIN_NORMAL, torch.full_like(a, 2.0**-9), 2.0 ** (e - 3))
    q = (torch.floor(a / step) if mode == "truncate" else torch.floor(a / step + 0.5)) * step
    return (torch.sign(v).double() * q.clamp(max=E4M3_MAX)).float()


def latent_pack(mode: str = "nearest", latent_scale=None, flush: bool = True):
    """The hook of reference/dfly2.py forward_layers(latents=): rows [n, 576] (k_pass 512 | k_rope 64) -> the values
    the draft layer's row reader takes back from the store: the BF16 input of the cast, 4 power-of-two scales a row
    (2^ceil(log2(amax / 448))), e4m3 in the append's ``mode``, BF16 RoPE (host_fp8_rows.store); ``flush``: an e4m3
    code below 2^-6 reads as 0 (the reader's unpacker holds no subnormals: sparse_mla tests/harness.py
    fp8_subnormal); ``latent_scale`` (append="truncate"): the factor the model folds into w_k and w_v
    (AttnLayer(latent_scale=)), i.e. on k_pass, not on the RoPE part."""
    assert mode in ("nearest", "truncate"), mode
    assert latent_scale is None or mode == "truncate", "latent_scale: the truncating pack's"

    def pack(rows: torch.Tensor) -> torch.Tensor:
        p = rows[..., :LATENT].float().to(torch.bfloat16).float()
        shape = p.shape
        p = p.reshape(-1, LATENT // SCALE_BLOCK, SCALE_BLOCK)
        amax = p.abs().amax(-1, keepdim=True).clamp(min=1e-4)
        scale = torch.pow(2.0, torch.ceil(torch.log2(amax / E4M3_MAX)))
        code = e4m3(p / scale, mode)
        if flush:
            code = torch.where(code.abs() < E4M3_MIN_NORMAL, torch.zeros_like(code), code)
        k_pass = (code * scale).reshape(shape)
        if latent_scale is not None:
            k_pass = k_pass * float(latent_scale)
        return torch.cat([k_pass, rows[..., LATENT:].float().to(torch.bfloat16).float()], dim=-1)

    return pack


# ---- the keys as the LoFi QK^T multiply reads them (spec section 10) -----------------------------------------------
KEY_BITS = 5  # LoFi: SrcA (K) bits 1..5 (fused/fidelity/GUIDE.md section 1)


def trunc_sig(x: torch.Tensor, bits: int) -> torch.Tensor:
    """``bits`` significant bits (the leading one included), toward zero; 0, inf, nan pass."""
    m, e = torch.frexp(x.double())
    m = torch.trunc(m * (1 << bits)) / (1 << bits)
    return torch.ldexp(m, e).to(x.dtype)


def rope_cut(rows: torch.Tensor, bits: int = KEY_BITS, latent: int = LATENT) -> torch.Tensor:
    """Store rows [.., latent + rope] (576: k_pass 512 | k_rope 64) with the BF16 RoPE part (cols latent ..) cut to
    ``bits`` significant bits toward zero, as the LoFi QK^T reads K; the e4m3 latent part has <= 4 significant bits
    and passes unchanged. A new tensor of ``rows``' dtype."""
    out = rows.clone()
    out[..., latent:] = trunc_sig(rows[..., latent:].float(), bits)
    return out


def z_control(model: D.Hy4Dfly2, x, positions, stores, indices, pack=None, count=None, record=None, key_bits=None):
    """z [W, hidden] of the draft layers on the device's inputs, as the device's section computes it (spec WP5 proof
    (1)): x as the host feeds it (BF16), the scratch rows through ``pack`` (latent_pack; None: as computed: the
    fp32 reference's form), the history rows ``stores`` as the store holds them (the caller's), z BF16 as the hub
    takes it. ``model``: control_model(..) (the stored formats) or the fp32 reference. ``stores`` are written into
    (pass copies). ``key_bits`` (spec section 10; None: the plain control): the RoPE part of the history rows and of
    the block's own rows (behind ``pack``) cut toward zero to that many significant bits (``rope_cut``) -- the keys
    as the device's LoFi QK^T reads them; ``stores`` are then cut into copies and not written."""
    if key_bits is not None:
        latent = model.cfg.attention.kv_lora_rank
        stores = [rope_cut(s, key_bits, latent) for s in stores]
        inner = pack if pack is not None else (lambda rows: rows)
        pack = lambda rows: rope_cut(inner(rows), key_bits, latent)
    with torch.no_grad():
        z = model.forward_layers(
            bf16(x), torch.as_tensor(positions), stores, indices, latents=pack, count=count, record=record
        )
    return bf16(z)


def control_attention(a, c) -> None:
    """Round one attention module (reference/attention.py Hy4Attention, config ``c``) in place to its stored values."""
    with torch.no_grad():
        a.q_b_proj.copy_(stored_right(a.q_b_proj * a.q_a_layernorm[None, :], "bfp8"))
        a.q_a_layernorm.fill_(1.0)
        for p in (a.q_a_proj, a.kv_a_proj_with_mqa, a.linear_gate, a.o_proj):
            p.copy_(stored_right(p, "bfp8"))
        kv_b = a.kv_b_proj.view(c.num_heads, c.kv_b_head_dim, c.kv_lora_rank)
        key, value = kv_b[:, : c.qk_nope_head_dim], kv_b[:, c.qk_nope_head_dim :]
        key.copy_(bfp_values(key, "bfp8"))  # [nope, kv_lora] per head: runs along kv_lora
        value.copy_(bfp_values(value.transpose(1, 2), "bfp8").transpose(1, 2))  # [kv_lora, v] per head


def control_model(model: D.Hy4Dfly2) -> D.Hy4Dfly2:
    """A copy of the drafter whose five layers compute with the stored values (the module docstring). Its fusion and
    correction modules are not the device's form: use ``control_folded`` for them."""
    out = copy.deepcopy(model)
    with torch.no_grad():
        for layer in out.layers:
            control_attention(layer.self_attn, model.cfg.attention)
            for p in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj):
                p.copy_(two_terms(p))
    return out


def control_folded(model: D.Hy4Dfly2, embedding: torch.Tensor, fusion_scalar=None, correction_scalar=None) -> D.Folded:
    """The fusion and the correction in the device's form with the stored values: tables BF16 of the fp32 function,
    the four halves BFP8 with no scalar folded in. ``*_scalar``: None, the row's own 1 / RMS; a float, one constant."""
    folded = D.Folded(model, embedding, fusion_scalar, correction_scalar, tables=bf16)
    folded.H2 = stored_right(folded.H2, "bfp8")
    folded.Gh = stored_right(folded.Gh, "bfp8")
    folded.Uh = stored_right(folded.Uh, "bfp8")
    folded.D = stored_right(folded.D, "bfp8")
    return folded


def random_block(cfg: D.Dfly2Config, g: torch.Generator, anchor: int, hidden_scale: float = 1.0):
    """Random inputs of one block at ``anchor``: (bonus, hidden [d], stores [5 x [anchor + W, latent]], picks)."""
    W = cfg.block_size
    latent = cfg.attention.latent_dim
    stores = []
    for _ in range(cfg.num_layers):
        s = torch.full((anchor + W, latent), float("nan"))
        s[:anchor] = torch.randn(anchor, latent, generator=g)
        stores.append(s)
    k = min(cfg.target_index_topk, anchor)
    picks = [torch.randperm(anchor, generator=g)[:k] for _ in range(cfg.num_layers)]
    bonus = int(torch.randint(0, cfg.vocab_size, (1,), generator=g))
    hidden = hidden_scale * torch.randn(cfg.hidden_size, generator=g)
    return bonus, hidden, stores, picks


def agreement(
    model: D.Hy4Dfly2,
    embedding: torch.Tensor,
    lm_head: torch.Tensor,
    blocks: int = 32,
    anchors=(40, 400),
    hidden_scale: float = 1.0,
    seed: int = 0,
) -> dict:
    """Draft ids of the control against the fp32 reference on ``blocks`` random blocks, slot by slot: the control
    with the row's own scalar ("own") and with one constant for each of the two scalars ("const": the means of the
    reference's r(h) and r(z) over the same blocks). Returns the fractions of equal slots and the constants."""
    cfg = model.cfg
    n = cfg.num_speculative_tokens
    control = control_model(model)
    own = control_folded(model, embedding)
    g = torch.Generator().manual_seed(seed)
    inputs = []
    for _ in range(blocks):
        anchor = int(torch.randint(anchors[0], anchors[1] + 1, (1,), generator=g))
        inputs.append((anchor, *random_block(cfg, g, anchor, hidden_scale)))
    ref, rh, rz = [], [], []
    for anchor, bonus, hidden, stores, picks in inputs:
        rec = {}
        ref.append(
            model.draft_block(embedding, lm_head, bonus, hidden, anchor, [s.clone() for s in stores], picks, record=rec)
        )
        rh.append(D.row_scale(hidden[None])[0])
        rz.append(D.row_scale(rec["z"][1:]))
    fusion_constant, correction_constant = float(torch.stack(rh).mean()), float(torch.cat(rz).mean())
    const = control_folded(model, embedding, fusion_constant, correction_constant)

    def run(folded):
        equal = torch.zeros(n)
        for (anchor, bonus, hidden, stores, picks), want in zip(inputs, ref):
            got = control.draft_block(
                embedding, lm_head, bonus, hidden, anchor, [s.clone() for s in stores], picks, folded=folded
            )
            equal += torch.tensor([float(a == b) for a, b in zip(got, want)])
        return equal / blocks

    by_slot_own, by_slot_const = run(own), run(const)
    return {
        "blocks": blocks,
        "slots": blocks * n,
        "own": float(by_slot_own.mean()),
        "const": float(by_slot_const.mean()),
        "own_by_slot": [round(float(v), 4) for v in by_slot_own],
        "const_by_slot": [round(float(v), 4) for v in by_slot_const],
        "fusion_constant": fusion_constant,
        "correction_constant": correction_constant,
    }


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()).clamp(min=1e-300))


def tensor_bound(
    model: D.Hy4Dfly2,
    embedding: torch.Tensor,
    lm_head: torch.Tensor,
    blocks: int = 12,
    anchors=(40, 400),
    hidden_scale: float = 1.0,
    seed: int = 0,
) -> dict:
    """WP2's proof (spec revision 3, section 6 row WP2; ruling (c)): the control against the fp32 reference on
    ``blocks`` random blocks as a TENSOR bound, for the control with the row's own scalar ("own") and with one
    constant for each scalar ("const"; it prices the fallback of 3.4 only on real rows):

        z        PCC of the control's final hidden against the reference's, every block (gate: >= 0.998 each and
                 >= 0.999 in the mean)
        c        with ``prev`` FORCED to the reference's ids (draft_block(prev_ids=)), so a slot stays comparable
                 after an id that differs: PCC of c on every slot (gate: >= 0.997)
        ids      with prev forced: every slot whose id differs, with the reference's top-1 / top-2 logit gap and the
                 control's largest logit error on that slot; "unexplained" = those with gap >= 2 x error (gate:
                 none: such a slot is a format bug)
        free     the fraction of equal ids when the control runs free (its own drafts as prev): REPORTED, gates
                 nothing (on random inputs it measures the random head's margins)
    """
    cfg = model.cfg
    n = cfg.num_speculative_tokens
    control = control_model(model)
    own = control_folded(model, embedding)
    g = torch.Generator().manual_seed(seed)
    inputs = []
    for _ in range(blocks):
        anchor = int(torch.randint(anchors[0], anchors[1] + 1, (1,), generator=g))
        inputs.append((anchor, *random_block(cfg, g, anchor, hidden_scale)))
    refs, rh, rz = [], [], []
    for anchor, bonus, hidden, stores, picks in inputs:
        rec = {}
        model.draft_block(embedding, lm_head, bonus, hidden, anchor, [s.clone() for s in stores], picks, record=rec)
        refs.append(rec)
        rh.append(D.row_scale(hidden[None])[0])
        rz.append(D.row_scale(rec["z"][1:]))
    fusion_constant, correction_constant = float(torch.stack(rh).mean()), float(torch.cat(rz).mean())
    const = control_folded(model, embedding, fusion_constant, correction_constant)

    def run(folded) -> dict:
        z_pcc, c_pcc, differ, unexplained, free = [], [], [], [], []
        for (anchor, bonus, hidden, stores, picks), ref in zip(inputs, refs):
            rec = {}
            args = (embedding, lm_head, bonus, hidden, anchor)
            control.draft_block(
                *args, [s.clone() for s in stores], picks, folded=folded, record=rec, prev_ids=ref["ids"]
            )
            z_pcc.append(_pcc(rec["z"], ref["z"]))
            for s in range(n):
                c_pcc.append(_pcc(rec["c"][s], ref["c"][s]))
                if rec["ids"][s] != ref["ids"][s]:
                    err = float((rec["logits"][s] - ref["logits"][s]).abs().max())
                    top = ref["logits"][s].topk(2).values
                    gap = float(top[0] - top[1])
                    differ.append((len(z_pcc) - 1, s, round(gap, 5), round(err, 5)))
                    if gap >= 2 * err:
                        unexplained.append(differ[-1])
            got = control.draft_block(*args, [s.clone() for s in stores], picks, folded=folded)
            free.extend(float(a == b) for a, b in zip(got, ref["ids"]))
        return {
            "z_pcc_min": min(z_pcc),
            "z_pcc_mean": sum(z_pcc) / len(z_pcc),
            "c_pcc_min": min(c_pcc),
            "c_pcc_mean": sum(c_pcc) / len(c_pcc),
            "slots": len(c_pcc),
            "differing": differ,
            "unexplained": unexplained,
            "free_equal": sum(free) / len(free),
        }

    return {
        "blocks": blocks,
        "own": run(own),
        "const": run(const),
        "fusion_constant": fusion_constant,
        "correction_constant": correction_constant,
    }


def bound_failures(result: dict, z_min=0.998, z_mean=0.999, c_min=0.997) -> list:
    """The gates of WP2's proof on ``tensor_bound``'s "own" figures: [] when every one holds."""
    own, out = result["own"], []
    if own["z_pcc_min"] < z_min:
        out.append(f"z PCC min {own['z_pcc_min']:.6f} < {z_min}")
    if own["z_pcc_mean"] < z_mean:
        out.append(f"z PCC mean {own['z_pcc_mean']:.6f} < {z_mean}")
    if own["c_pcc_min"] < c_min:
        out.append(f"c PCC min (prev forced) {own['c_pcc_min']:.6f} < {c_min}")
    if own["unexplained"]:
        out.append(f"ids that differ at a gap >= 2 x the logit error: {own['unexplained']}")
    return out


# ---- the correction as the device computes it (WP7; fused/dfly2 correction.py) ------------------------------------
HEAD_FORMATS = ("bf16", "bfp8")


def head_values(lm_head: torch.Tensor, fmt: str) -> torch.Tensor:
    """The LM head [vocab, hidden] in the values the step head's units read: "bf16" (the HEAD's stream) or "bfp8" (the
    draft head stream: its right operand W^T in BFP8 tiles, runs of 16 consecutive ids; ttnn's host packing, which
    ``bfp_values`` equals bit for bit)."""
    assert fmt in HEAD_FORMATS, fmt
    w = bf16(lm_head.float())
    return w if fmt == "bf16" else stored_right(w, "bfp8")


def partial_sum(x: torch.Tensor, stored: torch.Tensor, chips: int = 32, partials: bool = True) -> torch.Tensor:
    """x [R, in] @ stored^T [in -> out] as the device sums a hidden half: chip c's BF16 partial of its in / chips input
    columns, the 32 partials summed in fp32 into the root's BF16 F (the gather). ``partials`` False: one fp32
    product, rounded once (a coarser control)."""
    x = x.float()
    if not partials:
        return bf16(x @ stored.float().t())
    cols = x.shape[1] // chips
    acc = torch.zeros(x.shape[0], stored.shape[0])
    for c in range(chips):
        acc += bf16(x[:, c * cols : (c + 1) * cols] @ stored[:, c * cols : (c + 1) * cols].float().t())
    return bf16(acc)


def device_halves(z: torch.Tensor, Gh: torch.Tensor, Uh: torch.Tensor, eps: float = 1e-5, partials: bool = True):
    """(A, B, r) of the device (spec 3.4: once a pass): z [R, hidden] BF16 as Z's hub took it; Gh / Uh: G_h', U_h' in
    their stored values (control_folded's or stored_right(.., "bfp8") of the converted halves); r = RS-stat of the
    BF16 z; A = bf16(r * F) with F the gathered BF16 sum (RS-scale)."""
    z = bf16(z)
    r = D.row_scale(z, eps)
    a = bf16(r[:, None] * partial_sum(z, Gh, partials=partials))
    b = bf16(r[:, None] * partial_sum(z, Uh, partials=partials))
    return a, b, r


def device_step(z, A, B, tg, tu, Dw, head, eps: float = 1e-5, partials: bool = True, exact: bool = False) -> dict:
    """One correction step over rows as the device computes it (fused/dfly2 correction.py; spec 3.4 row "step"):

        m      = bf16(silu(TG + A) * (TU + B))     fp32 in the SFPU from BF16 inputs; BF16 the hand-over
        dm     = the gathered BF16 sum of D m       (partial_sum)
        c      = z + dm                             fp32 (stream 0 = z, + F by the head site's post-mix)
        x      = bf16(c * rsqrt(mean(c^2) + eps))  the head site with its norm's weight ones (correction.py: the
                                                    LM head on c, an argmax sees no positive scalar of a row)
        logits = x @ head^T, ids = argmax (of equal values the lower id: the head's merge)

    z, A, B [R, hidden]; tg, tu [R, width]: TG[prev], TU[prev] (BF16 tables); Dw [hidden, width] and head
    [vocab, hidden] in the values the device stores. ``exact``: every rounding off and NO norm (the reference's
    correct() in the device's algebra, fp32: for the host tests). Returns {m, dm, c, x, logits, ids}."""
    r = (lambda t: t.float()) if exact else bf16
    g = tg.float() + A.float()
    u = tu.float() + B.float()
    m = r(torch.nn.functional.silu(g) * u)
    dm = m @ Dw.float().t() if exact else partial_sum(m, Dw, partials=partials)
    c = z.float() + dm
    x = c if exact else bf16(c * torch.rsqrt(c.pow(2).mean(-1, keepdim=True) + eps))
    logits = x @ head.float().t()
    return {"m": m, "dm": dm, "c": c, "x": x, "logits": logits, "ids": [int(v) for v in logits.argmax(-1)]}


def explained(ids, want, logits, ref_logits, factor: float = 1.0) -> list:
    """The rows whose ids differ and whose difference the margin does NOT explain: (row, id, want, gap, err) where
    gap = the reference's top-1 / top-2 logit gap and err = the largest |logits - ref_logits| of the row (WP7's rule:
    a differing id is explained when gap < factor x err). [] when every difference is explained."""
    out = []
    for r, (a, b) in enumerate(zip(ids, want)):
        if int(a) == int(b):
            continue
        top = ref_logits[r].float().topk(2).values
        gap = float(top[0] - top[1])
        err = float((logits[r].float() - ref_logits[r].float()).abs().max())
        if not gap < factor * err:
            out.append((r, int(a), int(b), gap, err))
    return out
