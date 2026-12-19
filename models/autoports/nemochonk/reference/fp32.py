# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Layer-streamed, CPU fp32 text model for the pinned NemoChonk Nano snapshot."""

import argparse
import ctypes
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
LOCAL = HERE / "_local"


def snapshot_path():
    spec = json.loads((HERE.parent / "run_spec.json").read_text())
    return (
        Path(os.environ["HF_HOME"])
        / "hub"
        / ("models--" + spec["hf_model"].replace("/", "--"))
        / "snapshots"
        / spec["hf_revision"]
    )


class Checkpoint:
    """Convert one projection at a time. Use positional reads for capped memory."""

    def __init__(self, path, *, pread=False):
        self.config = json.loads((path / "params.json").read_text())
        self.index = json.loads((path / "consolidated.safetensors.index.json").read_text())["weight_map"]
        options = {"backend": "pread"} if pread else {}
        self.files = {
            name: safe_open(path / name, framework="pt", device="cpu", **options) for name in set(self.index.values())
        }
        cfg = self.config
        assert cfg["dim"] == 3072 and cfg["dsa"]["topk"] == 2048
        assert cfg["gdp"]["num_householder"] == 3 and cfg["moe"]["shortcut_moe_pos1"]
        assert cfg["moe"]["router_bias_space"] == "score" and cfg["norm_eps"] == 1e-5
        assert cfg["squared_relu_tanh_clamp_scale"] == 16 and cfg["converted"]["PackMxfp4RoutedExperts"]

    def raw(self, name):
        return self.files[self.index[name]].get_tensor(name)

    def __call__(self, name):
        value = self.raw(name)
        if value.dtype == torch.uint8:
            return unpack(value, self.raw(name + "_scale"))
        return value.float()


def native_helpers():
    path = LOCAL / "native.so"
    if not path.exists():
        return None
    lib = ctypes.CDLL(str(path))
    for fn, pointers in [(lib.unpack, 3), (lib.scan, 7)]:
        fn.argtypes = [ctypes.c_void_p] * pointers + [ctypes.c_int] * 2
        fn.restype = None
    return lib


NATIVE = native_helpers()


def unpack(packed, scales, native=NATIVE):
    """MXFP4 E2M1, low nibble first, one E8M0 block scale per 32 weights."""
    assert packed.dtype == scales.dtype == torch.uint8
    assert packed.is_contiguous() and scales.is_contiguous()
    assert packed.shape == (scales.shape[0], scales.shape[1] * 16)
    if native is not None:
        out = torch.empty(len(packed), packed.shape[1] * 2, dtype=torch.float32)
        native.unpack(packed.data_ptr(), scales.data_ptr(), out.data_ptr(), scales.numel(), torch.get_num_threads())
        return out
    mag = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    codes = torch.cat([mag, -mag])
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1)
    scale = torch.exp2(scales.float() - 127)
    return (codes[nibbles.long()].view(*scale.shape, 32) * scale[..., None]).flatten(1)


def recurrence(q, k, v, decay, beta, native=NATIVE, initial=None):
    """One decay per token, then three delta-rule updates before the query."""
    n = len(q)
    assert q.shape == (n, 24, 128) and k.shape == (n, 24, 3, 128)
    assert v.shape == (n, 24, 3, 64) and decay.shape == (n, 24) and beta.shape == (n, 24, 3)
    state = q.new_zeros(24, 128, 64) if initial is None else initial.mT.contiguous()
    assert state.shape == (24, 128, 64)
    out = q.new_empty(n, 24, 64)
    if native is not None:
        tensors = (q, k, v, decay, beta, out, state)
        assert all(t.dtype == torch.float32 and t.is_cpu and t.is_contiguous() for t in tensors)
        native.scan(*(t.data_ptr() for t in tensors), n, torch.get_num_threads())
    else:
        for t in range(n):
            state *= decay[t, :, None, None]
            for r in range(3):
                key = k[t, :, r, :, None]
                pred = torch.bmm(key.mT, state).squeeze(1)
                delta = (v[t, :, r] - pred) * beta[t, :, r, None]
                state += key * delta[:, None, :]
            out[t] = torch.bmm(q[t, :, None], state).squeeze(1)
    return out, state.mT.contiguous()


def rms(x, w):
    return F.rms_norm(x, (x.shape[-1],), w, eps=1e-5)


def read(x, logits, weight):
    return rms((x * logits.sigmoid()[None, :, None]).sum(1), weight)


def write(x, update, w, branch):
    writer = branch + "_connection.writer."
    retain = 1 - 0.1 * torch.sigmoid(-w(writer + "discount.retention_logit"))
    gain = 2 * torch.sigmoid(w(writer + "write_logit"))
    return x * retain[:, None] + update[:, None, :] * gain[:, None]


class Carry:
    """Persistent state for streaming one block over contiguous position ranges."""

    def __init__(self, length):
        self.length = length
        self.offset = 0
        self.state = None
        self.history = {}
        self.keys = {}

    def append(self, name, values):
        if self.offset == 0:
            self.keys[name] = values.new_empty(self.length, values.shape[1])
        end = self.offset + len(values)
        self.keys[name][self.offset : end] = values
        return self.keys[name][:end]


def gdp(x, w, trace, carry=None):
    def project(name):
        y = F.linear(x, w("attention.w" + name + ".weight"))
        filt = w("attention." + name + "_conv1d.weight")
        # A causal depthwise cross-correlation, with tap 3 on the current token.
        z = y * filt[:, 3]
        for lag in range(1, 4):
            z[lag:].addcmul_(y[:-lag], filt[:, 3 - lag])
            if carry is not None and carry.offset:
                z[:lag].addcmul_(carry.history[name][-lag:][: len(z)], filt[:, 3 - lag])
        if carry is not None:
            if len(y) < 3:
                past = carry.history[name] if carry.offset else y.new_zeros(3, y.shape[-1])
                y = torch.cat((past, y))
            carry.history[name] = y[-3:].clone()
        return F.silu(z, inplace=True)

    def normalize(t):
        return t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)

    q = normalize(project("q").view(-1, 24, 128)) * (128**-0.5)
    k = normalize(project("k").view(-1, 24, 3, 128))
    v = project("v").view(-1, 24, 3, 64)
    rate = w("attention.decay.A_log").exp()
    dt = F.linear(x, w("attention.w_decay.weight"), w("attention.decay.dt_bias"))
    decay = torch.exp(-rate * F.softplus(dt))
    beta = F.linear(x, w("attention.w_beta.weight")).view(-1, 24, 3).sigmoid()
    y, trace["state"] = recurrence(q, k, v, decay, beta, initial=None if carry is None else carry.state)
    if carry is not None:
        carry.state = trace["state"]
    gate = F.silu(F.linear(x, w("attention.wo_gate.weight"))).view_as(y)
    gated = rms(y * gate, None).flatten(1) * w("attention.o_norm.weight")
    return F.linear(gated, w("attention.wo.weight"))


def indexer(x, w, carry=None):
    def norm(t, name):
        key = "attention.indexer." + name
        return F.layer_norm(t, (t.shape[-1],), w(key + ".weight"), w(key + ".bias"), 1e-6)

    q = F.linear(norm(x, "q_input_norm"), w("attention.indexer.wq_b.weight")).view(-1, 4, 128)
    k = norm(F.linear(x, w("attention.indexer.wk.weight")), "k_norm")
    mix = F.linear(x, w("attention.indexer.weights_proj.weight")) / math.sqrt(4 * 128)
    if carry is not None:
        k = carry.append("index", k)
    return select_indices(q, k, mix)


def select_indices(q, k, mix, group=256):
    """Rows at absolute positions >=2048. Earlier rows use all available keys."""
    offset = len(k) - len(q)
    first = min(len(q), max(0, 2048 - offset))
    selected = torch.empty(len(q) - first, 2048, dtype=torch.long)
    for start in range(first, len(q), group):
        end = min(start + group, len(q))
        dots = (q[start:end] @ k[: offset + end].T).relu_()
        scores = torch.bmm(mix[start:end, None, :], dots).squeeze(1)
        # Only the square containing keys from this query group needs a mask.
        scores[:, offset + start :].masked_fill_(
            torch.ones(end - start, end - start, dtype=torch.bool).triu_(1), -torch.inf
        )
        selected[start - first : end - first] = scores.topk(2048, sorted=False).indices
    return selected


def sparse_rows(q, k, v, selected, y):
    for start in range(0, len(q), 32):
        batch = slice(start, start + 32)
        idx = selected[batch]
        scores = torch.bmm(q[batch], k[idx].mT) * (256**-0.5)
        y[batch] = torch.bmm(scores.softmax(-1), v[idx])


def sparse_mqa(x, w, trace, carry=None):
    q = F.linear(x, w("attention.wq.weight")).view(-1, 16, 256)
    k = F.linear(x, w("attention.wk.weight"))
    v = F.linear(x, w("attention.wv.weight"))
    y = torch.empty_like(q)
    if carry is not None:
        k, v = carry.append("k", k), carry.append("v", v)
    offset = len(k) - len(q)
    n = min(len(q), max(0, 2048 - offset))
    if n:
        mask = None if offset == 0 else torch.ones(n, offset + n, dtype=torch.bool).tril_(offset)
        y[:n] = F.scaled_dot_product_attention(
            q[:n].transpose(0, 1)[None],
            k[None, None, : offset + n],
            v[None, None, : offset + n],
            attn_mask=mask,
            is_causal=not offset,
        )[0].transpose(0, 1)
    if len(x) > n or carry is not None:
        selected = trace["indices"] = indexer(x, w, carry)
        sparse_rows(q[n:], k, v, selected, y[n:])
    return F.linear(y.flatten(1), w("attention.wo.weight"))


def mlp(x, w, prefix):
    h = F.linear(x, w(prefix + ".w1.weight"))
    h.div_(16).tanh_().mul_(16).relu_().square_()
    return F.linear(h, w(prefix + ".w2.weight"))


def routed(x, w, trace):
    scores = F.linear(x, w("gate.weight")).sigmoid()
    ids = trace["expert_ids"] = (scores + w("router_biases")).topk(10).indices
    weights = scores.gather(-1, ids)
    weights = trace["expert_weights"] = weights / weights.sum(-1, keepdim=True) * 3.16
    latent = F.linear(x, w("routed_expert_down_proj.weight"))
    order = ids.flatten().argsort(stable=True)
    counts = ids.flatten().bincount(minlength=512)
    out = torch.zeros_like(latent)
    for expert, locations in enumerate(order.split(counts.tolist())):
        if not len(locations):
            continue
        rows = locations // 10
        projected = mlp(latent[rows], w, f"experts.{expert}")
        out[rows] += projected * weights.flatten()[locations, None]
    out = rms(out, w("routed_expert_norm.weight"))
    return F.linear(out, w("routed_expert_up_proj.weight"))


def block(ckpt, i, x, carry=None):
    pattern = ckpt.config["hybrid_layer_pattern"]
    assert pattern[i] in "M*"

    def w(key):
        return ckpt(f"layers.{i}." + key)

    trace = {"input": x}
    a = trace["attention_input"] = read(x, w("attention_connection.reader.read_logit"), w("attention_norm.weight"))
    mixer = gdp if pattern[i] == "M" else sparse_mqa
    update = trace["attention_output"] = mixer(a, w, trace, carry)
    y = trace["post_attention"] = write(x, update, w, "attention")
    if pattern[i + 1] in "-E":
        # The checkpoint stores dense FFNs at i+1, MoE weights at i.
        i_ffn = i + 1 if pattern[i + 1] == "-" else i

        def ffn_weight(key):
            return ckpt(f"layers.{i_ffn}." + key)

        w = ffn_weight
        f = trace["ffn_input"] = read(y, w("ffn_connection.reader.read_logit"), w("ffn_norm.weight"))
        if pattern[i + 1] == "-":
            update = mlp(f, w, "ffn.ffn")
        else:
            shortcut = trace["shortcut"] = read(
                x, w("shortcut_moe_reader.read_logit"), w("shortcut_moe_pre_norm.weight")
            )
            trace["routed_output"] = routed(shortcut, w, trace)
            trace["shared_output"] = mlp(f, w, "shared_experts")
            update = trace["routed_output"] + trace["shared_output"]
        trace["ffn_output"] = update
        y = write(y, update, w, "ffn")
    if carry is not None:
        carry.offset += len(x)
    trace["output"] = y
    return trace


@torch.inference_mode()
def generate(ckpt, data, outdir, prefix, layers=True):
    started = time.perf_counter()
    outdir.mkdir(parents=True, exist_ok=False)
    torch.save(data, outdir / "tokens.pt")
    x = ckpt.raw("tok_embeddings.weight")[data["input_ids"]].float()[:, None].repeat(1, 3, 1)
    for i, kind in enumerate(ckpt.config["hybrid_layer_pattern"]):
        if kind not in "M*":
            continue
        begin = time.perf_counter()
        trace = block(ckpt, i, x)
        x = trace["output"]
        if not x.isfinite().all():
            raise FloatingPointError(f"nonfinite activations at mixer {i}")
        if layers:
            torch.save(trace, outdir / f"layer_{i:02d}.pt")
        del trace
        print(
            f"{i:02d} {kind} rms={x.square().mean().sqrt():.5g} layer={time.perf_counter()-begin:.2f}s total={time.perf_counter()-started:.2f}s",
            flush=True,
        )
    save_logits(ckpt, x, outdir, prefix)
    print(f"finished {len(x)} tokens in {time.perf_counter()-started:.2f}s", flush=True)


def save_logits(ckpt, x, outdir, prefix):
    positions = torch.arange(prefix, len(x))
    hidden = read(x[positions], ckpt("wide_residual_readout.read_logit"), ckpt("norm.weight"))
    logits = F.linear(hidden, ckpt("output.weight"))
    if not logits.isfinite().all():
        raise FloatingPointError("nonfinite logits")
    torch.save(dict(positions=positions, logits=logits), outdir / "logits.pt")


if __name__ == "__main__":
    from corpus import examples, tekken

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, choices=range(1, 11), default=8)
    parser.add_argument("--prefix-length", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tokens", type=Path, help="Optional torch file with input_ids and score_mask")
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    snapshot = args.snapshot or snapshot_path()
    data = torch.load(args.tokens, weights_only=True) if args.tokens else examples(tekken(snapshot), args.prefix_length)
    outdir = args.output or LOCAL / (f"long_{args.prefix_length}" if args.prefix_length else "short")
    generate(Checkpoint(snapshot), data, outdir, args.prefix_length, layers=not args.prefix_length)
