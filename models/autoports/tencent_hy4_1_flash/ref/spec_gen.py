# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The target with its own cache (fp32; experts bfp4 as on the device, or fp32 with --fp32), speculating with dfly.py: writes text the model itself generates, and the state the
drafter needs at every position of it. Texts stay below 2048 tokens, where the sparse layers select every position.

  python spec_gen.py check                 the cached forward against the goldens (logits of `code`, fed in blocks)
  python spec_gen.py run --new 400 [--answers]   prompts x (greedy, temperature 0.9) -> <work>/spec/<prompt>_<mode>.pt

Temperature: token at position p = argmax(logits / T + g(seed, p)), g = Gumbel noise that depends on seed and position only.
A draft is accepted when it equals that token, so the text is the same with and without speculation.
"""
import argparse
import ctypes
import os
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

import hy_ref
from dfly import N, TARGET, DFly, Hist
from goldens import Golden
from hy_ref import apply_rope, rms, rope_tables

OUT = os.environ.get("HY_SPEC", "/home/ttuser/bringup-hy41-opus56/work/spec")
EOS, V, TEMP = 120025, 120832, 0.9
PROSE = "Explain to a curious fifteen-year-old why the sky is blue but sunsets are red. Write about five paragraphs, without formulas."


def gumbel(seed, pos):
    u = np.random.Generator(np.random.Philox(key=[seed, pos])).random(V, dtype=np.float32)
    return torch.from_numpy(-np.log(-np.log(np.clip(u, 1e-12, 1 - 1e-7))))


class CachedRef(hy_ref.HyRef):
    """hy_ref's parts behind a per-stream cache of latents, for blocks of new tokens of several streams."""

    def w(self, name):
        """Dense weights stay in RAM as stored (13 GB): the page cache loses them to other jobs between passes."""
        if name not in self.__dict__.setdefault("kept", {}):
            self.kept[name] = self.ck.raw(name).clone()
        if "q_b_proj" in name or "kv_b_proj" in name:  # used once per stream
            if self.__dict__.setdefault("hot", {}).get(name[-15:], ("",))[0] != name:
                self.hot[name[-15:]] = name, self.kept[name].float()
            return self.hot[name[-15:]][1]
        return self.kept[name].float()

    def load_experts(self, threads):
        """All routed experts as bfp4 in RAM: from disk, one pass over eight streams would read about 100 GB."""
        src, so = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spec_experts.cpp"), f"{OUT}/spec_experts.so"
        subprocess.check_call(["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", src, "-o", so])
        self.lib, self.threads, self.ex = ctypes.CDLL(so), threads, {}
        ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        for l in range(self.c.L):
            if self.c.dense[l]:
                continue
            self.ex[l] = []
            for part in ("gate_up_proj", "down_proj"):
                name = f"model.layers.{l}.mlp.experts.{part}"
                fd, base, header, _ = self.ck._file(self.ck.where[name])
                n = int(np.prod(header[name]["shape"][1:]))
                nib, ex = np.empty((self.c.E, n // 2), np.uint8), np.empty((self.c.E, n // 16), np.int8)
                path = f"{self.ck.snap}/{self.ck.where[name]}".encode()
                bad = self.lib.load_experts(path, ctypes.c_int64(base + header[name]["data_offsets"][0]), ctypes.c_int64(self.c.E),
                                            ctypes.c_int64(n), ptr(nib), ptr(ex), threads)  # fmt: skip
                assert bad == 0, (name, bad)
                self.ex[l] += [nib, ex]

    def moe(self, l, h, cap):
        if not hasattr(self, "ex"):
            return super().moe(l, h, cap)
        c, p, ptr = self.c, f"model.layers.{l}.mlp.", lambda a: a.ctypes.data_as(ctypes.c_void_p)
        score = F.linear(h, self.w(p + "gate.weight")).sigmoid()
        ids = torch.topk(score + self.w(p + "gate.e_score_correction_bias"), c.k, dim=-1)[1]
        wt = score.gather(1, ids)
        wt = (wt / (wt.sum(-1, keepdim=True) + 1e-20) * c.route_scale).flatten()
        cap("top_ids", ids)
        x = F.linear(h, self.w(p + "routed_expert_down_proj.weight")).contiguous().numpy()
        eid, order = ids.flatten().sort(stable=True)
        tok, ns = (order // c.k).int().numpy(), len(order)
        y = np.empty((ns, c.lat), np.float32)
        g, ge, d, de = self.ex[l]
        self.lib.run_experts(ptr(x), ptr(tok), ptr(eid.int().numpy()), ptr(wt[order].contiguous().numpy()), ns, ctypes.c_float(c.clamp),
                             ptr(g), ptr(ge), ptr(d), ptr(de), ptr(y), self.threads)  # fmt: skip
        acc = torch.empty(ns, c.lat)
        acc[order] = torch.from_numpy(y)
        r = F.linear(acc.view(-1, c.k, c.lat).sum(1), self.w(p + "routed_expert_up_proj.weight"))
        return rms(r + self.mlp(h, p + "shared_experts."), self.w(p + "combine_output_norm.weight"), c.eps)

    def attend_block(self, l, st, qr, lat, krot, P, n):
        c, p = self.c, f"model.layers.{l}.self_attn."
        a = 0 if c.dsa[l] else max(0, P - c.window + 1)
        st.lat[l][P : P + n], st.krot[l][P : P + n] = lat, krot
        sink = self.w(p + "learnable_sink_param")
        H, dq, T = sink.shape[0], c.nope + c.rope, P + n
        cos, sin = rope_tables(torch.arange(P, T), c.rope, c.theta_dsa if c.dsa[l] else c.theta_swa)
        q = F.linear(qr, self.w(p + "q_b_proj.weight")).view(n, H, dq)
        q = torch.cat((q[..., : c.nope], apply_rope(q[..., c.nope :], cos[:, None], sin[:, None])), -1).transpose(0, 1)
        d = torch.arange(P, T)[:, None] - torch.arange(a, T)[None]
        m = d >= 0 if c.dsa[l] else (d >= 0) & (d < c.window)
        # keys and values are linear in the latents: q goes to the latents' space, not the latents to every head
        w = self.w(p + "kv_b_proj.weight").view(H, c.nope + c.vdim, -1)
        la = st.lat[l][a:T]
        s = (torch.bmm(q[..., : c.nope], w[:, : c.nope]) @ la.T + q[..., c.nope :] @ st.krot[l][a:T].T).mul_(dq**-0.5)
        s.masked_fill_(~m, float("-inf"))
        top = torch.maximum(s.amax(-1, keepdim=True), sink[:, None, None])
        s = s.sub_(top).exp_()
        s = s / (s.sum(-1, keepdim=True) + (sink[:, None, None] - top).exp())
        return torch.bmm(s @ la, w[:, c.nope :].transpose(1, 2)).transpose(0, 1).flatten(1)

    def forward(self, work):
        """work: [(stream, new token ids)], appended at stream.P. Returns the normed hidden rows per stream; sets st.routes."""
        c, none = self.c, lambda *_: None
        assert all(st.P + len(t) < 2048 for st, t in work)
        lens = [len(t) for _, t in work]
        ids = torch.cat([t for _, t in work])
        x = self.ck.raw("model.embed_tokens.weight")[ids].float()[:, None].expand(-1, c.S, -1).contiguous()
        for l in range(c.L):
            p = f"model.layers.{l}."
            if l in c.eng_layers:
                add = []
                for (st, t), xs in zip(work, x.split(lens)):
                    sq = hy_ref.Seq(torch.cat((torch.tensor(([c.eng_pad] * 2 + st.toks[: st.P])[-2:]), t)))
                    sq.x = torch.cat((torch.zeros(2, c.S, c.D), xs))
                    add.append(self.engram(l, sq, none)[2:])
                x = x + torch.cat(add)
            post, h = self.hc(x, p + "hc_attn_layer.hc_pre.", "", none)
            h = rms(h, self.w(p + "input_layernorm.weight"), c.eps)
            q = p + "self_attn."
            qr = rms(F.linear(h, self.w(q + "q_a_proj.weight")), self.w(q + "q_a_layernorm.weight"), c.eps)
            kva = F.linear(h, self.w(q + "kv_a_proj_with_mqa.weight"))
            pos = torch.cat([torch.arange(st.P, st.P + n) for (st, _), n in zip(work, lens)])
            cos, sin = rope_tables(pos, c.rope, c.theta_dsa if c.dsa[l] else c.theta_swa)
            lat, krot = rms(kva[:, : c.kv_rank], self.w(q + "kv_a_layernorm.weight"), c.eps), apply_rope(kva[:, c.kv_rank :], cos, sin)
            o = [self.attend_block(l, st, a, b, k, st.P, n) for (st, _), n, a, b, k in
                 zip(work, lens, qr.split(lens), lat.split(lens), krot.split(lens))]  # fmt: skip
            o = F.linear(torch.cat(o) * torch.sigmoid(F.linear(h, self.w(q + "linear_gate.weight"))), self.w(q + "o_proj.weight"))
            x = x + post[..., None] * rms(o, self.w(q + "post_proj_norm.weight"), c.eps)[:, None]
            post, h = self.hc(x, p + "hc_mlp_layer.hc_pre.", "", none)
            h = rms(h, self.w(p + "post_attention_layernorm.weight"), c.eps)
            if c.dense[l]:
                o = rms(self.mlp(h, p + "mlp."), self.w(p + "mlp.post_fc2_norm.weight"), c.eps)
            else:
                got = {}
                o = self.moe(l, h, lambda n, t: got.__setitem__(n, t) if n == "top_ids" else None)
                for (st, _), n, r in zip(work, lens, got["top_ids"].split(lens)):
                    st.routes[st.P : st.P + n, l] = r.short()
            x = x + post[..., None] * o[:, None]
        sq = hy_ref.Seq(ids)
        sq.x = x
        out = self.final(sq).split(lens)
        for (st, t), h in zip(work, out):
            st.hidden[st.P : st.P + len(t)] = h
        return out


class Stream:
    def __init__(self, name, toks, temp, seed, cap=2048):
        self.name, self.toks, self.temp, self.seed, self.n0, self.P = name, list(map(int, toks)), temp, seed, len(toks), 0
        self.lat, self.krot = torch.zeros(42, cap, 512), torch.zeros(42, cap, 64)
        self.hidden, self.routes = torch.zeros(cap, 3072), torch.full((cap, 42, 16), -1, dtype=torch.short)
        self.taken, self.done = [], False

    def pick(self, lg, positions):
        if not self.temp:
            return lg.argmax(-1)
        return torch.stack([(r / self.temp + gumbel(self.seed, int(p))).argmax() for r, p in zip(lg, positions)])

    def hist(self):
        return Hist([self.lat[l] for l in TARGET], [self.krot[l] for l in TARGET], self.hidden)

    def save(self):
        T = self.P
        torch.save({"name": self.name, "toks": self.toks, "n0": self.n0, "temp": self.temp, "seed": self.seed, "taken": self.taken,
                    "lat": self.lat[list(TARGET), :T].clone(), "krot": self.krot[list(TARGET), :T].clone(),
                    "hidden": self.hidden[:T].clone(), "routes": self.routes[:T].clone()}, f"{OUT}/{self.name}.pt")  # fmt: skip


def check(ref):
    g = Golden("code")
    st = Stream("check", g.tokens, 0, 0)
    toks, T, t0 = torch.from_numpy(g.tokens), 220, time.time()
    for a, b in ((0, 90), (90, 97), (97, 98), (98, T)):
        h = ref.forward([(st, toks[a:b])])[0]
        st.P = b
        kl = F.kl_div(ref.logits(h).log_softmax(-1), torch.from_numpy(g.logits()[a:b].copy()).log_softmax(-1), log_target=True, reduction="none").sum(-1)
        same = (st.routes[a:b, 2].sort(-1)[0] == g.stage(2, "top_ids")[a:b].sort(-1)[0].short()).all(-1).float().mean()
        print(f"[{a}, {b}) KL mean {kl.mean():.2e} max {kl.max():.2e}, same experts in layer 2 {same:.3f}, {time.time() - t0:.0f}s", flush=True)


def prompts(answers):
    """answers: `code` and `prose` with the thinking closed at once, so that the text is the answer itself."""
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(f"{hy_ref.SNAP}/tokenizer.json")
    code = Golden("code").tokens[:89]
    text = tk.decode(code.tolist(), skip_special_tokens=False)
    a, b = text.index("Write a Python module"), text.index("<｜hy_end:opensource｜>", text.index("Write a Python module"))
    prose = tk.encode(text[:a] + PROSE + text[b:], add_special_tokens=False).ids
    if answers:
        end = tk.encode("</think:opensource>", add_special_tokens=False).ids
        return {"code-answer": np.append(code, end), "prose-answer": np.append(prose, end)}
    return {"reason": Golden("reason").tokens[:187], "code": code, "agentic": Golden("agentic").tokens[:919], "prose": prose}


def run(ref, new, answers):
    d = DFly(ref)
    sts = [Stream(f"{n}_{m}", t, temp, 1000 + i) for i, (n, t) in enumerate(prompts(answers).items()) for m, temp in (("greedy", 0.0), ("t09", TEMP))]
    t0, it = time.time(), 0
    pend = {st.name: None for st in sts}  # drafts to verify
    ref.forward([(st, torch.tensor(st.toks[:-1])) for st in sts[::2]])  # both streams of a prompt share its state
    for st, other in zip(sts[::2], sts[1::2]):
        st.P = other.P = st.n0 - 1
        other.lat, other.krot, other.hidden, other.routes = (x.clone() for x in (st.lat, st.krot, st.hidden, st.routes))
    print(f"prompts {time.time() - t0:.0f}s", flush=True)
    while live := [st for st in sts if not st.done]:
        work = [(st, torch.tensor(st.toks[st.P :] + (pend[st.name] or []))) for st in live]
        outs = ref.forward(work)
        for (st, t), h in zip(work, outs):
            dr = pend[st.name] or []
            known = len(t) - len(dr)
            h = h[known - 1 :]
            p0 = st.P + known  # position of the first new token
            tgt = st.pick(ref.logits(h), range(p0, p0 + len(h))).tolist()
            n = 0
            while n < len(dr) and dr[n] == tgt[n]:
                n += 1
            if dr:
                st.taken.append(n)
            add = tgt[: n + 1]
            if EOS in add:
                add = add[: add.index(EOS) + 1]
            st.toks += add
            st.P = len(st.toks) - 1
            st.done = add[-1] == EOS or len(st.toks) - st.n0 >= new or len(st.toks) + N + 2 >= 2048
            if st.done:
                st.save()
                continue
        if live := [st for st in sts if not st.done]:  # one block per stream, all in one batch
            n = [st.P + 1 for st in live]
            start = torch.tensor([0] + n[:-1]).cumsum(0)
            cut = lambda t: torch.cat([x[:k] for x, k in zip(t, n)])
            h = Hist([cut([st.lat[l] for st in live]) for l in TARGET], [cut([st.krot[l] for st in live]) for l in TARGET], cut([st.hidden for st in live]))
            toks, anchors = torch.tensor([t for st in live for t in st.toks]), start + torch.tensor(n) - 1
            pick = lambda lg, pos: torch.cat([st.pick(r[None], [int(p)]) for st, r, p in zip(live, lg, pos - start)])
            for st, x in zip(live, d.chain(d.hidden(h, toks, anchors, start=start), toks, anchors, pick)[0].tolist()):
                pend[st.name] = x
        it += 1
        if it % 20 == 0:
            [st.save() for st in live]
        if it < 4 or it % 5 == 0:
            print(f"pass {it} {time.time() - t0:.0f}s", " ".join(f"{s.name}:{len(s.toks) - s.n0}/{np.mean(s.taken or [0]):.2f}{'*' if s.done else ''}" for s in sts), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["check", "run"])
    ap.add_argument("--new", type=int, default=480)
    ap.add_argument("--answers", action="store_true")
    ap.add_argument("--fp32", action="store_true", help="experts as stored, read from disk when used (slow)")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    os.makedirs(OUT, exist_ok=True)
    ref, t0 = CachedRef(), time.time()
    if not a.fp32:
        ref.load_experts(a.threads)
        print(f"experts loaded in {time.time() - t0:.0f}s", flush=True)
    if a.what == "check":
        check(ref)
    else:
        run(ref, a.new, a.answers)
