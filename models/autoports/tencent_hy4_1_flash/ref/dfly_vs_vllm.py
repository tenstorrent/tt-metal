# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""dfly.py against vLLM's released drafter (vllm/models/hy_v4*, commit 8215411643d), by running vLLM's own files on the CPU in fp32.

  python -I dfly_vs_vllm.py <dir with vllm/...> [--texts own_chem,mixed4k] [--n 12]

From vLLM: the configuration's derivation, the weight names and shapes, the query block's inputs (which row's hidden state, positions, mask token), the
index lists of the draft layers, the decoder layers, fusion, logit correction, chain and confidence head. Stand-ins here for what needs CUDA or vLLM's
runtime: linear layers, RMSNorm, rotary table, embedding, and the attention kernel (one row = softmax over the listed positions and the sink). Triton
kernels run in a small emulation (class Tl). Latents, keys and hidden states of positions the target has not processed are NaN, so reading one shows.
"""
import argparse
import contextlib
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import logging
import os
import sys
import types
from types import SimpleNamespace as NS

import torch
import torch.nn.functional as F
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


class Ptr:
    def __init__(self, t, off=0):
        self.flat = t.as_strided((t.untyped_storage().nbytes() // t.element_size() - t.storage_offset(),), (1,)) if isinstance(t, torch.Tensor) else t.flat
        self.off = off

    def __add__(self, k):
        p = object.__new__(Ptr)
        p.flat, p.off = self.flat, self.off + k
        return p


class Tl:
    constexpr = int
    int32, int64, float32 = torch.int32, torch.int64, torch.float32
    ids = ()
    program_id = classmethod(lambda c, i: torch.tensor(c.ids[i]))
    arange = staticmethod(torch.arange)
    static_range = range
    where = staticmethod(lambda c, a, b: torch.where(torch.as_tensor(c), torch.as_tensor(a), torch.as_tensor(b)))
    minimum = staticmethod(lambda a, b: torch.minimum(torch.as_tensor(a), torch.as_tensor(b)))
    maximum = staticmethod(lambda a, b: torch.maximum(torch.as_tensor(a), torch.as_tensor(b)))

    @staticmethod
    def load(p, mask=True, other=0):
        i, m = torch.broadcast_tensors(torch.as_tensor(p.off), torch.as_tensor(mask))
        return torch.where(m, p.flat[torch.where(m, i, 0)], torch.as_tensor(other, dtype=p.flat.dtype))

    @staticmethod
    def store(p, v, mask=True):
        i, m, v = torch.broadcast_tensors(torch.as_tensor(p.off), torch.as_tensor(mask), torch.as_tensor(v))
        p.flat[i[m]] = v[m].to(p.flat.dtype)


class Kernel:
    def __init__(self, f):
        self.f = f

    def __getitem__(self, grid):
        def run(*a, **k):
            a = [Ptr(x) if isinstance(x, torch.Tensor) else x for x in a]
            for g in torch.cartesian_prod(*(torch.arange(n) for n in grid)).view(-1, len(grid)).tolist():
                Tl.ids = g
                self.f(*a, **k)

        return run


class Triton:
    jit = staticmethod(lambda f=None, **_: Kernel(f) if f else Kernel)
    next_power_of_2 = staticmethod(lambda n: 1 << (n - 1).bit_length())


class Linear(nn.Module):
    def __init__(self, i, o, bias=False, **_):
        super().__init__()
        assert not bias
        self.parts = o if isinstance(o, list) else [o]
        self.weight = nn.Parameter(torch.empty(sum(self.parts), i), requires_grad=False)

    def forward(self, x):
        return F.linear(x, self.weight), None


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.empty(d), requires_grad=False), eps

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class Embedding(nn.Module):
    def __init__(self, v, d, **_):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(v, d), requires_grad=False)

    def forward(self, i):
        return F.embedding(i, self.weight)


class Silu2(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, -1)
        return F.silu(a) * b


class Rope:
    is_neox_style = False

    def __init__(self, dim, max_position, rope_parameters, is_neox_style):
        assert not is_neox_style and rope_parameters["rope_type"] == "default", rope_parameters
        self.inv = float(rope_parameters["rope_theta"]) ** (-torch.arange(0, dim, 2).double() / dim)

    def __call__(self, pos, *xs):
        a = torch.polar(torch.ones(len(pos), len(self.inv)).double(), pos[:, None].double() * self.inv)[:, None]
        return tuple(torch.view_as_real(torch.view_as_complex(x.double().unflatten(-1, (-1, 2)).contiguous()) * a).flatten(-2).float() for x in xs)


KV = {}  # target layer's name -> (latents, rotated keys), written by the block as well
NOW = NS(positions=None)


class MLA(nn.Module):
    def __init__(self, num_heads, scale, qk_nope_head_dim, v_head_dim, prefix, kv_b_proj, topk_indices_buffer, kv_sharing_target_layer_name, sinks, use_sparse, **_):
        super().__init__()
        assert use_sparse
        self.H, self.scale, self.nope, self.vdim, self.layer_name, self.target, self.b = num_heads, scale, qk_nope_head_dim, v_head_dim, prefix, kv_sharing_target_layer_name, [kv_b_proj]
        self.impl = NS(topk_indices_buffer=topk_indices_buffer, record_logical_topk_ready=lambda: None)
        self.sinks = [sinks]

    get_attn_backend = lambda self: Backend

    def forward(self, q, lat, krot, output_shape):
        clat, ckrot = KV[self.target]
        clat[NOW.positions], ckrot[NOW.positions] = lat, krot[:, 0]
        out, sink = torch.empty(output_shape), dict(OWNER[id(self)].named_parameters())["learnable_sink_param"]
        for r in range(len(q)):
            idx = self.impl.topk_indices_buffer[r]
            idx = idx[idx >= 0].long()
            assert len(idx.unique()) == len(idx)
            kv = F.linear(clat[idx], self.b[0].weight).view(len(idx), self.H, -1)
            k = torch.cat((kv[..., : self.nope], ckrot[idx][:, None].expand(-1, self.H, -1)), -1)
            s = torch.cat((torch.einsum("hd,nhd->hn", q[r], k) * self.scale, sink[:, None]), -1).softmax(-1)[:, :-1]
            out[r] = torch.einsum("hn,nhd->hd", s, kv[..., self.nope :]).flatten()
        return out


OWNER = {}


class Backend:
    supports_sink = staticmethod(lambda: True)
    get_name = staticmethod(lambda: "CPU")


class Loader:
    def __init__(self, model):
        self.m = model

    def load_weights(self, weights, mapper):
        params, done = dict(self.m.named_parameters()), {}
        for name, w in weights:
            n, part = name, None
            for old, (new, i) in mapper.kw["orig_to_new_stacked"].items():
                if old in name:
                    n, part = name.replace(old, new), i
            p = params[n]
            if part is not None:
                sizes = self.m.get_submodule(n.rsplit(".", 1)[0]).parts
                p = p.split(sizes)[part]
            assert p.shape == w.shape, (name, p.shape, w.shape)
            p.data.copy_(w)
            done[name] = 1
        return set(done)


class Mapper:
    def __init__(self, **kw):
        self.kw = kw

    __or__ = __ror__ = lambda self, o: self


class Anything:
    def __init__(self, *a, **k):
        pass


log = logging.getLogger("vllm")
log.info_once = log.warning_once = lambda *a: None
null = lambda *a, **k: contextlib.nullcontext()


@contextlib.contextmanager
def default_dtype(d):
    old = torch.get_default_dtype()
    torch.set_default_dtype(d)
    yield
    torch.set_default_dtype(old)


STAND_INS = dict(
    tl=Tl, triton=Triton, PAD_SLOT_ID=-1, init_logger=lambda *_: log, RMSNorm=RMSNorm, SiluAndMul=Silu2, ColumnParallelLinear=Linear, RowParallelLinear=Linear,
    ReplicatedLinear=Linear, MergedColumnParallelLinear=Linear, VocabParallelEmbedding=Embedding, MLAAttention=MLA, AutoWeightsLoader=Loader, WeightsMapper=Mapper,
    maybe_prefix=lambda p, n: f"{p}.{n}" if p else n, get_tensor_model_parallel_world_size=lambda: 1, set_current_vllm_config=null, set_default_torch_dtype=default_dtype,
    current_platform=NS(is_cuda=lambda: True, is_rocm=lambda: False), round_up=lambda x, k: -(-x // k) * k, get_attn_backend=lambda **_: Backend,
    get_current_vllm_config=lambda: NS(attention_config=NS(sparse_mla_force_mqa=True)), hpc_gated_mla_supported=lambda *_: False,
    fused_sigmoid_gate_mul=lambda x, g: (x * torch.sigmoid(g), None), eager_break_during_capture=lambda f: f, compute_skip_topk_layers=lambda c: set(),
    make_attention_sink=lambda n, dtype: nn.Parameter(torch.empty(n, dtype=dtype), requires_grad=False),
    get_rope=lambda dim, max_position, rope_parameters, is_neox_style: Rope(dim, max_position, rope_parameters, is_neox_style),
    get_layers_from_vllm_config=lambda *_: {f"model.layers.{i}.self_attn.attn": None for i in range(42)},
    HYV4_MLP_MAPPER=Mapper(), LogitsProcessor=lambda v: NS(use_all_gather=False), VLLM_BATCH_INVARIANT=False,
)  # fmt: skip


class Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """vllm.*: the file under the directory if there is one, else a module whose names are the stand-ins above or empty classes."""

    def __init__(self, root):
        self.root, self.real = root, []

    def find_spec(self, name, path, target=None):
        if name.split(".")[0] not in ("vllm", "compressed_tensors"):
            return None
        p = f"{self.root}/{name.replace('.', '/')}"
        for f in (p + ".py", p + "/__init__.py"):
            if os.path.isfile(f) and "spec_decode.speculator" not in name:  # vLLM's worker: not needed
                self.real.append(name)
                return importlib.util.spec_from_file_location(name, f, submodule_search_locations=[p] if f.endswith("__init__.py") else None)
        return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        m = types.ModuleType(spec.name)

        def get(n):
            if n.startswith("__"):
                raise AttributeError(n)
            v = STAND_INS.get(n) or type(n, (Anything,), {})
            setattr(m, n, v)
            return v

        m.__getattr__ = get
        return m

    def exec_module(self, m):
        pass


def build(root):
    """vLLM's draft model and query model with the checkpoint's weights, in fp32"""
    import hy_ref

    sys.dont_write_bytecode = True
    finder = Finder(root)
    sys.meta_path.insert(0, finder)
    dfly_inputs, dfly_speculator, vdfly = (importlib.import_module("vllm.models.hy_v4." + n) for n in ("common.dfly_inputs", "common.dfly_speculator", "nvidia.dfly"))
    from vllm.models.hy_v4_flash.configs import HYV4FlashVLConfig
    from vllm.models.hy_v4_flash.dfly_config import HYV4FlashDFlySpeculatorConfig

    # the installed transformers is older than these files: it adds a flat rope_theta to per-layer RoPE parameters, which they refuse, and does not know
    # their layer type
    from transformers import configuration_utils as cu
    from transformers.modeling_rope_utils import RotaryEmbeddingConfigMixin as Mix

    old = Mix.convert_rope_params_to_dict
    Mix.convert_rope_params_to_dict = lambda self, **k: k if any(isinstance(v, dict) for v in (self.rope_parameters or {}).values()) else old(self, **k)
    for n in ("ALLOWED_LAYER_TYPES", "ALLOWED_ATTN_LAYER_TYPES"):
        setattr(cu, n, (*getattr(cu, n), "indexed_attention"))
    ck = hy_ref.Checkpoint()
    raw = json.load(open(f"{hy_ref.SNAP}/config.json"))
    target = HYV4FlashVLConfig(**raw)
    cfg = HYV4FlashDFlySpeculatorConfig.derive_draft_hf_config(target, target_config=target, model_path=hy_ref.SNAP)
    print("derived configuration:", {k: getattr(cfg, k) for k in ("num_hidden_layers", "index_topk", "context_local_window", "mtp_fusion", "sample_from_anchor", "mask_token_id", "target_index_layer", "confidence_head_with_lc", "gating_type", "rms_norm_eps", "rope_parameters")}, flush=True)
    vc = NS(speculative_config=NS(draft_model_config=NS(hf_config=cfg), num_speculative_tokens=7), load_config=NS(load_format="auto"), quant_config=None,
            scheduler_config=NS(max_num_batched_tokens=7), cache_config=NS(cache_dtype="auto"), parallel_config=NS(enable_eplb=False))  # fmt: skip
    with default_dtype(torch.bfloat16):
        m = vdfly.HYV4DFlyForCausalLM(vllm_config=vc, prefix="dfly")
    got = m.load_weights((n, ck.raw(n)) for n in ck.where if ".dfly_layers." in n)
    print(f"{len(got)} tensors of the checkpoint loaded by vLLM's load_weights; from vLLM's files: {', '.join(x for x in finder.real if x.count('.') > 2)}", flush=True)
    m.model.embed_tokens = Embedding(8, 8)
    m.model.embed_tokens.weight.data = ck.raw("model.embed_tokens.weight").float()
    m = m.float()
    head = ck.raw("lm_head.weight").float()
    m.lm_head = NS()
    m.logits_processor = lambda _, h: F.linear(h, head)
    for l in m.model.layers:
        OWNER[id(l.self_attn.mla_attn)] = l.self_attn
    return m, cfg, dfly_inputs, dfly_speculator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--texts", default="own_chem,own_quantum")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    import hy_ref
    from dfly import N, TARGET, DFly, Hist, hist_from_resid
    from goldens import Golden
    from spec_own import DIR

    m, cfg, inp, spc = build(os.path.abspath(a.dir))
    ref = hy_ref.HyRef()
    d = DFly(ref)
    seen, buf = [], torch.full((1, N), -1)

    def sample(step, lg, slot_hidden, lc_low, logits_as_input):
        seen.append((slot_hidden[0].clone(), lg[0].clone(), m.compute_confidence(slot_hidden, lc_low)[0]))
        return lg.argmax(-1)

    qm = spc.HYV4DFlyQueryModel(m, buf, sample, N)
    worst = torch.zeros(3)
    same = total = 0
    for t in a.texts.split(","):
        g = Golden(t)
        toks, T = torch.from_numpy(g.tokens).long(), len(g.tokens)
        if os.path.exists(f"{DIR}/{t}.pt"):
            s = torch.load(f"{DIR}/{t}.pt")
            hist = Hist(s["lat"], s["krot"], s["hidden"], [x.long() for x in s["sel"]])
        else:
            hist = hist_from_resid(ref, g.resid_in, g.final_hidden(), T, sel=True)
        for p in torch.linspace(16, T - N - 2, a.n).long().tolist():
            # the target's last step: rows of positions p - 3 .. p + 1, the last two rejected; p is the newest token
            rows = torch.arange(p - 3, p + 2)
            nan = lambda x: torch.cat((x[:p], torch.full((N + 1, x.shape[1]), float("nan"))))
            for i, l in enumerate(TARGET):
                KV[f"model.layers.{l}.self_attn.attn"] = (nan(hist.lat[i]), nan(hist.krot[i]))
            snap = torch.full((5, len(rows), cfg.target_index_topk), -1, dtype=torch.int32)
            for i in range(5):
                for r, q in enumerate(rows.tolist()):
                    gr = hist.sel[i][q]
                    tk = torch.cat(((gr[gr >= 0][:, None] * 4 + torch.arange(4)).flatten(), torch.arange(q // 4 * 4, q + 1)))
                    snap[i, r, : len(tk)] = tk.int()
            z = lambda n, dt=torch.int64: torch.zeros(n, dtype=dt)
            ids, pos, act, src, anc, th = z(N), z(N), z(1, torch.bool), z(1), z(1), torch.zeros(1, 3072)
            inp.prepare_dfly_inputs(input_ids=ids, positions=pos, is_padding=z(N, torch.bool), query_start_loc=z(2), seq_lens=z(1), active=act, source_rows=src, anchors=anc,
                                    target_hidden_out=th, mrope_positions=None, draft_idx_mapping=z(1), out_temperature=torch.zeros(1), out_seeds=z(1), target_query_start_loc=torch.tensor([0, len(rows)]),
                                    target_positions=rows, idx_mapping=z(1), num_sampled=torch.tensor([3]), num_rejected=torch.tensor([2]), last_sampled=toks[p : p + 1].view(1, 1), target_hidden=hist.hidden[rows].contiguous(),
                                    mrope_delta=None, temperature=torch.ones(1), seeds=z(1), max_model_len=torch.tensor(1 << 20), mask_token_id=cfg.mask_token_id, query_width=N, num_reqs=1, padded_batch=1)  # fmt: skip
            assert int(anc) == p and int(src) == 2 and bool(act) and pos.tolist() == list(range(p, p + N)), (anc, src, act, pos)
            inp.build_dfly_reuse_indices(m.model.topk_indices, snap, torch.arange(5, dtype=torch.int32), act, src, anc, cfg.target_index_topk, cfg.context_local_window or 0, N, 1)
            NOW.positions = pos
            seen.clear()
            want = qm(ids, pos, th, act)[0].clone()
            at = torch.tensor([p])
            h = d.hidden(hist, toks, at)
            logits = []
            got, conf = d.chain(h, toks, at, lambda lg, _: (logits.append(lg[0].clone()), lg.argmax(-1))[1])
            vh, vl, vc = (torch.stack(x) for x in zip(*seen))
            rel = lambda x, y: ((x - y).norm(dim=-1) / y.norm(dim=-1)).max()
            e = torch.stack((rel(h[0], vh), rel(torch.stack(logits), vl), (conf[0] - vc).abs().max()))
            assert torch.isfinite(vl).all()
            worst = torch.maximum(worst, e)
            same, total = same + int((got[0] == want).sum()), total + N
            print(f"{t} p {p:5d}: listed positions {int((m.model.topk_indices[0, 0] >= 0).sum()):4d}, hidden {e[0]:.1e}, logits {e[1]:.1e}, confidence {e[2]:.1e}, tokens {(got[0] == want).tolist().count(True)}/7", flush=True)
    print(f"largest relative difference: hidden {worst[0]:.1e}, logits {worst[1]:.1e}; confidence {worst[2]:.1e} absolute; tokens {same}/{total}")


if __name__ == "__main__":
    main()
