# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Converter output vs what each CONSUMER expects (CPU only; run with ``pytest --noconftest``, self-contained fixtures).

``test_convert_no_device.py`` proves the converter is a faithful re-ordering of the checkpoint (its own inverse). This file
proves the other half: the converted+loaded tensor is the tensor the consumer would build itself. For QSA the consumer is
``ttnn/qsa_stock.QsaChipStock``: its OWN constructor is run (``ttnn`` mocked, ``Dense`` captured), so the expected weight is
whatever the chain builds today from ``QsaWeights.chip_shard`` -- if the chain changes its column order, this test fails.
Real layers 3 and 7: ``QWEN4_WCONV_REAL=1`` (~1 min, < 6 GB).
"""

import os
import zlib
from pathlib import Path
from unittest import mock

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import expected_shapes
from models.demos.blackhole.qwen4_35b_a3b.config import Qwen4Config
from models.demos.blackhole.qwen4_35b_a3b.convert import run, store
from models.demos.blackhole.qwen4_35b_a3b.convert.recipes import RECIPES, Ctx, Flags, identity, run_recipe, units
from models.demos.blackhole.qwen4_35b_a3b.synthetic import synthetic_source, tiny_config
from models.demos.blackhole.qwen4_35b_a3b.tt.qsa import QsaWeights
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock

SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920"
)
# real QSA head geometry (16 q heads, 2 kv heads, head_dim 256, 4 index heads x 128, budget 2048), small hidden
QSA_DIMS = dict(
    hidden_size=256,
    num_attention_heads=16,
    num_key_value_heads=2,
    head_dim=256,
    indexer_head_dim=128,
    indexer_budget=2048,
    rope_parameters={
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.25,
        "mrope_section": [11, 11, 10],
        "mrope_interleaved": True,
        "rope_type": "default",
    },
    moe_intermediate_size=512,
    shared_expert_intermediate_size=512,
)


class SyntheticCheckpoint:
    ckpt_id = "synthetic0000000000"
    root = Path("synthetic")

    def __init__(self, seed: int = 0, **overrides):
        self.config = tiny_config(**overrides)
        self.source = synthetic_source(self.config, seed=seed, dtype=torch.bfloat16)

    def tensor(self, name):
        return self.source.tensor(name)

    def tensor_slice(self, name, selection):
        return self.source.tensor_slice(name, selection)


def convert_recipe(ckpt, root: Path, unit: str, recipe: str, flags: Flags = Flags()) -> Path:
    """What ``run.convert`` does for one recipe (so a test does not pay for the 4 GB of routed experts of a real layer)."""

    prefix = dict(units(ckpt.config, flags)[unit].steps)[recipe]
    ctx = Ctx(ckpt.config, ckpt, prefix, flags)
    ident = identity(RECIPES[recipe], ctx, ckpt.ckpt_id, unit)
    (root / unit).mkdir(parents=True, exist_ok=True)
    for out in run_recipe(recipe, ctx):
        store.write_out(root / unit, out, ident)
    return root / unit


def bfp_like_the_device(w_kn: torch.Tensor, dtype: str = "bfp8") -> torch.Tensor:
    """``Dense.__init__``'s ``ttnn.from_torch(w.reshape(1,1,K,N).bfloat16(), dtype=bf8, TILE)`` without the device, dequantized."""

    k, n = w_kn.shape
    host = store.ttnn.from_torch(
        w_kn.reshape(1, 1, k, n).bfloat16(), dtype=store.DTYPES[dtype], layout=store.ttnn.TILE_LAYOUT
    )
    return store.ttnn.to_torch(host).reshape(k, n)


# ---------------------------------------------------------------------------------------------- the QSA chain's own prep
class _Dense:
    made = []

    def __init__(self, dev, w_kn, dtype_name, readers, nc, ibw=None):
        _Dense.made.append(w_kn)


def qsa_chain_weights(shard: QsaWeights, users: int = 16, row0: int = 0) -> dict:
    """Run ``QsaChipStock.__init__`` for one chip shard with ``ttnn`` mocked and ``Dense`` captured: the weights exactly as the chain
    builds them from ``QsaWeights`` (proj = merged [K, 5248], out [K, H], gammas ``(w + 1)`` bf16 in the order iq, ik, q, k).
    """

    _Dense.made = []
    fake_ttnn = mock.MagicMock()
    with mock.patch.object(qsa_stock, "ttnn", fake_ttnn), mock.patch.object(qsa_stock, "Dense", _Dense):
        shape = qsa_stock.QsaShape.from_dims(shard.dims, users=users, ctx=2304)
        qsa_stock.QsaChipStock(mock.MagicMock(), shard, shape, row0, wdtype="bf8", fused=True, mask_out=False)
    proj, out = _Dense.made
    gammas = [c.args[0].reshape(-1) for c in fake_ttnn.from_torch.call_args_list[:4]]
    return {
        "proj": proj,
        "out": out,
        "gammas": dict(zip(("qsa_idx_q_norm", "qsa_idx_k_norm", "qsa_q_norm", "qsa_k_norm"), gammas)),
    }


def check_qsa_against_the_chain(ckpt, prefix: str, unit_dir: Path) -> dict:
    """{label: bool} for every chip: file == what the chain builds (bit-exact after dequantization)."""

    cfg = ckpt.config
    full = QsaWeights.load(ckpt, cfg, prefix)
    geom = cfg.qsa_geometry(4)
    proj, out = (store.load_torch(unit_dir, n) for n in ("qsa_qkvgi", "qsa_out"))
    results = {}
    for chip in range(4):
        chain = qsa_chain_weights(full.chip_shard(geom, chip))
        assert chain["proj"].shape[1] == 5248 or cfg.qsa_head_dim != 256
        results[f"chip{chip} qsa_qkvgi"] = torch.equal(proj[chip], bfp_like_the_device(chain["proj"]))
        results[f"chip{chip} qsa_out"] = torch.equal(out[chip], bfp_like_the_device(chain["out"]))
        for name, want in chain["gammas"].items():
            got = store.load_torch(unit_dir, name)[chip].reshape(-1)
            results[f"chip{chip} {name}"] = torch.equal(got.bfloat16(), want)
    return results


@pytest.fixture(scope="module")
def qsa_ckpt():
    return SyntheticCheckpoint(**QSA_DIMS)


@pytest.fixture(scope="module")
def qsa_dir(qsa_ckpt, tmp_path_factory):
    return convert_recipe(qsa_ckpt, tmp_path_factory.mktemp("w_chain"), "layer03", "qsa")


PREFIX3 = "model.language_model.layers.3"


def test_qsa_files_are_what_the_qsa_chain_builds_itself(qsa_ckpt, qsa_dir):
    results = check_qsa_against_the_chain(qsa_ckpt, PREFIX3, qsa_dir)
    assert len(results) == 4 * 6 and all(results.values()), [k for k, v in results.items() if not v]


def test_qsa_chain_order_manifest(qsa_dir):
    entry = store.read_entry(qsa_dir, "qsa_qkvgi")
    assert entry["meta"]["qsa_order"] == "chain" and entry["meta"]["columns"][:3] == [
        "index_q",
        "index_k",
        "q_gate_per_head",
    ]
    assert entry["shape"][-1] == 5248 and entry["recipe_version"] == 2


def test_qsa_regression_mutations_are_detected(qsa_ckpt, qsa_dir, tmp_path):
    """The check above must fail for every plausible wrong file."""

    unit_dir = convert_recipe(
        qsa_ckpt, tmp_path, "layer03", "qsa", Flags(qsa_order="legacy")
    )  # the old (buggy) column order
    legacy = check_qsa_against_the_chain(qsa_ckpt, PREFIX3, unit_dir)
    assert not any(legacy[f"chip{c} qsa_qkvgi"] for c in range(4)) and all(
        v for k, v in legacy.items() if "qsa_qkvgi" not in k
    )  # exactly the projection is wrong, nothing else
    # column permutations of the chain-order file (k <-> v, index_q <-> index_k, q+gate before the index block, q <-> gate inside
    # every head) and a chip swap must all differ from what the chain builds
    chain = qsa_chain_weights(
        QsaWeights.load(qsa_ckpt, qsa_ckpt.config, PREFIX3).chip_shard(qsa_ckpt.config.qsa_geometry(4), 0)
    )
    want = bfp_like_the_device(chain["proj"])
    good = store.load_torch(qsa_dir, "qsa_qkvgi")[0]
    assert torch.equal(good, want)
    idx = torch.arange(5248)
    swap = lambda a, b, c: torch.cat(
        [idx[:a], idx[b:c], idx[a:b], idx[c:]]
    )  # noqa: E731  (blocks [a,b) and [b,c) exchange places)
    heads = idx[640:4736].reshape(8, 2, 256)
    perms = {
        "k<->v": swap(4736, 4992, 5248),
        "index_q<->index_k": torch.cat([idx[512:640], idx[:512], idx[640:]]),
        "qg before index": torch.cat([idx[640:4736], idx[:640], idx[4736:]]),
        "q<->gate inside each head": torch.cat([idx[:640], heads.flip(1).reshape(-1), idx[4736:]]),
    }
    for name, perm in perms.items():
        assert sorted(perm.tolist()) == idx.tolist() and not torch.equal(good[:, perm], want), name
    assert not torch.equal(store.load_torch(qsa_dir, "qsa_qkvgi")[1], want)  # chip 1 = the other kv head


# ---------------------------------------------------------------------------------------------- the other recipes vs their consumers
# Each ``check_*`` returns {label: bool}: converted+loaded file == what the consumer's OWN prep function builds (bit-exact after the
# bfp dequantization), so a changed column order / orientation / dtype on either side turns a bool False.
REAL_CONFIG = SNAPSHOT / "config.json"


class RandomSource:
    """Real-geometry tensors generated on demand (deterministic per name): the checkpoint's shapes, no checkpoint bytes read."""

    def __init__(self, cfg):
        self.cfg, self.shapes = cfg, expected_shapes(cfg)

    def tensor(self, name):
        g = torch.Generator().manual_seed(zlib.crc32(name.encode()))
        shape = self.shapes[name]
        if name.endswith("A_log"):
            return torch.log(0.5 + 3.5 * torch.rand(shape, generator=g)).bfloat16()
        return (torch.randn(shape, generator=g) * (0.1 if len(shape) == 1 else 0.03)).bfloat16()

    def tensor_slice(self, name, selection):
        return self.tensor(name)[selection]


class RealGeometry:
    ckpt_id = "randomreal00000000"
    root = Path("randomreal")

    def __init__(self):
        if not REAL_CONFIG.is_file():
            pytest.skip(f"no {REAL_CONFIG}")
        self.config = Qwen4Config.from_json(REAL_CONFIG)
        self.source = RandomSource(self.config)

    def tensor(self, name):
        return self.source.tensor(name)

    def tensor_slice(self, name, selection):
        return self.source.tensor_slice(name, selection)


@pytest.fixture(scope="module")
def rg():
    return RealGeometry()


def load_all(unit_dir: Path, *names):
    return {n: store.load_torch(unit_dir, n) for n in names}


def q(t, dtype="bfp8"):
    """The tensor as the device holds it after ``from_torch(..., dtype)``, dequantized (exact for bf16)."""
    if dtype == "bf16":
        return t.bfloat16()
    host = store.ttnn.from_torch(t.contiguous().bfloat16(), dtype=store.DTYPES[dtype], layout=store.ttnn.TILE_LAYOUT)
    return store.ttnn.to_torch(host).reshape(t.shape)


def check_gdn(ckpt, prefix: str, unit_dir: Path) -> dict:
    """Consumer = the b2-gdn host packing (``tests/gdn_harness.shard_rows`` / ``shard_constants``, what every gdn_step device test feeds)
    and ``gdn_step``'s row layout constants."""
    from models.demos.blackhole.qwen4_35b_a3b.tests import gdn_harness as H
    from models.demos.blackhole.qwen4_35b_a3b.tt.gdn import GdnWeights
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs

    w = GdnWeights.load(ckpt, ckpt.config, prefix)
    t = load_all(unit_dir, "gdn_in", "gdn_conv_taps", "gdn_dt_bias", "gdn_neg_exp_A", "gdn_norm", "gdn_out")
    eye = torch.eye(H.D.HIDDEN, dtype=torch.bfloat16)  # shard_rows(eye) = the fused weight itself (one-hot rows: exact)
    res = {"gdn_step row constants": (gs.PROJECTION_WIDTH, gs.A_COLUMN, gs.B_COLUMN) == (3136, 3072, 3104)}
    for c in range(4):
        taps, dt, na, norm, out_w = H.shard_constants(w, c)
        fused = H.shard_rows(w, c, eye)  # [2048, 3136] = q|k|v|z|a(pad)|b(pad)
        res[f"chip{c} gdn_in"] = tuple(t["gdn_in"][c].shape) == (2048, gs.PROJECTION_WIDTH) and torch.equal(
            t["gdn_in"][c], q(fused)
        )
        res[f"chip{c} gdn_out"] = torch.equal(t["gdn_out"][c], q(out_w.t()))
        res[f"chip{c} taps"] = torch.equal(t["gdn_conv_taps"][c].reshape(4, -1), taps)
        res[f"chip{c} dt_bias"] = torch.equal(t["gdn_dt_bias"][c].reshape(-1), dt)
        res[f"chip{c} neg_exp_A"] = torch.equal(t["gdn_neg_exp_A"][c].reshape(-1), na)
        res[f"chip{c} norm"] = torch.equal(t["gdn_norm"][c].reshape(-1), norm)
    return res


def check_hc(ckpt, prefix: str, unit_dir: Path, which: str, sub: str | None, dtype: str = "bf16") -> dict:
    """Consumer = ``hc_stock.prepare_from`` (HCStock, final mixer, b2-hcdense) and ``gr_read.prepare_worker_weights`` (fused gr_read)."""
    from models.demos.blackhole.qwen4_35b_a3b.tt.gr import GatedResidualWeights
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import hc_stock
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gr_read

    inject = sub is not None
    gw = GatedResidualWeights.load(ckpt, ckpt.config, f"{prefix}.{sub}" if sub else prefix, inject=inject)
    want = hc_stock.prepare_from(gw)
    t = load_all(unit_dir, f"{which}_norm_scale", f"{which}_down_inject" if inject else f"{which}_down", f"{which}_up")
    got = {
        "norm_scale": t[f"{which}_norm_scale"][0],
        "down_inject": t[f"{which}_down_inject" if inject else f"{which}_down"][0],
        "up": t[f"{which}_up"][0],
    }
    res = {"norm_scale": torch.equal(got["norm_scale"].reshape(want["norm_scale"].shape), want["norm_scale"])}
    for k in ("down_inject", "up"):
        res[k] = torch.equal(
            got[k].reshape(want[k].shape), q(want[k].reshape(want[k].shape[-2:]), dtype).reshape(want[k].shape)
        )
    if (
        inject and dtype == "bf16"
    ):  # the fused gr_read repacks the dequantized file on the host (Hc.__init__): same tiles as from the checkpoint
        shaped = {k: v.float().reshape(want[k].shape) for k, v in got.items()}
        res["gr_read worker weights"] = torch.equal(
            gr_read.prepare_worker_weights(shaped), gr_read.prepare_worker_weights(want)
        )
    return res


def check_moe_small(ckpt, layer: int, unit_dir: Path, chip_range=range(4), mutate=None) -> dict:
    """Consumer = ``MoeBlock.__init__`` itself (``Lin`` captured, ttnn mocked): router ``w.router.T`` (bf16), shared gate/up/down chip slices and
    the scalar gate, built from ``BlockWeights.from_checkpoint``."""
    from types import SimpleNamespace

    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_block as mb

    cfg = ckpt.config
    bw = mb.BlockWeights.from_checkpoint(ckpt, layer)
    t = load_all(unit_dir, "router", "shared_gate_up", "shared_down", "shared_scalar_gate")
    if mutate:
        mutate(t)
    res, calls = {}, []

    class Lin:
        def __init__(self, dev, w_kn, dtype_name, *a, **k):
            self.act_mc = None
            calls.append((w_kn, dtype_name))

    for chip in chip_range:
        calls.clear()
        experts = SimpleNamespace(geo=es.Geo.from_config(cfg, 4, chip))
        with mock.patch.object(mb, "Lin", Lin), mock.patch.object(mb, "ttnn", mock.MagicMock()):
            mb.MoeBlock(mock.MagicMock(), experts, bw, chip)
        (wr, wr_dt), (wg, g_dt), (wu, _), (wsg, sg_dt), (wd, d_dt) = calls
        s = wg.shape[1]
        res[f"chip{chip} router (file bf16 == Lin weight, dtype {wr_dt})"] = wr_dt == "bf16" and torch.equal(
            t["router"][chip], wr.bfloat16()
        )
        res[f"chip{chip} shared gate"] = torch.equal(t["shared_gate_up"][chip][:, :s], q(wg))
        res[f"chip{chip} shared up"] = torch.equal(t["shared_gate_up"][chip][:, s:], q(wu))
        res[f"chip{chip} shared down"] = torch.equal(t["shared_down"][chip], q(wd))
        sg_file = t["shared_scalar_gate"][chip]
        res[f"chip{chip} scalar gate col 0 (raw bf16 == Lin weight)"] = torch.equal(sg_file[:, :1], wsg.bfloat16())
        res[f"chip{chip} scalar gate pad cols zero"] = not sg_file[:, 1:].any()
        res[f"chip{chip} scalar gate: consumer bfp8 of the file == of the raw"] = torch.equal(q(sg_file)[:, :1], q(wsg))
        res[f"chip{chip} dtypes gate/up/down/sg"] = (g_dt, d_dt, sg_dt) == (
            "bf8",
            "bf8",
            "bf8",
        )  # consumer default; file dtype bfp8 for gate/up/down
    return res


def check_embedding_head(ckpt, unit_dirs: dict) -> dict:
    """Consumer = ``embedding_head.embedding_table`` / ``lm_head_shard`` (b2-embhead loaders; ``CFG`` patched to the geometry under test)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import embedding_head as eh

    with mock.patch.object(eh, "CFG", ckpt.config):
        table = eh.embedding_table(ckpt)
        heads = [eh.lm_head_shard(ckpt, c) for c in range(4)]
    emb = store.load_torch(unit_dirs["global"], "embedding")
    lm = store.load_torch(unit_dirs["global"], "lm_head")
    res = {"embedding bf16 == embedding_table": all(torch.equal(emb[c], table) for c in range(4))}
    for c in range(4):
        res[f"chip{c} lm_head"] = torch.equal(lm[c], q(heads[c]))
    return res


def check_ple(ckpt, layer: int, unit_dir: Path) -> dict:
    """Consumer = ``model_build.ple_host_weights`` (files -> ``PleWeights`` fields) then ``PleDevice`` (``wkv`` cat, ``1 + w`` gammas, taps),
    against ``tt/ple.PleWeights.load`` of the same checkpoint."""
    from models.demos.blackhole.qwen4_35b_a3b.tt.ple import PleWeights
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as mbd
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.weights import Unit

    cfg = ckpt.config
    root = unit_dir.parent
    w = PleWeights.load(ckpt, cfg, layer)
    got = mbd.ple_host_weights(cfg, Unit(unit_dir.name, root))
    res = {f: torch.equal(getattr(got, f).bfloat16(), getattr(w, f).bfloat16()) for f in ("key", "value", "conv")}
    for f in ("norm_key", "norm_query", "norm_conv"):
        # PleDevice regenerates ``1 + w`` from the (file - 1) the loader hands it: bit-identical to the file (fp32(1 + w) is exact to
        # subtract 1 from), although (1 + w) - 1 may differ from the raw w by < 2^-24 where |w| < 2^-16 (HF rounds the same way)
        res[f"{f} (1 + (file - 1) == file)"] = torch.equal(
            1.0 + getattr(got, f), store.load_torch(unit_dir, f"ple_{f}")[0].reshape(-1)
        )
        res[f"{f} |(file - 1) - w| <= 2^-24"] = (
            float((getattr(got, f) - getattr(w, f).float()).abs().max()) <= 2.0**-24
        )
        res[f"{f} (file == 1 + w, fp32)"] = torch.equal(
            store.load_torch(unit_dir, f"ple_{f}")[0].reshape(-1), 1.0 + w_f32(w, f)
        )
    kv = store.load_torch(unit_dir, "ple_kv")[0]  # PleDevice: wkv = cat([key, value]).t()
    res["ple_kv == PleDevice wkv"] = torch.equal(kv, torch.cat([w.key.float(), w.value.float()], 0).t().bfloat16())
    return res


def w_f32(w, name):
    return getattr(w, name).float()


def check_mtp(ckpt, unit_dir: Path) -> dict:
    """Consumer = the oracle ``reference.mtp_input_fusion`` (tt/mtp.py): run it on file-derived weights (W = file.T, w = gamma - 1)."""
    from models.demos.blackhole.qwen4_35b_a3b.reference import mtp_input_fusion
    from models.demos.blackhole.qwen4_35b_a3b.tt.mtp import MtpInputWeights

    cfg = ckpt.config
    w = MtpInputWeights.load(ckpt, cfg)
    t = load_all(unit_dir, "mtp_pre_fc_norm_embedding", "mtp_pre_fc_norm_hidden", "mtp_fc_embedding", "mtp_fc_hidden")
    g = torch.Generator().manual_seed(3)
    emb = torch.randn(32, cfg.hidden_size, generator=g)
    hid = torch.randn(32, cfg.residual_width, generator=g)
    args = (cfg.residual_branches, cfg.hidden_size, cfg.rms_norm_eps)
    want = mtp_input_fusion(
        emb,
        hid,
        w.embedding_norm.float(),
        w.hidden_norm.float(),
        w.fc_embedding.float(),
        w.fc_hidden.float(),
        *args,
        hidden_norm="stream",
    )
    got = mtp_input_fusion(
        emb, hid, t["mtp_pre_fc_norm_embedding"][0] - 1.0, t["mtp_pre_fc_norm_hidden"][0] - 1.0,
        t["mtp_fc_embedding"][0].t(), t["mtp_fc_hidden"][0].t(), *args, hidden_norm="stream",
    )  # fmt: skip
    a, b = got.double().flatten(), want.double().flatten()
    pcc = float((a - a.mean()) @ (b - b.mean()) / ((a - a.mean()).norm() * (b - b.mean()).norm()))
    gam = torch.equal(t["mtp_pre_fc_norm_embedding"][0], 1.0 + w.embedding_norm.float())
    return {
        "mtp_input_fusion on file weights vs checkpoint weights, PCC > 0.9999": pcc > 0.9999,
        "norm gammas == 1 + w": gam,
    }


def check_experts(ckpt, unit_dir: Path, ep: int, names: tuple[str, str], mutate=None, layer: int = 0) -> dict:
    """Consumer = ``StockExperts.__init__``'s prep: ``Geo`` chip slice, ``slice_weights`` and ``prepare_w0_w1/w2_tensor_for_moe_compute`` with
    ``get_weight_core_shard_maps`` (fake 8-bank mesh), from weights in the consumer's [1, E, K, N] layout."""
    from ttnn.experimental import moe_compute_utils as mcu

    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es

    cfg = ckpt.config
    h, e_all, big_i = cfg.hidden_size, cfg.num_experts, cfg.expert_intermediate_size
    # consumer layout [1, E, K, N]: gate / up [H, I], down [I, H]; HF layout is what the checkpoint holds (OracleSource documents it)
    p = f"model.language_model.layers.{layer}.mlp.experts"
    gate_up, down = ckpt.tensor_slice(f"{p}.gate_up_proj", slice(None)), ckpt.tensor_slice(
        f"{p}.down_proj", slice(None)
    )
    w0, w1, w2 = (
        gate_up[:, :big_i].transpose(1, 2)[None],
        gate_up[:, big_i:].transpose(1, 2)[None],
        down.transpose(1, 2)[None],
    )
    res, got = {}, load_all(unit_dir, *names)
    if mutate:
        mutate(got)
    for chip in range(4):
        geo = es.Geo.from_config(cfg, ep, chip)
        lo, hi = geo.expert_range
        dev = es.slice_weights(geo, w0[:, lo:hi], w1[:, lo:hi], w2[:, lo:hi])
        w01_map, w2_map = fake_ring_maps(h, geo.inter)
        p01 = mcu.prepare_w0_w1_tensor_for_moe_compute(dev[0], dev[1], 1, geo.local_experts, h, geo.inter, w01_map)
        p2 = mcu.prepare_w2_tensor_for_moe_compute(dev[2], 1, geo.local_experts, geo.inter, h, w2_map, w01_map)
        for name, packed in zip(names, (p01, p2)):
            host = store.ttnn.to_torch(store.to_host(packed, "bfp4", "tile"))
            res[f"chip{chip} {name}"] = tuple(got[name][chip].shape) == tuple(host.shape) and torch.equal(
                got[name][chip], host
            )
    return res


def fake_ring_maps(hidden: int, inter: int, ring: int = 8):
    """``get_weight_core_shard_maps`` of the real library on a fake mesh with ``ring`` DRAM banks (the function only asks the device for
    the bank count and the effective ring size)."""
    from ttnn.experimental import moe_compute_utils as mcu

    banks = [store.ttnn.CoreCoord(x, y) for x, y in zip(range(ring), [0, 1, 2, 3, 0, 1, 2, 3])]
    with (
        mock.patch.object(mcu, "effective_matmul_ring_size", return_value=ring),
        mock.patch.object(store.ttnn.device, "get_optimal_dram_bank_to_logical_worker_assignment", return_value=banks),
    ):
        w01, w2, _ = mcu.get_weight_core_shard_maps(mock.MagicMock(), hidden, inter)
    return w01, w2


# ---- tests (random weights of the real geometry; the experts use a tiny config: 16 experts, hidden 256, inter 512)
def test_gdn_files_are_what_the_gdn_consumers_pack(rg, tmp_path):
    prefix = "model.language_model.layers.0"
    unit_dir = convert_recipe(rg, tmp_path, "layer00", "gdn")
    res = check_gdn(rg, prefix, unit_dir)
    assert len(res) == 25 and all(res.values()), [k for k, v in res.items() if not v]


def test_gdn_mutations_are_detected(rg, tmp_path):
    from models.demos.blackhole.qwen4_35b_a3b.tests import gdn_harness as H
    from models.demos.blackhole.qwen4_35b_a3b.tt.gdn import GdnWeights

    unit_dir = convert_recipe(rg, tmp_path, "layer00", "gdn")
    w = GdnWeights.load(rg, rg.config, "model.language_model.layers.0")
    good = store.load_torch(unit_dir, "gdn_in")[0]
    fused = q(H.shard_rows(w, 0, torch.eye(2048, dtype=torch.bfloat16)))
    assert torch.equal(good, fused)
    idx = torch.arange(3136)
    perms = {  # q<->k blocks, z<->v, a<->b tiles, no a/b padding (stock a|b-in-one-tile form)
        "q<->k": torch.cat([idx[512:1024], idx[:512], idx[1024:]]),
        "v<->z": torch.cat([idx[:1024], idx[2048:3072], idx[1024:2048], idx[3072:]]),
        "a<->b tiles": torch.cat([idx[:3072], idx[3104:], idx[3072:3104]]),
    }
    for name, perm in perms.items():
        assert not torch.equal(good[:, perm], fused), name
    assert not torch.equal(store.load_torch(unit_dir, "gdn_in")[1], fused)  # another chip's heads


@pytest.mark.parametrize(
    "which,sub,layer_prefix",
    [("attn", "attn_hyper_connection", True), ("mlp", "mlp_hyper_connection", True), ("mixer", None, False)],
)
def test_hc_files_are_what_the_hc_consumers_pack(rg, tmp_path, which, sub, layer_prefix):
    from models.demos.blackhole.qwen4_35b_a3b.checkpoint import FINAL_MIXER_PREFIX

    prefix = "model.language_model.layers.0" if layer_prefix else FINAL_MIXER_PREFIX
    unit_dir = convert_recipe(rg, tmp_path, "layer00" if layer_prefix else "global", f"hc_{which}")
    res = check_hc(rg, prefix, unit_dir, which, sub)
    assert len(res) == (4 if sub else 3) and all(res.values()), [k for k, v in res.items() if not v]


def test_hc_bfp8_variant_equals_the_consumers_bf8_requantization(rg, tmp_path):
    unit_dir = convert_recipe(rg, tmp_path, "layer00", "hc_attn", Flags(hc_dtype="bfp8"))
    res = check_hc(rg, "model.language_model.layers.0", unit_dir, "attn", "attn_hyper_connection", dtype="bfp8")
    assert all(res.values()), res


def test_hc_mutation_down_up_swap_is_detected(rg, tmp_path):
    from models.demos.blackhole.qwen4_35b_a3b.tt.gr import GatedResidualWeights
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import hc_stock

    unit_dir = convert_recipe(rg, tmp_path, "layer00", "hc_attn")
    want = hc_stock.prepare_from(
        GatedResidualWeights.load(rg, rg.config, "model.language_model.layers.0.attn_hyper_connection")
    )
    down = store.load_torch(unit_dir, "attn_down_inject")[0]
    assert torch.equal(down, want["down_inject"].reshape(8192, 288).bfloat16())
    inj = down.clone()
    inj[:, 256:260] = 0  # lost inject columns
    assert not torch.equal(inj, want["down_inject"].reshape(8192, 288).bfloat16())
    assert not torch.equal(
        down[:, torch.cat([torch.arange(256, 288), torch.arange(256)])],
        want["down_inject"].reshape(8192, 288).bfloat16(),
    )


def test_router_and_shared_files_are_what_moe_block_builds(rg, tmp_path):
    unit_dir = convert_recipe(rg, tmp_path, "layer00", "router")
    convert_recipe(rg, tmp_path, "layer00", "shared")
    res = check_moe_small(rg, 0, unit_dir)
    assert len(res) == 32 and all(res.values()), [k for k, v in res.items() if not v]


def test_moe_block_mutations_are_detected(rg, tmp_path):
    unit_dir = convert_recipe(rg, tmp_path, "layer00", "router")
    convert_recipe(rg, tmp_path, "layer00", "shared")

    def swap_gate_up(t):
        for c in range(4):
            gu = t["shared_gate_up"][c]
            t["shared_gate_up"][c] = torch.cat([gu[:, 128:], gu[:, :128]], 1)

    def swap_chips(t):
        for n in ("shared_gate_up", "shared_down"):
            t[n][0], t[n][1] = t[n][1], t[n][0]

    def untransposed_router(t):
        t["router"] = {c: v.t().contiguous() for c, v in t["router"].items()}

    def scalar_gate_in_row_0_shifted(t):
        for c in range(4):
            t["shared_scalar_gate"][c] = t["shared_scalar_gate"][c].roll(1, 1)

    for name, mutate in (
        ("gate<->up", swap_gate_up),
        ("chip swap", swap_chips),
        ("router transposed", untransposed_router),
        ("sg column", scalar_gate_in_row_0_shifted),
    ):
        res = check_moe_small(rg, 0, unit_dir, chip_range=[0, 1], mutate=mutate)
        assert not all(res.values()), name


@pytest.fixture(scope="module")
def tiny_ckpt():
    return SyntheticCheckpoint(hidden_size=256, moe_intermediate_size=512, shared_expert_intermediate_size=512)


@pytest.mark.parametrize("hidden,inter", [(2048, 512), (2048, 256), (256, 512)])
def test_converter_ring_maps_equal_the_librarys_get_weight_core_shard_maps(hidden, inter):
    from models.demos.blackhole.qwen4_35b_a3b.convert.recipes import ring_maps

    assert fake_ring_maps(hidden, inter) == ring_maps(hidden, inter, 8)


@pytest.mark.parametrize(
    "ep,names", [(4, ("experts_w0_w1", "experts_w2")), (2, ("experts_ep2tp2_w0_w1", "experts_ep2tp2_w2"))]
)
def test_expert_files_are_what_stock_experts_packs(tiny_ckpt, tmp_path, ep, names):
    recipe = "experts_ep4" if ep == 4 else "experts_ep2tp2"
    unit_dir = convert_recipe(tiny_ckpt, tmp_path, "layer00", recipe, Flags(moe_split="both"))
    res = check_experts(tiny_ckpt, unit_dir, ep, names)
    assert len(res) == 8 and all(res.values()), [k for k, v in res.items() if not v]
    entry = store.read_entry(unit_dir, names[0])
    assert entry["meta"]["ring"] == 8 and entry["dtype"] == "bfp4" and entry["device_memory"] == "moe_ring_dram_sharded"


def test_expert_mutations_are_detected(tiny_ckpt, tmp_path):
    unit_dir = convert_recipe(tiny_ckpt, tmp_path, "layer00", "experts_ep4")
    names = ("experts_w0_w1", "experts_w2")
    assert all(check_experts(tiny_ckpt, unit_dir, 4, names).values())

    def chip_swap(got):
        got[names[0]][0], got[names[0]][1] = got[names[0]][1], got[names[0]][0]

    def w0_w1_swap(got):  # gate <-> up inside the packed w0_w1 tensor: the two halves of dim -3 blocks
        for c in range(4):
            got[names[0]][c] = got[names[0]][c].flip(-4) if got[names[0]][c].shape[-4] > 1 else got[names[0]][c].flip(2)

    def w2_into_w0_w1(got):
        got[names[0]], got[names[1]] = got[names[1]], got[names[0]]

    for mutate in (chip_swap, w0_w1_swap, w2_into_w0_w1):
        assert not all(check_experts(tiny_ckpt, unit_dir, 4, names, mutate=mutate).values()), mutate.__name__
    ep2 = convert_recipe(tiny_ckpt, tmp_path / "ep2", "layer00", "experts_ep2tp2", Flags(moe_split="both"))
    assert not all(
        check_experts(tiny_ckpt, ep2, 4, ("experts_ep2tp2_w0_w1", "experts_ep2tp2_w2")).values()
    )  # ep2 files vs the ep4 consumer


def test_embedding_and_lm_head_files_are_what_the_embhead_loaders_build(tiny_ckpt, tmp_path):
    g = convert_recipe(tiny_ckpt, tmp_path, "global", "embedding")
    convert_recipe(tiny_ckpt, tmp_path, "global", "lm_head")
    res = check_embedding_head(tiny_ckpt, {"global": g})
    assert len(res) == 5 and all(res.values()), res


def test_ple_files_are_what_ple_host_weights_and_ple_device_build(rg, tmp_path):
    unit_dir = convert_recipe(rg, tmp_path, "layer01", "ple")
    res = check_ple(rg, 1, unit_dir)
    assert all(res.values()), [k for k, v in res.items() if not v]


def test_mtp_fuse_files_feed_the_oracle_input_fusion(rg, tmp_path):
    unit_dir = convert_recipe(rg, tmp_path, "mtp0", "mtp_fuse")
    res = check_mtp(rg, unit_dir)
    assert all(res.values()), res


def test_converter_shapes_equal_the_planned_dense_shapes(rg, tmp_path):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import DENSE_SHAPES

    shapes = {}
    for unit, recipe in (("layer00", "gdn"), ("layer00", "shared"), ("layer00", "router"), ("layer03", "qsa")):
        d = convert_recipe(rg, tmp_path, unit, recipe)
        for o in RECIPES[recipe].outputs:
            shapes[o] = tuple(store.read_entry(d, o)["shape"])
    for name in ("gdn_in", "gdn_out", "shared_gate_up", "shared_down", "qsa_qkvgi", "qsa_out", "router"):
        assert shapes[name] == DENSE_SHAPES[name], name


# ---------------------------------------------------------------------------------------------- real layers 3 and 7
real = pytest.mark.skipif(os.environ.get("QWEN4_WCONV_REAL") != "1", reason="set QWEN4_WCONV_REAL=1")


@pytest.fixture(scope="module")
def real_ckpt():
    from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint

    root = Path(os.environ.get("QWEN4_CHECKPOINT", SNAPSHOT))
    if not (root / "model.safetensors.index.json").is_file():
        pytest.skip(f"no checkpoint at {root}")
    run.limit_resources(6, os.environ.get("QWEN4_WCONV_CPUS", "10-15"))
    return Qwen4Checkpoint(root)


@real
@pytest.mark.parametrize("layer", [3, 7])
def test_real_qsa_layer_is_what_the_qsa_chain_builds_itself(real_ckpt, tmp_path, layer):
    unit_dir = convert_recipe(real_ckpt, tmp_path, f"layer{layer:02d}", "qsa")
    results = check_qsa_against_the_chain(real_ckpt, f"model.language_model.layers.{layer}", unit_dir)
    assert len(results) == 24 and all(results.values()), [k for k, v in results.items() if not v]
    legacy = convert_recipe(real_ckpt, tmp_path / "legacy", f"layer{layer:02d}", "qsa", Flags(qsa_order="legacy"))
    bad = check_qsa_against_the_chain(real_ckpt, f"model.language_model.layers.{layer}", legacy)
    assert not any(v for k, v in bad.items() if "qsa_qkvgi" in k)  # mutation: the old order is detected on real weights


@real
def test_real_gdn_hc_moe_ple_mtp_files_equal_the_consumers(real_ckpt, tmp_path):
    """Real layers: GDN 0 + 2, QSA 3, HC attn/mlp 0, 3 + final mixer, router/shared 0, 3, PLE 1, MTP fuse; EP4 experts of layer 0."""
    from models.demos.blackhole.qwen4_35b_a3b.checkpoint import FINAL_MIXER_PREFIX

    rows = {}
    for layer in (0, 2):
        d = convert_recipe(real_ckpt, tmp_path, f"layer{layer:02d}", "gdn")
        rows[f"gdn L{layer}"] = check_gdn(real_ckpt, f"model.language_model.layers.{layer}", d)
    for layer in (0, 3):
        for which, sub in (("attn", "attn_hyper_connection"), ("mlp", "mlp_hyper_connection")):
            d = convert_recipe(real_ckpt, tmp_path, f"layer{layer:02d}", f"hc_{which}")
            rows[f"hc_{which} L{layer}"] = check_hc(real_ckpt, f"model.language_model.layers.{layer}", d, which, sub)
        convert_recipe(real_ckpt, tmp_path, f"layer{layer:02d}", "router")
        d = convert_recipe(real_ckpt, tmp_path, f"layer{layer:02d}", "shared")
        rows[f"router+shared L{layer}"] = check_moe_small(real_ckpt, layer, d)
    d = convert_recipe(real_ckpt, tmp_path, "global", "hc_mixer")
    rows["hc_mixer"] = check_hc(real_ckpt, FINAL_MIXER_PREFIX, d, "mixer", None)
    d = convert_recipe(real_ckpt, tmp_path, "layer01", "ple")
    rows["ple L1"] = check_ple(real_ckpt, 1, d)
    d = convert_recipe(real_ckpt, tmp_path, "mtp0", "mtp_fuse")
    rows["mtp_fuse"] = check_mtp(real_ckpt, d)
    d = convert_recipe(real_ckpt, tmp_path, "layer00", "experts_ep4")
    rows["experts_ep4 L0"] = check_experts(real_ckpt, d, 4, ("experts_w0_w1", "experts_w2"))
    bad = {k: [x for x, v in r.items() if not v] for k, r in rows.items() if not all(r.values())}
    assert not bad, bad
    print("REAL CONTRACT ROWS", {k: len(r) for k, r in rows.items()})


@real
def test_real_embedding_and_lm_head_files_equal_the_embhead_loaders(real_ckpt, tmp_path):
    convert_recipe(real_ckpt, tmp_path, "global", "embedding")
    d = convert_recipe(real_ckpt, tmp_path, "global", "lm_head")
    res = check_embedding_head(real_ckpt, {"global": d})
    assert all(res.values()), res
