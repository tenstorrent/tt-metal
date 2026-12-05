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
from pathlib import Path
from unittest import mock

import pytest
import torch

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
