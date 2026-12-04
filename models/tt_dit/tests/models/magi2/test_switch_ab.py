# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Stage 4 session 21: same-job A/B of runtime switches at full size (test_full_size_a69_ab's CFG step, untraced).
MAGI2_SW_AB = "name:module.DICT.key=value,module.DICT.key=value;name2:..." (module in the magi2 transformer package,
DICT a module-level switch dict such as a69_kernels.A69 or transformer_magi2.R2X). The first configuration is the
reference. Each is warmed up once, then MAGI2_AB_REPS rounds over all configurations in turn (alternated). Per
configuration: step times, and the outputs vs the reference (PCC, max diff, bit-identical). Writes switch_ab.json."""

import importlib
import json
import os
import time

import torch
import ttnn
from loguru import logger

from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import FULL_SECONDS, MESH, _ckpt, _pcc

PKG = "models.tt_dit.models.transformers.magi2"


def _parse(spec: str) -> list[tuple[dict, str, object]]:
    out = []
    for item in [s for s in spec.split(",") if s]:
        path, val = item.split("=", 1)
        mod, dct, key = path.split(".")
        d = getattr(importlib.import_module(f"{PKG}.{mod}"), dct)
        old = d[key]
        out.append((d, key, bool(int(val)) if isinstance(old, bool) else type(old)(val)))
    return out


@MESH
def test_full_size_switch_ab(mesh_device):
    from models.tt_dit.models.transformers.magi2.transformer_magi2 import PreviewSequencePair
    from models.tt_dit.pipelines.magi2.pipeline_magi2 import Magi2Pipeline
    from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import HEIGHT, SEED, TEXT_TOKENS, WIDTH

    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    reps = int(os.environ.get("MAGI2_AB_REPS", "3"))
    specs = [tuple(s.split(":", 1)) for s in os.environ.get("MAGI2_SW_AB", "base:").split(";") if ":" in s]
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model, cfg = pipe.transformer, pipe.config
    model.speculate, model.trace = False, False
    (t_len, h, w), n_audio = pipe.latent_shape(seconds, WIDTH, HEIGHT)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    seqs = model.cfg_sequences((t_len, h, w), n_audio, list(TEXT_TOKENS))
    rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
    pair, pair_rows = PreviewSequencePair(*seqs), model.pair_text_rows(rows)

    # every switch any configuration touches, with its default
    defaults = {(id(d), k): (d, k, d[k]) for _, s in specs for d, k, _ in _parse(s)}

    def apply(spec):
        for d, k, v in defaults.values():
            d[k] = v
        for d, k, v in _parse(spec):
            d[k] = v

    def step(spec):
        apply(spec)
        t0 = time.time()
        out = model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        return time.time() - t0, [tuple(t.clone() for t in o) for o in out]

    res, outs = {}, {}
    for name, spec in specs:  # warm-up (compile, first-call self-checks)
        res[name] = {"spec": spec, "times": [], "first_s": round(step(spec)[0], 4)}
        res[name]["engaged"] = all(d[k] == v for d, k, v in _parse(spec))  # a switch may turn itself off
    for _ in range(reps):
        for name, spec in specs:
            dt, outs[name] = step(spec)
            res[name]["times"].append(round(dt, 4))
            logger.info(f"SW AB {name}: {dt:.4f} s")
    ref = outs[specs[0][0]]
    for name, _ in specs:
        r = res[name]
        r["mean_s"] = round(sum(r["times"]) / reps, 4)
        cmp = []
        for o1, o2 in zip(outs[name], ref):
            for a, b in zip(o1, o2):
                cmp.append({"pcc": _pcc(a, b), "max_diff": float((a.double() - b.double()).abs().max()),
                            "bit_identical": bool(torch.equal(a, b))})  # fmt: skip
        r["vs_ref"] = cmp
        logger.info(f"SW AB {name}: mean {r['mean_s']} s, engaged {r['engaged']}, "
                    f"bit-identical {all(c['bit_identical'] for c in cmp)}")  # fmt: skip
    apply(specs[0][1])
    logger.info(f"SW AB {json.dumps(res)}")
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "switch_ab.json"), "w") as f:
        json.dump(res, f, indent=1)
