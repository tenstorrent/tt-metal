# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Generate deterministic upstream Mol-1 feature, noise-pack, and reference fixtures.

Runs upstream ``molence/Mol-1`` featurization (``get_inference_dataloader``) and
optional CPU reference execution (BF16 autocast trunk + FP32 diffusion, distogram,
and confidence head) and serializes pure CPU PyTorch tensors and Python primitives
so downstream TTNN tests can load them with ``torch.load(..., weights_only=False)``
without requiring Biotite, RDKit, or other bioinformatics packages.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate pure-tensor Mol-1 featurization and upstream reference fixtures."
    )
    parser.add_argument(
        "--mol1-src",
        type=str,
        required=True,
        help="Path to upstream molence/Mol-1 source repository.",
    )
    parser.add_argument(
        "--mol-root-dir",
        type=str,
        required=True,
        help="Path to MOL_ROOT_DIR containing extracted common/ reference files.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to mol-1-base.pt checkpoint.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Directory to write generated .pt fixture files.",
    )
    parser.add_argument(
        "--workloads",
        type=str,
        default="7r6r,9fm7,7wux",
        help="Comma-separated workload names to featurize (default: 7r6r,9fm7,7wux).",
    )
    parser.add_argument(
        "--run-ref",
        type=str,
        default="7r6r",
        help="Comma-separated workload names to run full upstream Mol-1 reference on (default: 7r6r).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=101,
        help="Deterministic seed for MSA sampling and diffusion noise pack (default: 101).",
    )
    parser.add_argument(
        "--n-cycle",
        type=int,
        default=20,
        help="Number of trunk recycling cycles for reference run (default: 20).",
    )
    parser.add_argument(
        "--n-step",
        type=int,
        default=200,
        help="Number of diffusion denoising steps for reference run (default: 200).",
    )
    parser.add_argument(
        "--n-sample",
        type=int,
        default=5,
        help="Number of diffusion samples for reference run (default: 5).",
    )
    return parser.parse_args()


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _to_pure_cpu(obj: Any) -> Any:
    """Recursively convert tensors/numpy values to pure CPU tensors or Python primitives."""
    if isinstance(obj, torch.Tensor):
        t = obj.detach().cpu()
        return t
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(obj).cpu()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _to_pure_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_pure_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_pure_cpu(v) for v in obj)
    if isinstance(obj, (int, float, bool, str)) or obj is None:
        return obj
    raise TypeError(f"Unsupported non-primitive type in serialized fixture: {type(obj)!r}")


def _sanitize_summary_dict(d: dict[str, Any]) -> dict[str, Any]:
    """Convert upstream summary_confidence dict entries to pure Python floats / CPU tensors."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, torch.Tensor):
            t = v.detach().cpu()
            if t.ndim == 0:
                out[k] = float(t.item())
            else:
                out[k] = t.float()
        elif isinstance(v, np.generic):
            out[k] = float(v.item())
        elif isinstance(v, np.ndarray):
            out[k] = torch.from_numpy(v).cpu().float()
        elif isinstance(v, dict):
            out[k] = _sanitize_summary_dict(v)
        elif isinstance(v, (int, float, bool, str)) or v is None:
            out[k] = v
        else:
            out[k] = _to_pure_cpu(v)
    return out


def _atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)
    size_mb = path.stat().st_size / (1024 * 1024)
    _log(f"Saved {path} ({size_mb:.2f} MiB)")


def _compute_pcc_and_rmse(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, float]:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    diff = af - bf
    rmse = float(torch.sqrt(torch.mean(diff * diff)).item())
    std = float(bf.std().item())
    rmse_over_std = rmse / max(std, 1e-12)
    am = af - af.mean()
    bm = bf - bf.mean()
    denom = float((am.norm() * bm.norm()).item())
    pcc = float((torch.dot(am, bm).item() / denom)) if denom > 0 else 1.0
    return pcc, rmse, rmse_over_std


def _assert_finite(name: str, t: torch.Tensor) -> None:
    if not torch.isfinite(t).all():
        n_nan = int(torch.isnan(t).sum().item())
        n_inf = int(torch.isinf(t).sum().item())
        raise RuntimeError(f"Non-finite values in {name}: nan={n_nan}, inf={n_inf}")


def _deep_update(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = copy.deepcopy(v)
    return dst


def _resolve_workload_spec(mol1_src: Path, name: str) -> tuple[Path, bool, bool]:
    """Return (json_path, use_msa, try_template) for a named upstream example."""
    example_json = mol1_src / "examples" / "example.json"
    example_9fm7 = mol1_src / "examples" / "examples_with_template" / "example_9fm7.json"
    if name == "7r6r":
        return example_json, True, False
    if name == "7wux":
        return example_json, True, False
    if name == "9fm7":
        return example_9fm7, True, True
    if name == "7pzb":
        return example_json, True, False
    raise ValueError(f"Unknown workload {name!r}; expected one of: 7r6r, 9fm7, 7wux, 7pzb")


def _extract_single_sample_json(
    source_json: Path,
    sample_name: str,
    mol1_src: Path,
    tmp_dir: Path,
) -> Path:
    """Extract one sample from an upstream JSON and resolve relative MSA/template paths."""
    with open(source_json, "r", encoding="utf-8") as f:
        entries = json.load(f)
    matched = [entry for entry in entries if entry.get("name") == sample_name]
    if not matched:
        available = [entry.get("name") for entry in entries]
        raise KeyError(
            f"Workload {sample_name!r} not found in {source_json} (available: {available})"
        )
    sample = copy.deepcopy(matched[0])
    path_keys = ("pairedMsaPath", "unpairedMsaPath", "templatesPath", "msaPath")
    for seq_item in sample.get("sequences", []):
        for chain_dict in seq_item.values():
            if not isinstance(chain_dict, dict):
                continue
            for pk in path_keys:
                val = chain_dict.get(pk)
                if isinstance(val, str) and val and not os.path.isabs(val):
                    resolved = (mol1_src / val).resolve()
                    chain_dict[pk] = str(resolved)
    out_json = tmp_dir / f"{sample_name}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump([sample], f, indent=2)
    return out_json


def _build_mol_configs(
    *,
    input_json_path: str,
    dump_dir: str,
    use_msa: bool,
    use_template: bool,
    n_cycle: int,
    n_step: int,
    n_sample: int,
    weights_path: str,
) -> Any:
    """Build upstream mol-1-base ConfigDict matching inference defaults on CPU."""
    from mol.config.base import configs as configs_base
    from mol.config.data import data_configs
    from mol.config.inference import inference_configs
    from mol.config.model_type import model_configs
    from mol.config.parser import parse_configs

    base = {
        **copy.deepcopy(configs_base),
        "data": copy.deepcopy(data_configs),
        **copy.deepcopy(inference_configs),
    }
    _deep_update(base, copy.deepcopy(model_configs["mol-1-base"]))
    configs = parse_configs(configs=base, arg_str="", fill_required_with_null=True)

    configs.model_name = "mol-1-base"
    configs.device = "cpu"
    configs.input_json_path = input_json_path
    configs.dump_dir = dump_dir
    configs.load_checkpoint_path = weights_path
    configs.num_workers = 0
    configs.use_msa = use_msa
    configs.use_template = use_template
    configs.msa_pair_as_unpair = True
    configs.use_rna_msa = False
    configs.triangle_multiplicative = "torch"
    configs.triangle_attention = "torch"
    configs.mc_dropout_apply_rate = 0.0
    configs.mc_dropout_rate = 0.0
    configs.enable_tf32 = False
    configs.enable_efficient_fusion = True
    configs.enable_diffusion_shared_vars_cache = True
    configs.diffusion_cache_mode = "full"
    configs.skip_amp.sample_diffusion = True
    configs.skip_amp.confidence_head = True
    configs.model.N_cycle = n_cycle
    configs.sample_diffusion.N_step = n_step
    configs.sample_diffusion.N_sample = n_sample
    configs.infer_setting.sample_diffusion_chunk_size = n_sample
    return configs


def _run_dataloader_once(configs: Any) -> tuple[dict[str, Any], Any]:
    from mol.data.inference.infer_dataloader import get_inference_dataloader

    dataloader = get_inference_dataloader(configs=configs)
    batches = list(dataloader)
    if len(batches) != 1:
        raise RuntimeError(f"Expected 1 sample from dataloader, got {len(batches)}")
    data, atom_array, error_message = batches[0][0]
    if error_message:
        raise RuntimeError(f"Upstream dataloader error: {error_message}")
    if atom_array is None:
        raise RuntimeError("Upstream dataloader returned atom_array=None")
    return data, atom_array


def _featurize_workload(
    *,
    name: str,
    mol1_src: Path,
    weights_path: str,
    out_dir: Path,
    tmp_dir: Path,
    n_cycle: int,
    n_step: int,
    n_sample: int,
) -> dict[str, Any]:
    from mol.model.mol import update_input_feature_dict
    from mol.model.modules.embedders import RelativePositionEncoding

    source_json, use_msa, try_template = _resolve_workload_spec(mol1_src, name)
    sample_json = _extract_single_sample_json(source_json, name, mol1_src, tmp_dir)
    dump_dir = str(tmp_dir / f"dump_{name}")
    os.makedirs(dump_dir, exist_ok=True)

    t0 = time.perf_counter()
    template_fallback_reason: str | None = None
    used_template = False

    if try_template:
        _log(f"[{name}] Featurizing with use_msa={use_msa}, use_template=True ...")
        try:
            cfg = _build_mol_configs(
                input_json_path=str(sample_json),
                dump_dir=dump_dir,
                use_msa=use_msa,
                use_template=True,
                n_cycle=n_cycle,
                n_step=n_step,
                n_sample=n_sample,
                weights_path=weights_path,
            )
            data, atom_array = _run_dataloader_once(cfg)
            if "template_aatype" in data["input_feature_dict"]:
                used_template = True
            else:
                template_fallback_reason = (
                    "Template featurization returned no template_aatype; fell back to use_template=False."
                )
                _log(f"[{name}] WARN: {template_fallback_reason}")
        except Exception as exc:
            template_fallback_reason = f"{type(exc).__name__}: {exc}".splitlines()[0]
            _log(
                f"[{name}] WARN: use_template=True failed ({template_fallback_reason}); "
                "falling back cleanly to use_template=False."
            )
            cfg = _build_mol_configs(
                input_json_path=str(sample_json),
                dump_dir=dump_dir,
                use_msa=use_msa,
                use_template=False,
                n_cycle=n_cycle,
                n_step=n_step,
                n_sample=n_sample,
                weights_path=weights_path,
            )
            data, atom_array = _run_dataloader_once(cfg)
    else:
        _log(f"[{name}] Featurizing with use_msa={use_msa}, use_template=False ...")
        cfg = _build_mol_configs(
            input_json_path=str(sample_json),
            dump_dir=dump_dir,
            use_msa=use_msa,
            use_template=False,
            n_cycle=n_cycle,
            n_step=n_step,
            n_sample=n_sample,
            weights_path=weights_path,
        )
        data, atom_array = _run_dataloader_once(cfg)

    feat_dict = data["input_feature_dict"]
    # Populate relp, d_lm, v_lm, pad_info exactly as upstream Mol.forward does.
    rpe = RelativePositionEncoding(r_max=32, s_max=2, c_z=448)
    feat_dict = rpe.generate_relp(feat_dict)
    feat_dict = update_input_feature_dict(feat_dict)

    pure_feat_dict = _to_pure_cpu(feat_dict)
    atom_metadata = {
        "atom_name": [str(x) for x in atom_array.atom_name],
        "res_name": [str(x) for x in atom_array.res_name],
        "res_id": [int(x) for x in atom_array.res_id],
        "chain_id": [str(x) for x in atom_array.chain_id],
        "element": [str(x) for x in atom_array.element],
        "hetero": [bool(x) for x in atom_array.hetero],
    }
    meta: dict[str, Any] = {
        "name": str(data["sample_name"]),
        "n_token": int(data["N_token"].item()),
        "n_atom": int(data["N_atom"].item()),
        "n_msa": int(data["N_msa"].item()),
        "n_asym": int(data["N_asym"].item()),
        "has_templates": "template_aatype" in pure_feat_dict,
        "used_template": used_template,
        "entity_poly_type": {str(k): str(v) for k, v in data["entity_poly_type"].items()},
    }
    if template_fallback_reason is not None:
        meta["template_fallback_reason"] = template_fallback_reason

    fixture = {
        "input_feature_dict": pure_feat_dict,
        "atom_metadata": atom_metadata,
        "meta": meta,
    }
    out_path = out_dir / f"{name}_features.pt"
    _atomic_torch_save(fixture, out_path)
    elapsed = time.perf_counter() - t0
    _log(
        f"[{name}] Featurization done in {elapsed:.2f}s: "
        f"N_token={meta['n_token']}, N_atom={meta['n_atom']}, "
        f"N_msa={meta['n_msa']}, N_asym={meta['n_asym']}, "
        f"has_templates={meta['has_templates']}, keys={len(pure_feat_dict)}"
    )
    return fixture


def _generate_noise_pack(
    *,
    seed: int,
    n_cycle: int,
    n_step: int,
    n_sample: int,
    n_msa: int,
    n_atom: int,
    msa_cutoff: int = 16384,
) -> dict[str, Any]:
    """Generate deterministic MSA cycle indices and diffusion sampling noise pack."""
    msa_gen = torch.Generator().manual_seed(seed)
    msa_indices_per_cycle: list[torch.Tensor] = []
    for _ in range(n_cycle):
        sample_size = int(
            torch.randint(
                low=min(1, n_msa),
                high=n_msa + 1,
                size=(1,),
                generator=msa_gen,
            ).item()
        )
        indices = torch.randperm(n=n_msa, generator=msa_gen)[:sample_size]
        if msa_cutoff > 0:
            indices = indices[:msa_cutoff]
        msa_indices_per_cycle.append(indices.to(torch.long).cpu())

    diff_gen = torch.Generator().manual_seed(seed)
    x_init = torch.randn((n_sample, n_atom, 3), generator=diff_gen, dtype=torch.float32)
    trans_vectors = torch.randn((n_step, n_sample, 3), generator=diff_gen, dtype=torch.float32)
    step_noise = torch.randn((n_step, n_sample, n_atom, 3), generator=diff_gen, dtype=torch.float32)

    rot_rng = np.random.default_rng(seed)
    rot_np = Rotation.random(num=n_step * n_sample, random_state=rot_rng).as_matrix()
    rot_matrices = torch.from_numpy(rot_np.reshape(n_step, n_sample, 3, 3)).to(torch.float32)

    return {
        "seed": seed,
        "n_cycle": n_cycle,
        "n_step": n_step,
        "n_sample": n_sample,
        "n_msa": n_msa,
        "n_atom": n_atom,
        "msa_indices_per_cycle": msa_indices_per_cycle,
        "x_init": x_init,
        "rot_matrices": rot_matrices,
        "trans_vectors": trans_vectors,
        "step_noise": step_noise,
    }


def _load_upstream_model(configs: Any, weights_path: str) -> Any:
    from mol.model.mol import Mol

    t0 = time.perf_counter()
    _log(f"Instantiating upstream Mol model and loading weights from {weights_path} ...")
    model = Mol(configs).to(torch.device("cpu"))
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["model"]
    first_key = next(iter(state_dict.keys()))
    if first_key.startswith("module."):
        state_dict = {k[len("module.") :]: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    _log(f"Loaded upstream Mol-1 ({n_params:.2f}M params) in {time.perf_counter() - t0:.2f}s")
    return model


@torch.no_grad()
def _run_trunk_cycles(
    *,
    model: Any,
    input_feature_dict: dict[str, Any],
    msa_indices_per_cycle: list[torch.Tensor],
    n_cycle: int,
    use_bf16_autocast: bool,
    tag: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Run upstream Mol trunk cycle-by-cycle with deterministic MSA row indices."""
    import mol.model.modules.pairformer as pairformer_mod

    chunk_size = model.configs.infer_setting.chunk_size
    msa_pair_transition_chunk_size = model._pair_transition_chunk_size(
        "msa_pair_transition_chunk_size", chunk_size
    )
    pairmixer_transition_chunk_size = model._pair_transition_chunk_size(
        "trunk_pairmixer_transition_chunk_size", chunk_size
    )
    pairformer_transition_chunk_size = model._pair_transition_chunk_size(
        "trunk_pairformer_transition_chunk_size", chunk_size
    )

    current_indices: list[torch.Tensor | None] = [None]
    orig_msa_sampler = pairformer_mod.sample_msa_feature_dict_random_without_replacement

    def _deterministic_msa_sampler(
        feat_dict: dict[str, torch.Tensor],
        dim_dict: dict[str, int],
        cutoff: int = 512,
        lower_bound: int = 1,
        strategy: str = "random",
    ) -> dict[str, torch.Tensor]:
        del cutoff, lower_bound, strategy
        idx = current_indices[0]
        assert idx is not None
        return {
            feat_name: torch.index_select(input=feat_dict[feat_name], dim=dim, index=idx)
            for feat_name, dim in dim_dict.items()
        }

    t_trunk_start = time.perf_counter()
    pairformer_mod.sample_msa_feature_dict_random_without_replacement = _deterministic_msa_sampler
    try:
        amp_ctx = (
            torch.autocast(device_type="cpu", dtype=torch.bfloat16)
            if use_bf16_autocast
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            s_inputs = model.input_embedder(
                input_feature_dict, inplace_safe=False, chunk_size=chunk_size
            )
            s_init = model.linear_no_bias_sinit(s_inputs)
            z_init = (
                model.linear_no_bias_zinit1(s_init)[..., None, :]
                + model.linear_no_bias_zinit2(s_init)[..., None, :, :]
            )
            z_init = z_init + model.relative_position_encoding(input_feature_dict["relp"])
            z_init = z_init + model.linear_no_bias_token_bond(
                input_feature_dict["token_bonds"].unsqueeze(dim=-1)
            )
            z = torch.zeros_like(z_init)
            s = torch.zeros_like(s_init)

            s_cycle1: torch.Tensor | None = None
            z_cycle1: torch.Tensor | None = None

            for cycle_no in range(n_cycle):
                t_c0 = time.perf_counter()
                current_indices[0] = msa_indices_per_cycle[cycle_no]
                z = z_init + model.linear_no_bias_z_cycle(model.layernorm_z_cycle(z))
                if model.template_embedder.n_blocks > 0:
                    t_out = model.template_embedder(
                        input_feature_dict,
                        z,
                        triangle_multiplicative="torch",
                        triangle_attention="torch",
                        inplace_safe=True,
                        chunk_size=chunk_size,
                    )
                    if isinstance(t_out, torch.Tensor):
                        z += t_out
                z = model.msa_module(
                    input_feature_dict,
                    z,
                    s_inputs,
                    pair_mask=None,
                    triangle_multiplicative="torch",
                    triangle_attention="torch",
                    inplace_safe=True,
                    chunk_size=chunk_size,
                    pair_transition_chunk_size=msa_pair_transition_chunk_size,
                )
                s = s_init + model.linear_no_bias_s(model.layernorm_s(s))
                s, z = model.pairformer_stack(
                    s,
                    z,
                    pair_mask=None,
                    triangle_multiplicative="torch",
                    triangle_attention="torch",
                    inplace_safe=True,
                    chunk_size=chunk_size,
                    pairmixer_transition_chunk_size=pairmixer_transition_chunk_size,
                    pairformer_transition_chunk_size=pairformer_transition_chunk_size,
                )
                if cycle_no == 0:
                    s_cycle1 = s.detach().float().cpu().clone()
                    z_cycle1 = z.detach().float().cpu().clone()
                dt_c = time.perf_counter() - t_c0
                dt_total = time.perf_counter() - t_trunk_start
                _log(
                    f"[{tag}] trunk cycle {cycle_no + 1:2d}/{n_cycle} "
                    f"(n_msa={len(msa_indices_per_cycle[cycle_no])}) "
                    f"cycle={dt_c:.2f}s elapsed={dt_total:.2f}s"
                )
    finally:
        pairformer_mod.sample_msa_feature_dict_random_without_replacement = orig_msa_sampler

    trunk_elapsed = time.perf_counter() - t_trunk_start
    assert s_cycle1 is not None and z_cycle1 is not None
    return (
        s_inputs.detach().float().cpu().clone(),
        s_cycle1,
        z_cycle1,
        s.detach().float().cpu().clone(),
        z.detach().float().cpu().clone(),
        trunk_elapsed,
    )


@torch.no_grad()
def _run_upstream_reference(
    *,
    name: str,
    fixture: dict[str, Any],
    weights_path: str,
    out_dir: Path,
    seed: int,
    n_cycle: int,
    n_step: int,
    n_sample: int,
) -> None:
    from mol.model import sample_confidence
    from mol.model.utils import rot_vec_mul

    meta = fixture["meta"]
    n_token = meta["n_token"]
    n_atom = meta["n_atom"]
    n_msa = meta["n_msa"]

    noise_pack = _generate_noise_pack(
        seed=seed,
        n_cycle=n_cycle,
        n_step=n_step,
        n_sample=n_sample,
        n_msa=n_msa,
        n_atom=n_atom,
        msa_cutoff=16384,
    )
    noise_path = out_dir / f"{name}_noise_pack.pt"
    _atomic_torch_save(noise_pack, noise_path)

    configs = _build_mol_configs(
        input_json_path="",
        dump_dir="",
        use_msa=True,
        use_template=bool(meta["has_templates"]),
        n_cycle=n_cycle,
        n_step=n_step,
        n_sample=n_sample,
        weights_path=weights_path,
    )
    model = _load_upstream_model(configs, weights_path)

    input_feature_dict = fixture["input_feature_dict"]
    timings: dict[str, float] = {}
    t_total_start = time.perf_counter()

    # 1. Trunk under CPU BF16 autocast (matching CUDA production BF16 trunk AMP)
    _log(f"[{name}] Running BF16-autocast trunk ({n_cycle} cycles, N_token={n_token}) ...")
    s_inputs, s_cycle1, z_cycle1, s_trunk, z_trunk, trunk_sec = _run_trunk_cycles(
        model=model,
        input_feature_dict=input_feature_dict,
        msa_indices_per_cycle=noise_pack["msa_indices_per_cycle"],
        n_cycle=n_cycle,
        use_bf16_autocast=True,
        tag=f"{name}/bf16",
    )
    timings["trunk"] = trunk_sec
    for k, v in (
        ("s_inputs", s_inputs),
        ("s_cycle1", s_cycle1),
        ("z_cycle1", z_cycle1),
        ("s_trunk", s_trunk),
        ("z_trunk", z_trunk),
    ):
        _assert_finite(k, v)

    # 2. Diffusion, Distogram, and ConfidenceHead in pure FP32 (matching skip_amp=True for N <= 2560)
    with torch.autocast(device_type="cpu", enabled=False):
        t_diff_start = time.perf_counter()
        _log(f"[{name}] Preparing FP32 diffusion caches (full cache mode) ...")
        noise_schedule = model.inference_noise_scheduler(
            N_step=n_step, device=torch.device("cpu"), dtype=torch.float32
        )
        pair_z = model.diffusion_module.diffusion_conditioning.prepare_cache(
            input_feature_dict["relp"], z_trunk, False
        )
        p_lm, c_l = model.diffusion_module.atom_attention_encoder.prepare_cache(
            ref_pos=input_feature_dict["ref_pos"],
            ref_charge=input_feature_dict["ref_charge"],
            ref_mask=input_feature_dict["ref_mask"],
            ref_element=input_feature_dict["ref_element"],
            ref_atom_name_chars=input_feature_dict["ref_atom_name_chars"],
            atom_to_token_idx=input_feature_dict["atom_to_token_idx"],
            d_lm=input_feature_dict["d_lm"],
            v_lm=input_feature_dict["v_lm"],
            pad_info=input_feature_dict["pad_info"],
            r_l=True,
            z=pair_z,
            inplace_safe=False,
        )
        projected_pair_biases = model.diffusion_module.prepare_projected_pair_biases(
            pair_z=pair_z,
            enable_efficient_fusion=model.enable_efficient_fusion,
        )
        cache_sec = time.perf_counter() - t_diff_start
        timings["diffusion_cache"] = cache_sec
        _log(f"[{name}] Diffusion caches ready in {cache_sec:.2f}s; starting {n_step} steps (N_sample={n_sample}) ...")

        gamma0 = float(configs.sample_diffusion.gamma0)
        gamma_min = float(configs.sample_diffusion.gamma_min)
        noise_scale_lambda = float(configs.sample_diffusion.noise_scale_lambda)
        step_scale_eta = float(configs.sample_diffusion.step_scale_eta)
        attn_chunk_size = configs.infer_setting.chunk_size

        x_l = noise_schedule[0] * noise_pack["x_init"]
        rot_matrices = noise_pack["rot_matrices"]
        trans_vectors = noise_pack["trans_vectors"]
        step_noise = noise_pack["step_noise"]

        diff_step0_x_noisy: torch.Tensor | None = None
        diff_step0_t_hat: torch.Tensor | None = None
        diff_step0_x_denoised: torch.Tensor | None = None

        t_loop_start = time.perf_counter()
        for step_i, (c_tau_last, c_tau) in enumerate(
            zip(noise_schedule[:-1], noise_schedule[1:])
        ):
            # Deterministic centre_random_augmentation matching mol/model/utils.py
            x_centered = x_l - torch.mean(x_l, dim=-2, keepdim=True)
            r = rot_matrices[step_i].unsqueeze(-3).expand(n_sample, n_atom, 3, 3)
            x_l = rot_vec_mul(r=r, t=x_centered) + trans_vectors[step_i].unsqueeze(-2)

            gamma = gamma0 if float(c_tau.item()) > gamma_min else 0.0
            t_hat_scalar = c_tau_last * (gamma + 1.0)
            delta_noise_level = torch.sqrt(t_hat_scalar**2 - c_tau_last**2)
            x_noisy = x_l + noise_scale_lambda * delta_noise_level * step_noise[step_i]
            t_hat = t_hat_scalar.reshape(1).expand(n_sample).to(torch.float32)

            x_denoised = model.diffusion_module(
                x_noisy=x_noisy,
                t_hat_noise_level=t_hat,
                input_feature_dict=input_feature_dict,
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=None,
                pair_z=pair_z,
                p_lm=p_lm,
                c_l=c_l,
                chunk_size=attn_chunk_size,
                inplace_safe=True,
                enable_efficient_fusion=model.enable_efficient_fusion,
                projected_pair_biases=projected_pair_biases,
            )

            if step_i == 0:
                diff_step0_x_noisy = x_noisy.detach().float().cpu().clone()
                diff_step0_t_hat = t_hat.detach().float().cpu().clone()
                diff_step0_x_denoised = x_denoised.detach().float().cpu().clone()

            delta = (x_noisy - x_denoised) / t_hat[..., None, None]
            dt = c_tau - t_hat
            x_l = x_noisy + step_scale_eta * dt[..., None, None] * delta

            step_num = step_i + 1
            if step_num == 1 or step_num % 25 == 0 or step_num == n_step:
                elapsed_diff = time.perf_counter() - t_loop_start
                _log(
                    f"[{name}] diffusion step {step_num:3d}/{n_step} "
                    f"elapsed={elapsed_diff:.2f}s ({elapsed_diff / step_num:.3f}s/step)"
                )

        coordinate = x_l.detach().float().cpu().clone()
        del projected_pair_biases, pair_z, p_lm, c_l
        timings["diffusion"] = time.perf_counter() - t_diff_start
        _assert_finite("coordinate", coordinate)

        # 3. Distogram head (FP32)
        t_dgram = time.perf_counter()
        distogram_logits = model.distogram_head(z_trunk).detach().float().cpu()
        contact_probs = sample_confidence.compute_contact_prob(
            distogram_logits=distogram_logits,
            **sample_confidence.get_bin_params(configs.loss.distogram),
        ).detach().float().cpu()
        timings["distogram"] = time.perf_counter() - t_dgram
        _assert_finite("distogram_logits", distogram_logits)
        _assert_finite("contact_probs", contact_probs)

        # 4. ConfidenceHead sample-by-sample (FP32)
        t_conf_start = time.perf_counter()
        _log(f"[{name}] Running FP32 ConfidenceHead ({n_sample} samples) ...")
        conf_head = model.confidence_head
        s_trunk_ln = conf_head.input_strunk_ln(torch.clamp(s_trunk, min=-512, max=512))
        z_conf_base = (
            conf_head.linear_no_bias_s1(s_inputs)[..., None, :, :]
            + conf_head.linear_no_bias_s2(s_inputs)[..., None, :]
            + z_trunk
        )
        x_rep_atom_mask = input_feature_dict["distogram_rep_atom_mask"].bool()
        x_pred_rep_coords = coordinate[..., x_rep_atom_mask, :]
        conf_pt_chunk = model._pair_transition_chunk_size(
            "confidence_pair_transition_chunk_size", configs.infer_setting.chunk_size
        )

        plddt_list, pae_list, pde_list, resolved_list = [], [], [], []
        for sample_i in range(n_sample):
            t_si = time.perf_counter()
            plddt_i, pae_i, pde_i, resolved_i = conf_head.memory_efficient_forward(
                input_feature_dict=input_feature_dict,
                s_trunk=s_trunk_ln.clone(),
                z_pair=z_conf_base.clone(),
                pair_mask=None,
                x_pred_rep_coords=x_pred_rep_coords[..., sample_i, :, :],
                triangle_multiplicative="torch",
                triangle_attention="torch",
                inplace_safe=True,
                chunk_size=configs.infer_setting.chunk_size,
                pair_transition_chunk_size=conf_pt_chunk,
            )
            plddt_list.append(plddt_i.detach().float().cpu())
            pae_list.append(pae_i.detach().float().cpu())
            pde_list.append(pde_i.detach().float().cpu())
            resolved_list.append(resolved_i.detach().float().cpu())
            _log(
                f"[{name}] confidence sample {sample_i + 1}/{n_sample} "
                f"sample={time.perf_counter() - t_si:.2f}s "
                f"elapsed={time.perf_counter() - t_conf_start:.2f}s"
            )

        plddt = torch.stack(plddt_list, dim=-3)
        pae = torch.stack(pae_list, dim=-4)
        pde = torch.stack(pde_list, dim=-4)
        resolved = torch.stack(resolved_list, dim=-3)
        timings["confidence"] = time.perf_counter() - t_conf_start
        for k, v in (("plddt", plddt), ("pae", pae), ("pde", pde), ("resolved", resolved)):
            _assert_finite(k, v)

        # 5. Summary confidence & full data
        summary_raw, full_data_raw = sample_confidence.compute_full_data_and_summary(
            configs=configs,
            pae_logits=pae,
            plddt_logits=plddt,
            pde_logits=pde,
            contact_probs=contact_probs,
            token_asym_id=input_feature_dict["asym_id"],
            token_has_frame=input_feature_dict["has_frame"],
            atom_coordinate=coordinate,
            atom_to_token_idx=input_feature_dict["atom_to_token_idx"],
            atom_is_polymer=1 - input_feature_dict["is_ligand"],
            N_recycle=n_cycle,
            interested_atom_mask=None,
            return_full_data=True,
            mol_id=None,
            elements_one_hot=None,
        )

    timings["total"] = time.perf_counter() - t_total_start
    summary_confidence = [_sanitize_summary_dict(sc) for sc in summary_raw]
    atom_plddt = torch.stack(
        [fd["atom_plddt"].detach().float().cpu() for fd in full_data_raw], dim=0
    )
    _assert_finite("atom_plddt", atom_plddt)

    _log(f"[{name}] Upstream reference summary_confidence ({n_sample} samples):")
    for idx, sc in enumerate(summary_confidence):
        _log(
            f"  sample {idx}: pLDDT={sc['plddt']:.2f}, pTM={sc['ptm']:.4f}, "
            f"ipTM={sc['iptm']:.4f}, gPDE={sc['gpde']:.4f}, "
            f"has_clash={sc['has_clash']:.1f}, ranking_score={sc['ranking_score']:.4f}"
        )

    assert diff_step0_x_noisy is not None
    assert diff_step0_t_hat is not None
    assert diff_step0_x_denoised is not None

    ref_payload: dict[str, Any] = {
        "s_inputs": s_inputs,
        "s_cycle1": s_cycle1,
        "z_cycle1": z_cycle1,
        "s_trunk": s_trunk,
        "z_trunk": z_trunk,
        "diff_step0_x_noisy": diff_step0_x_noisy,
        "diff_step0_t_hat": diff_step0_t_hat,
        "diff_step0_x_denoised": diff_step0_x_denoised,
        "coordinate": coordinate,
        "distogram_logits": distogram_logits,
        "contact_probs": contact_probs,
        "plddt": plddt,
        "pae": pae,
        "pde": pde,
        "resolved": resolved,
        "summary_confidence": summary_confidence,
        "full_data": {"atom_plddt": atom_plddt},
        "timings": timings,
    }
    ref_path = out_dir / f"{name}_ref_bf16trunk.pt"
    _atomic_torch_save(ref_payload, ref_path)

    # BONUS: if 20-cycle BF16 trunk finished in < 6 minutes, run 1 cycle of pure FP32 trunk
    # to measure PyTorch's own BF16-vs-FP32 baseline drift.
    if timings["trunk"] < 360.0:
        _log(
            f"[{name}] BONUS: BF16 trunk took {timings['trunk']:.1f}s (< 360s); "
            "running 1-cycle pure FP32 trunk for BF16-vs-FP32 comparison ..."
        )
        _, s_c1_fp32, z_c1_fp32, _, _, fp32_c1_sec = _run_trunk_cycles(
            model=model,
            input_feature_dict=input_feature_dict,
            msa_indices_per_cycle=noise_pack["msa_indices_per_cycle"][:1],
            n_cycle=1,
            use_bf16_autocast=False,
            tag=f"{name}/fp32",
        )
        s_pcc, s_rmse, s_rel = _compute_pcc_and_rmse(s_cycle1, s_c1_fp32)
        z_pcc, z_rmse, z_rel = _compute_pcc_and_rmse(z_cycle1, z_c1_fp32)
        _log(
            f"[{name}] PyTorch BF16-vs-FP32 cycle 1 ({fp32_c1_sec:.2f}s): "
            f"s_cycle1 PCC={s_pcc:.6f} RMSE={s_rmse:.6f} RMSE/std={s_rel:.6f} | "
            f"z_cycle1 PCC={z_pcc:.6f} RMSE={z_rmse:.6f} RMSE/std={z_rel:.6f}"
        )
        ref_payload["bf16_vs_fp32_cycle1"] = {
            "s_cycle1_pcc": s_pcc,
            "s_cycle1_rmse": s_rmse,
            "s_cycle1_rmse_over_std": s_rel,
            "z_cycle1_pcc": z_pcc,
            "z_cycle1_rmse": z_rmse,
            "z_cycle1_rmse_over_std": z_rel,
            "fp32_cycle1_sec": fp32_c1_sec,
        }
        _atomic_torch_save(ref_payload, ref_path)
    else:
        _log(
            f"[{name}] Skipping BONUS FP32 cycle 1 (BF16 trunk took {timings['trunk']:.1f}s >= 360s)."
        )


def main() -> None:
    args = _parse_args()
    mol1_src = Path(args.mol1_src).resolve()
    mol_root_dir = Path(args.mol_root_dir).resolve()
    weights_path = str(Path(args.weights).resolve())
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Set required env vars BEFORE importing mol.* because mol.config.data reads MOL_ROOT_DIR at import time.
    os.environ["MOL_ROOT_DIR"] = str(mol_root_dir)
    os.environ["LAYERNORM_TYPE"] = "torch"
    if str(mol1_src) not in sys.path:
        sys.path.insert(0, str(mol1_src))

    _log(
        f"generate_fixtures starting: torch={torch.__version__}, "
        f"threads={torch.get_num_threads()}, mol1_src={mol1_src}, "
        f"mol_root_dir={mol_root_dir}, out_dir={out_dir}"
    )

    workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]
    run_ref_set = {w.strip() for w in args.run_ref.split(",") if w.strip()}

    fixtures: dict[str, dict[str, Any]] = {}
    orig_cwd = os.getcwd()
    try:
        os.chdir(mol1_src)
        with tempfile.TemporaryDirectory(prefix="mol1_feat_") as tmp:
            tmp_dir = Path(tmp)
            for name in workloads:
                fixtures[name] = _featurize_workload(
                    name=name,
                    mol1_src=mol1_src,
                    weights_path=weights_path,
                    out_dir=out_dir,
                    tmp_dir=tmp_dir,
                    n_cycle=args.n_cycle,
                    n_step=args.n_step,
                    n_sample=args.n_sample,
                )

        for name in workloads:
            if name in run_ref_set:
                _run_upstream_reference(
                    name=name,
                    fixture=fixtures[name],
                    weights_path=weights_path,
                    out_dir=out_dir,
                    seed=args.seed,
                    n_cycle=args.n_cycle,
                    n_step=args.n_step,
                    n_sample=args.n_sample,
                )
    finally:
        os.chdir(orig_cwd)

    _log("generate_fixtures completed successfully.")


if __name__ == "__main__":
    main()
