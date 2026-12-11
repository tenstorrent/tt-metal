# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""CPU reference for Ming-Image-0.2-Design text-to-image, for module-level comparisons.

Runs the public reference code (github.com/inclusionAI/Ming-Image) on CPU in bf16 with eager attention and
saves the inputs and outputs of every stage the tt_dit port compares against:

  tokenize -> MLLM prefill (BailingMoeV2, 20 layers, MultiRouter MoE, video_rope)
           -> 256 query-token final states -> proj_in -> connector (Qwen2, 28 layers) -> proj_out
           -> hidden_states[5, 12, 20] at the text positions -> proj_directvlm
           -> DiT caption input -> one DiT forward (one timestep) at a small resolution
           -> scheduler sigmas / timesteps (small size and production 2048x2048, 12 steps)

The code is imported unchanged from --code. It defaults to cuda:0 and wraps parts in torch.cuda.amp.autocast;
here every module is placed on CPU explicitly, and torch.cuda.amp.autocast disables itself without CUDA, so the
CPU run is plain bf16 (as with infer.py --device cpu --device-map none --attn-implementation eager).

Outputs: <out>/<name>.pt (one tensor per file) and <out>/manifest.json (name, file, shape, dtype, note, plus
prompts, seed, lengths, schedules, connector mask check and wall times).
"""

import argparse
import contextlib
import json
import math
import os
import platform
import signal
import sys
import time
from pathlib import Path

import torch

T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:7.1f}s] {msg}", flush=True)


class StepTimeout(Exception):
    pass


@contextlib.contextmanager
def step(name, seconds, timings):
    """Run a named step under its own wall-clock limit and record its time."""

    def on_alarm(signum, frame):
        raise StepTimeout(f"step {name} exceeded {seconds}s")

    old = signal.signal(signal.SIGALRM, on_alarm)
    signal.alarm(int(seconds))
    log(f"== {name} start (limit {seconds}s)")
    t = time.time()
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
        timings[name] = round(time.time() - t, 2)
        log(f"== {name} end {timings[name]}s")


class Saver:
    def __init__(self, out):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.entries = []

    def __call__(self, name, tensor, note=""):
        if tensor.is_complex():
            tensor = torch.view_as_real(tensor)
            note = (note + " (complex stored as view_as_real [..., 2])").strip()
        tensor = tensor.detach().contiguous().clone()
        f = f"{name}.pt"
        torch.save(tensor, self.out / f)
        self.entries.append(
            {
                "name": name,
                "file": f,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype).replace("torch.", ""),
                "note": note,
            }
        )


def maxdiff(a, b):
    return float((a.float() - b.float()).abs().max())


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--code", default=os.environ.get("MING_CODE"), help="Ming-Image repo checkout")
    p.add_argument("--weights", default=os.environ.get("MING_WEIGHTS"), help="Ming-Image-0.2-Design checkpoint dir")
    p.add_argument("--spec", required=True, help="spec.yaml with inputs.prompts and inputs.seed")
    p.add_argument("--out", required=True)
    p.add_argument("--dit-size", type=int, default=512, help="square size for the single DiT forward")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--prod-size", type=int, default=2048)
    p.add_argument("--dit-budget-s", type=int, default=1800, help="skip a DiT forward whose estimate exceeds this")
    p.add_argument("--dit-prompts", default="all", help="'all' or comma list of prompt indices for the DiT forward")
    return p.parse_args()


def patch_sdpa_enable_gqa():
    """diffusers 0.36's native attention backend always passes enable_gqa= to SDPA, which torch 2.4 (the pinned
    version) does not accept. The DiT has n_kv_heads == n_heads, so enable_gqa is always False: drop it."""
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def sdpa_compat(*a, enable_gqa=False, **kw):
        assert not enable_gqa, "enable_gqa=True is not supported by torch 2.4"
        return sdpa(*a, **kw)

    torch.nn.functional.scaled_dot_product_attention = sdpa_compat


def main():
    args = parse_args()
    if tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2]) < (2, 5):
        patch_sdpa_enable_gqa()
        log("patched F.scaled_dot_product_attention to drop enable_gqa (torch < 2.5)")
    sys.path.insert(0, str(Path(args.code).resolve()))
    import diffusers
    import transformers
    import yaml

    torch.manual_seed(0)
    timings = {}
    save = Saver(args.out)
    spec = yaml.safe_load(open(args.spec))
    prompts = spec["inputs"]["prompts"]
    seed = int(spec["inputs"]["seed"])
    weights = Path(args.weights)
    meta = {
        "model": "inclusionAI/Ming-Image-0.2-Design",
        "weights": str(weights),
        "code": str(Path(args.code).resolve()),
        "prompts": prompts,
        "seed": seed,
        "device": "cpu",
        "dtype": "bfloat16 (model), float32 where the reference computes in float32",
        "attn_implementation_mllm": "eager",
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "diffusers": diffusers.__version__,
        },
        "torch_threads": torch.get_num_threads(),
        "per_prompt": [],
    }
    log(f"versions {meta['versions']} threads {meta['torch_threads']}")

    # ---------------- load ----------------
    from diffusion.pipeline import calculate_shift, retrieve_timesteps
    from modeling_bailingmm2 import BailingMM2NativeForConditionalGeneration
    from processing_bailingmm2 import load_bailingmm2_processor

    with step("load", 2400, timings):
        processor = load_bailingmm2_processor(weights / "mllm")
        model = BailingMM2NativeForConditionalGeneration.from_pretrained(
            str(weights),
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
            load_image_gen=True,
            image_gen_device="cpu",
        )
        model = model.to(device="cpu", dtype=torch.bfloat16)  # infer.py --device-map none
        model.eval()
    llm = model.model  # BailingMoeV2ForCausalLM
    core = llm.model  # BailingMoeV2Model
    conn = model.connector
    pipe = model.diffusion_loss.pipelines
    cond_tr = model.diffusion_loss.train_model  # ConditionedTransformer (mlp is Identity)
    dit = cond_tr.transformer
    lcfg = model.config.llm_config
    meta["config_check"] = {
        "mllm_layers": len(core.layers),
        "mllm_hidden": lcfg.hidden_size,
        "mllm_heads_q_kv_headdim": [lcfg.num_attention_heads, lcfg.num_key_value_heads, lcfg.head_dim],
        "mllm_partial_rotary_factor": lcfg.partial_rotary_factor,
        "mllm_rope": dict(lcfg.rope_scaling),
        "mllm_rope_theta": lcfg.rope_theta,
        "mllm_router_type": lcfg.router_type,
        "mllm_first_k_dense_replace": lcfg.first_k_dense_replace,
        "mllm_experts_topk_groups": [lcfg.num_experts, lcfg.num_experts_per_tok, lcfg.n_group, lcfg.topk_group],
        "mllm_routed_scaling_factor": lcfg.routed_scaling_factor,
        "mllm_attn_class": type(core.layers[0].attention).__name__,
        "mllm_moe_gate_weight_dtype": str(core.layers[1].mlp.gate.weight.dtype),
        "mllm_moe_expert_bias_dtype": str(core.layers[1].mlp.gate.expert_bias.dtype),
        "img_gen_scales": model.img_gen_scales,
        "selected_hidden_states_layers": model.selected_hidden_states_layers,
        "connector_norm": model.connector_norm,
        "connector_layers": len(conn.model.layers),
        "connector_hidden": conn.config.hidden_size,
        "connector_attn_implementation": conn.config._attn_implementation,
        "connector_is_causal_per_layer": sorted({bool(l.self_attn.is_causal) for l in conn.model.layers}),
        "proj_in": list(model.proj_in.weight.shape),
        "proj_out": list(model.proj_out.weight.shape),
        "proj_directvlm": [type(m).__name__ for m in model.proj_directvlm],
        "proj_directvlm_linear": list(model.proj_directvlm[1].weight.shape),
        "dit_config": {k: v for k, v in dit.config.items() if not k.startswith("_")},
        "dit_mlp": type(cond_tr.mlp).__name__,
        "vae_scale_factor": pipe.vae_scale_factor,
    }
    log(f"config check {json.dumps(meta['config_check'], default=str)[:2000]}")

    # ---------------- hooks ----------------
    cap = {}

    def keep(name):
        def hook(mod, a, kw, out):
            cap[name] = (a, kw, out)

        return hook

    handles = []
    handles.append(core.register_forward_hook(keep("llm"), with_kwargs=True))  # the code calls llm.forward() directly
    handles.append(core.rotary_emb.register_forward_hook(keep("rotary"), with_kwargs=True))
    handles.append(model.proj_in.register_forward_hook(keep("proj_in"), with_kwargs=True))
    handles.append(conn.register_forward_hook(keep("connector"), with_kwargs=True))
    handles.append(model.proj_out.register_forward_hook(keep("proj_out"), with_kwargs=True))
    handles.append(model.proj_directvlm.register_forward_hook(keep("directvlm"), with_kwargs=True))
    handles.append(model.proj_directvlm[0].register_forward_hook(keep("directvlm_norm"), with_kwargs=True))
    moe_layers = []
    for i, layer in enumerate(core.layers):
        if hasattr(layer.mlp, "gate"):
            moe_layers.append(i)
            handles.append(layer.mlp.register_forward_hook(keep(f"moe{i}"), with_kwargs=True))

    layer_t = {}

    def timer(prefix, idx, n):
        def pre(mod, a):
            layer_t[(prefix, idx)] = time.time()

        def post(mod, a, out):
            dt = time.time() - layer_t[(prefix, idx)]
            layer_t[(prefix, idx)] = dt
            log(f"  {prefix} {idx + 1}/{n} {dt:.2f}s")

        return pre, post

    def add_timers(prefix, mods):
        for i, m in enumerate(mods):
            pre, post = timer(prefix, i, len(mods))
            handles.append(m.register_forward_pre_hook(pre))
            handles.append(m.register_forward_hook(post))

    add_timers("mllm_layer", core.layers)
    add_timers("connector_layer", conn.model.layers)

    def clear_layer_times():
        layer_t.clear()

    def sum_times(prefix):
        return round(sum(v for (p, _), v in layer_t.items() if p == prefix), 2)

    # ---------------- per prompt: text side ----------------
    conds = []
    for pi, prompt in enumerate(prompts):
        P = f"p{pi}_"
        pm = {"index": pi, "prompt": prompt}
        cap.clear()
        clear_layer_times()
        with step(f"{P}tokenize", 120, timings):
            messages = [{"role": "HUMAN", "content": [{"type": "text", "text": prompt}]}]
            text = processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = processor(
                text=[text],
                images=None,
                videos=None,
                return_tensors="pt",
                image_gen_highres=args.prod_size,
                image_gen_aspect_ratio=None,
                image_gen_ref_images=None,
                image_gen_input_channels=4,
            )
            input_ids = inputs["input_ids"]
            attn2d = inputs["attention_mask"]
            L_text = int(input_ids.shape[1])
            pm["chat_text"] = text
            pm["L_text"] = L_text
            pm["token_ids"] = input_ids[0].tolist()
            pm["tokens"] = [processor.tokenizer.decode([t]) for t in input_ids[0].tolist()]
            log(f"prompt {pi}: L_text={L_text}")
            save(f"{P}text_input_ids", input_ids, "processor output (system + user + assistant template), [1, L_text]")

        with step(f"{P}mllm_connector_directvlm", 1800, timings):
            with torch.no_grad():
                t = time.time()
                cond, cond2 = model.get_condition_embeds_for_image_gen(
                    input_ids=input_ids,
                    attention_mask=attn2d,
                    image_embeds=None,
                    position_ids=None,
                    use_cache=None,
                    image_grid_thw=None,
                    llm_hidden_states=None,
                )
                pm["wall_mllm_connector_directvlm_s"] = round(time.time() - t, 2)
        pm["wall_mllm_layers_s"] = sum_times("mllm_layer")
        pm["wall_connector_layers_s"] = sum_times("connector_layer")

        with step(f"{P}save_text_side", 600, timings):
            _, kw, out = cap["llm"]
            ids = kw["input_ids"]
            S = int(ids.shape[1])
            pm["S_mllm"] = S
            hs = out.hidden_states
            pm["mllm_hidden_states_entries"] = len(hs)
            save(f"{P}mllm_input_ids", ids, "[1, S]: text tokens + <image_start> + 256 x <image_patch> + <image_end>")
            save(
                f"{P}mllm_attention_mask_2d",
                kw["attention_mask"],
                "2D mask given to the MLLM (eager builds a causal 4D mask)",
            )
            save(
                f"{P}mllm_inputs_embeds",
                kw["inputs_embeds"],
                "word embeddings with the 256 query tokens placed at <image_patch>",
            )
            save(f"{P}mllm_image_mask", kw["image_mask"], "MultiRouter selector: True -> image_gate, else text gate")
            save(
                f"{P}mllm_image_grid_thw",
                kw["image_grid_thw"],
                "grid for the query tokens, used by get_t_scale_rope_index",
            )
            ra, rkw, rout = cap["rotary"]
            pos = ra[1] if len(ra) > 1 else rkw["position_ids"]
            save(f"{P}mllm_position_ids", pos, "[3, 1, S] (t, h, w) video_rope position ids")
            save(
                f"{P}mllm_rope_cos",
                rout[0],
                "[3, 1, S, 64] rotary cos (fp32 math, cast to bf16), before the video_rope interleave",
            )
            save(f"{P}mllm_rope_sin", rout[1], "[3, 1, S, 64] rotary sin")
            save(
                f"{P}mllm_hidden_states_all",
                torch.cat(hs, dim=0),
                "[21, S, 2048]: [0] = embeddings, [i] = output of decoder layer i-1, [20] = final RMSNorm(output of layer 19)",
            )
            for li in model.selected_hidden_states_layers:
                save(
                    f"{P}mllm_hs{li:02d}_text",
                    hs[li][:, :L_text],
                    f"hidden_states[{li}] at the {L_text} text positions",
                )
            topk = []
            logits = []
            for i in moe_layers:
                _, _, mo = cap[f"moe{i}"]
                logits.append(mo[1][0][0].float())
                topk.append(mo[1][1][0])
            save(
                f"{P}moe_router_logits",
                torch.stack(logits),
                f"[n_moe_layers={len(moe_layers)}, S, 256] fp32 logits of the selected gate (MLLM layers {moe_layers[0]}..{moe_layers[-1]})",
            )
            save(f"{P}moe_topk_idx", torch.stack(topk), "[n_moe_layers, S, 8] routed expert ids")
            qa, _, qo = cap["proj_in"]
            save(
                f"{P}mllm_query_final",
                qa[0],
                "[1, 256, 2048] final (post-norm) MLLM states of the 256 query tokens = proj_in input",
            )
            save(f"{P}proj_in_out", qo, "[1, 256, 1536] connector input")
            ca, ckw, co = cap["connector"]
            cmask = ckw["attention_mask"]
            pm["connector_mask"] = {
                "shape": list(cmask.shape),
                "dtype": str(cmask.dtype),
                "unique": sorted(set(cmask.flatten().tolist())),
            }
            save(f"{P}connector_out", co.hidden_states[-1], "[1, 256, 1536] connector hidden_states[-1]")
            save(f"{P}proj_out_out", cap["proj_out"][2], "[1, 256, 2560]")
            save(
                f"{P}cond_learnable",
                cond,
                f"[1, 256, 2560] encoder_hidden_states for the DiT (connector_norm={model.connector_norm})",
            )
            da, _, do = cap["directvlm"]
            save(
                f"{P}directvlm_in",
                da[0],
                "[1, L_text, 6144] cat(hidden_states[5], [12], [20]) at text positions (masked)",
            )
            save(f"{P}directvlm_norm_out", cap["directvlm_norm"][2], "[1, L_text, 6144] after RMSNorm(eps 1e-5)")
            save(f"{P}directvlm_out", do, "[1, L_text, 3840] = cond_directvlm (DiT cap_feats_2)")
            pm["directvlm_len"] = int(do.shape[1])
            pm["directvlm_in_equals_selected_hs"] = maxdiff(
                da[0], torch.cat([hs[li][:, :L_text] for li in model.selected_hidden_states_layers], dim=-1)
            )
            cap_len = 256 + pm["directvlm_len"]
            cap_pad = cap_len + (-cap_len) % 32
            pm["dit_caption_len"] = cap_len
            pm["dit_caption_len_padded"] = cap_pad
            pm["dit_unified_len_2048"] = (args.prod_size // 16) ** 2 + cap_pad
            log(
                f"prompt {pi}: L_text={L_text} S_mllm={S} caption={cap_len} padded={cap_pad} unified@{args.prod_size}={pm['dit_unified_len_2048']}"
            )

        # ---------------- connector mask check ----------------
        with step(f"{P}connector_mask_check", 900, timings):
            x = qo
            res = {}
            ref = co.hidden_states[-1]

            def variant(key, fn):
                try:
                    with torch.no_grad():
                        res[key] = fn()
                except Exception as e:  # record and continue: each variant is independent
                    res[key] = f"error: {type(e).__name__}: {e}"[:300]
                log(f"  connector check {key}: {res[key]}")

            def run(mask, xin=None):
                return conn(
                    inputs_embeds=x if xin is None else xin, attention_mask=mask, output_hidden_states=True
                ).hidden_states[-1]

            def set_causal(v):
                for l in conn.model.layers:
                    l.self_attn.is_causal = v

            variant("rerun_same_as_pipeline", lambda: maxdiff(run(cmask), ref))
            variant(
                "num_hidden_states",
                lambda: len(conn.model(inputs_embeds=x, attention_mask=cmask, output_hidden_states=True).hidden_states),
            )
            # is hidden_states[-1] the final-norm output?
            variant(
                "hs_last_vs_last_hidden_state",
                lambda: maxdiff(
                    *(lambda o: (o.hidden_states[-1], o.last_hidden_state))(
                        conn.model(inputs_embeds=x, attention_mask=cmask, output_hidden_states=True)
                    )
                ),
            )
            variant(
                "hs_last_vs_norm_of_hs_minus2",
                lambda: maxdiff(
                    *(lambda o: (o.hidden_states[-1], conn.model.norm(o.hidden_states[-2])))(
                        conn.model(inputs_embeds=x, attention_mask=cmask, output_hidden_states=True)
                    )
                ),
            )
            variant("ones_vs_zeros_additive_mask", lambda: maxdiff(run(torch.zeros_like(cmask)), ref))
            variant("ones_vs_bool_all_true_mask", lambda: maxdiff(run(torch.ones(cmask.shape, dtype=torch.bool)), ref))
            variant("ones_vs_none_mask_layers_noncausal", lambda: maxdiff(run(None), ref))
            set_causal(True)
            causal = {}
            variant("ones_vs_causal_none_mask_layers_causal", lambda: maxdiff(causal.setdefault("o", run(None)), ref))
            variant(
                "ones_vs_causal_2d_ones_mask_layers_causal",
                lambda: maxdiff(run(torch.ones(1, x.shape[1], dtype=torch.long)), ref),
            )
            if "o" in causal:
                variant("ones_vs_causal_token0", lambda: maxdiff(causal["o"][:, 0], ref[:, 0]))
                variant("ones_vs_causal_last_token", lambda: maxdiff(causal["o"][:, -1], ref[:, -1]))
            set_causal(False)
            tri = torch.full((1, 1, x.shape[1], x.shape[1]), float("-inf")).triu(1)
            variant("ones_vs_explicit_additive_causal_mask", lambda: maxdiff(run(tri), ref))
            # perturb the last token: with bidirectional attention token 0's output changes
            xp = x.clone()
            xp[:, -1] = xp[:, -1] * -1.0
            variant("perturb_last_token_changes_token0", lambda: maxdiff(run(cmask, xp)[:, 0], ref[:, 0]))
            impl = conn.config._attn_implementation
            try:
                conn.config._attn_implementation = "eager"
                variant(f"eager_ones_vs_{impl}_ones", lambda: maxdiff(run(cmask), ref))
            finally:
                conn.config._attn_implementation = impl
            # the same checks in fp32 (bf16 rounding alone gives max |d| ~0.25 at |x| ~20)
            import copy

            c32 = copy.deepcopy(conn).float()
            x32 = x.float()

            def run32(mask, xin=None, causal=False):
                for l in c32.model.layers:
                    l.self_attn.is_causal = causal
                return c32(
                    inputs_embeds=x32 if xin is None else xin, attention_mask=mask, output_hidden_states=True
                ).hidden_states[-1]

            def meandiff(a, b):
                return float((a - b).abs().mean())

            f32 = {}
            variant("fp32_ref_vs_bf16_ref", lambda: maxdiff(f32.setdefault("ones", run32(cmask.float())), ref))
            variant(
                "fp32_ones_vs_zeros_additive_mask", lambda: maxdiff(run32(torch.zeros_like(cmask).float()), f32["ones"])
            )
            variant(
                "fp32_ones_vs_causal", lambda: maxdiff(f32.setdefault("causal", run32(None, causal=True)), f32["ones"])
            )
            variant("fp32_ones_vs_causal_meanabs", lambda: meandiff(f32["causal"], f32["ones"]))
            variant("fp32_ones_vs_causal_last_token", lambda: maxdiff(f32["causal"][:, -1], f32["ones"][:, -1]))
            xp32 = x32.clone()
            xp32[:, -1] = xp32[:, -1] * -1.0
            variant(
                "fp32_perturb_last_token_changes_token0",
                lambda: maxdiff(run32(cmask.float(), xp32)[:, 0], f32["ones"][:, 0]),
            )
            del c32
            res["ref_absmax"] = float(ref.float().abs().max())
            res["ref_std"] = float(ref.float().std())
            pm["connector_mask_check"] = res
            log(f"prompt {pi}: connector mask check {json.dumps(res)}")
        conds.append((cond, cond2))
        meta["per_prompt"].append(pm)
        json.dump(
            {"meta": meta, "timings": timings, "tensors": save.entries},
            open(save.out / "manifest.json", "w"),
            indent=1,
            default=str,
        )

    for h in handles:
        h.remove()
    handles.clear()

    # ---------------- schedules ----------------
    sched = pipe.scheduler
    meta["scheduler_config_use_dynamic_shifting"] = {
        "item": bool(sched.config["use_dynamic_shifting"]),
        "attribute": bool(getattr(sched.config, "use_dynamic_shifting", None)),
    }

    def schedule(size, steps):
        lat = 2 * (size // (pipe.vae_scale_factor * 2))
        image_seq_len = (lat // 2) * (lat // 2)
        if image_seq_len >= 4096:
            sched.config["max_image_seq_len"] = image_seq_len
            sched.config["max_shift"] = 1.35
        else:
            sched.config["max_image_seq_len"] = 4096
            sched.config["max_shift"] = 1.15
        mu = calculate_shift(
            image_seq_len,
            sched.config.get("base_image_seq_len", 256),
            sched.config.get("max_image_seq_len", 4096),
            sched.config.get("base_shift", 0.5),
            sched.config.get("max_shift", 1.15),
        )
        sched.sigma_min = 0.0
        timesteps, _ = retrieve_timesteps(sched, steps, "cpu", sigmas=None, mu=mu)
        sig = sched.sigmas.clone()
        # which shift did set_timesteps apply?
        lin = torch.linspace(
            float(getattr(sched, "sigma_max", 1.0)), float(sched.sigma_min), steps, dtype=torch.float64
        )
        dyn = math.exp(mu) / (math.exp(mu) + (1 / lin - 1) ** 1.0)
        static = sched.config.shift * lin / (1 + (sched.config.shift - 1) * lin)
        info = {
            "size": size,
            "steps": steps,
            "image_seq_len": image_seq_len,
            "mu": mu,
            "timesteps": timesteps.tolist(),
            "sigmas": sig.tolist(),
            "model_timestep_input": ((1000 - timesteps) / 1000).tolist(),
            "maxabs_vs_dynamic_shift_formula": float((sig[:-1].double() - dyn).abs().max()),
            "maxabs_vs_static_shift_formula": float((sig[:-1].double() - static).abs().max()),
        }
        return timesteps.clone(), sig, info

    with step("schedules", 120, timings):
        ts_p, sig_p, info_prod = schedule(args.prod_size, args.steps)
        meta["schedule_prod"] = info_prod
        save(f"sched_{args.prod_size}_timesteps", ts_p, f"{args.steps} steps at {args.prod_size}x{args.prod_size}")
        save(
            f"sched_{args.prod_size}_sigmas",
            sig_p,
            f"{args.steps + 1} sigmas (last 0) at {args.prod_size}x{args.prod_size}",
        )
        ts_s, sig_s, info_small = schedule(args.dit_size, args.steps)
        meta["schedule_dit_size"] = info_small
        save(f"sched_{args.dit_size}_timesteps", ts_s, f"{args.steps} steps at {args.dit_size}x{args.dit_size}")
        save(f"sched_{args.dit_size}_sigmas", sig_s, "")
        log(f"schedule {args.prod_size}: {json.dumps(info_prod)}")
        log(f"schedule {args.dit_size}: {json.dumps(info_small)}")

    # ---------------- DiT: estimate from one block ----------------
    H = W = args.dit_size
    cap_pad0 = meta["per_prompt"][0]["dit_caption_len_padded"]
    n_img = (H // 16) * (W // 16)
    with step("dit_block_estimate", 900, timings):
        with torch.no_grad():
            blk = dit.layers[0]
            xs = torch.randn(1, n_img + cap_pad0, dit.dim, dtype=torch.bfloat16)
            mask = torch.ones(1, n_img + cap_pad0, dtype=torch.bool)
            ids = torch.zeros(n_img + cap_pad0, 3, dtype=torch.int32)
            fc = dit.rope_embedder(ids).unsqueeze(0)
            adaln = torch.randn(1, 256, dtype=torch.bfloat16)
            blk(xs, mask, fc, adaln)  # warm-up
            t = time.time()
            blk(xs, mask, fc, adaln)
            t_blk = time.time() - t
        n_blocks = len(dit.layers) + len(dit.noise_refiner) + len(dit.context_refiner)
        est = t_blk * (len(dit.layers) + len(dit.noise_refiner) * n_img / (n_img + cap_pad0)) + 30
        meta["dit_block_time_s"] = {
            "size": H,
            "seq": n_img + cap_pad0,
            "one_block_s": round(t_blk, 2),
            "forward_estimate_s": round(est, 1),
            "blocks": n_blocks,
        }
        log(f"one DiT block at seq {n_img + cap_pad0}: {t_blk:.2f}s -> forward estimate {est:.0f}s")

    # ---------------- DiT forward ----------------
    dit_prompts = range(len(prompts)) if args.dit_prompts == "all" else [int(i) for i in args.dit_prompts.split(",")]
    if est > args.dit_budget_s:
        log(f"DiT forward estimate {est:.0f}s exceeds budget {args.dit_budget_s}s: skipping the DiT forward")
        dit_prompts = []
    blocks = list(dit.noise_refiner) + list(dit.context_refiner) + list(dit.layers)
    names = (
        [f"noise_refiner{i}" for i in range(len(dit.noise_refiner))]
        + [f"context_refiner{i}" for i in range(len(dit.context_refiner))]
        + [f"layer{i:02d}" for i in range(len(dit.layers))]
    )
    for pi in dit_prompts:
        P = f"p{pi}_dit{H}_"
        pm = meta["per_prompt"][pi]
        cond, cond2 = conds[pi]
        cap.clear()
        clear_layer_times()
        hs = []
        hs.append(dit.t_embedder.register_forward_hook(keep("t_emb"), with_kwargs=True))
        hs.append(dit.all_x_embedder["2-1"].register_forward_hook(keep("x_emb"), with_kwargs=True))
        hs.append(dit.cap_embedder.register_forward_hook(keep("cap_emb"), with_kwargs=True))
        hs.append(dit.all_final_layer["2-1"].register_forward_hook(keep("final"), with_kwargs=True))
        for n, b in zip(names, blocks):
            hs.append(b.register_forward_hook(keep(n), with_kwargs=True))
            pre, post = timer("dit_block", names.index(n), len(names))
            hs.append(b.register_forward_pre_hook(pre))
            hs.append(b.register_forward_hook(post))
        with step(f"{P}forward", int(max(600, 3 * est)), timings):
            with torch.no_grad():
                latents = pipe.prepare_latents(
                    1, dit.in_channels, H, W, torch.float32, torch.device("cpu"), torch.manual_seed(seed)
                )
                t = ts_s[0]
                timestep = (1000 - t.expand(latents.shape[0])) / 1000
                lmi = latents.to(cond_tr.dtype).unsqueeze(2)
                tt = time.time()
                out = cond_tr(
                    list(lmi.unbind(dim=0)),
                    timestep,
                    list(cond.unbind(dim=0)),
                    ref_hidden_states=None,
                    return_dict=False,
                    encoder_hidden_states_2=list(cond2.unbind(dim=0)),
                )[0]
                pm[f"wall_dit_forward_{H}_s"] = round(time.time() - tt, 2)
                model_out = torch.stack([o[:, :1].float() for o in out], dim=0).squeeze(2)
                noise_pred = -model_out
                nxt = sched.step(noise_pred.to(torch.float32), t, latents, return_dict=False)[0]
        for h in hs:
            h.remove()
        pm[f"wall_dit_blocks_{H}_s"] = sum_times("dit_block")
        with step(f"{P}save", 900, timings):
            save(
                f"{P}latents",
                latents,
                f"[1, 16, {H // 8}, {W // 8}] fp32 noise, randn_tensor(generator=torch.manual_seed({seed}))",
            )
            save(
                f"{P}timestep",
                timestep,
                f"model timestep input (1000 - t) / 1000 for t = {float(t)} (step 0 of {args.steps})",
            )
            save(f"{P}t_emb", cap["t_emb"][2], "adaln_input [1, 256] = t_embedder(timestep * 1000)")
            save(f"{P}x_emb", cap["x_emb"][2], f"[{n_img}, 3840] patch embedding (2x2 patches, 64 -> 3840)")
            a, kw, o = cap["noise_refiner0"]
            save(f"{P}noise_refiner_in", a[0], "[1, n_img, 3840]")
            save(f"{P}noise_refiner_mask", a[1], "bool [1, n_img]")
            save(f"{P}noise_refiner_freqs", a[2], "complex64 RoPE [1, n_img, 64]")
            for i in range(len(dit.noise_refiner)):
                save(f"{P}noise_refiner{i}_out", cap[f"noise_refiner{i}"][2], "")
            save(
                f"{P}cap_emb_out",
                cap["cap_emb"][2],
                "[256, 3840] cap_embedder(RMSNorm + Linear) of the connector features",
            )
            a, kw, o = cap["context_refiner0"]
            save(f"{P}context_refiner_in", a[0], "[1, cap_padded, 3840] = [cap_emb_out ; directvlm_out ; zero padding]")
            save(f"{P}context_refiner_mask", a[1], "bool [1, cap_padded], padding False (zero_masked)")
            save(f"{P}context_refiner_freqs", a[2], "complex64 RoPE [1, cap_padded, 64]")
            for i in range(len(dit.context_refiner)):
                save(f"{P}context_refiner{i}_out", cap[f"context_refiner{i}"][2], "")
            a, kw, o = cap["layer00"]
            save(f"{P}unified_in", a[0], "[1, n_img + cap_padded, 3840] = [image ; caption]")
            save(f"{P}unified_mask", a[1], "bool [1, n_img + cap_padded], caption padding False")
            save(f"{P}unified_freqs", a[2], "complex64 RoPE [1, n_img + cap_padded, 64]")
            save(
                f"{P}layers_out",
                torch.cat([cap[f"layer{i:02d}"][2] for i in range(len(dit.layers))], dim=0),
                "[30, n_img + cap_padded, 3840] output of each main block",
            )
            save(f"{P}final_out", cap["final"][2], "[1, n_img + cap_padded, 64] final layer output (before unpatchify)")
            save(
                f"{P}model_out",
                model_out,
                f"[1, 16, {H // 8}, {W // 8}] fp32 velocity (transformer output .float()); the pipeline negates it",
            )
            save(f"{P}latents_step1", nxt, "fp32 latents after one FlowMatch Euler step with -model_out")
            pm[f"dit_{H}_model_out_std"] = float(model_out.std())
        meta["per_prompt"][pi] = pm
        json.dump(
            {"meta": meta, "timings": timings, "tensors": save.entries},
            open(save.out / "manifest.json", "w"),
            indent=1,
            default=str,
        )

    meta["wall_total_s"] = round(time.time() - T0, 1)
    json.dump(
        {"meta": meta, "timings": timings, "tensors": save.entries},
        open(save.out / "manifest.json", "w"),
        indent=1,
        default=str,
    )
    log(f"done: {len(save.entries)} tensors in {save.out}")


if __name__ == "__main__":
    main()
