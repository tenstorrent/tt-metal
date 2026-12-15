#!/usr/bin/env python3
"""make_spec_runtime_v1.py (K-S, SERVE_SPEC_WINDOWS.md): the tt-inference-server runtime spec of the SPEC server = the shipped B=4 / 1M / e4m3 / tip entry (b4_1m_e4m3_tip.spec.json) + the Dflash2 K-draft env + the image-capable class.
ONE spec file serves the first-boot window AND the eval window: the JIT cache key holds the kernel path and every kernel define (D-691: a new TT_METAL_KERNEL_PATH boots 0 / 10627 hits), so both boots must see the same T and the same env.
  python make_spec_runtime_v1.py gen --T TREE --out SPEC [--k 7] [--trace-mb 1280] [--frac 0.97]     (python_env, CPU only, no device; writes SPEC and SPEC.gen.json)
  python make_spec_runtime_v1.py selftest                                                            (gen -> checks; one run)
What changes against the tip entry (everything else is the entry's, key for key): T paths; K-draft plan of record (g2_window_v3.sh: chunked GDN kernel, PLE / commit batch, device feed, READ0 8, taps; GDN_OUTLINE 1 as K-A measured it, the catalog's 2
is a lever VALUE, ``levers.check_levers`` only needs the key); QWEN4_DRAFT_ROOT; round log + boot facts + step timing (log-only); speculative_config.num_speculative_tokens = K; the VLM class (make_vlm_variant_v1.py, unchanged);
trace_region_size = --trace-mb (the model's 768 MB + the drafter's two traces [U: 256 MB in ke_ge4] was a 1024 MB sum: a first boot gets 256 MB of slack, charged to QWEN4_DRAM_OTHER_BYTES; the facts say the real high-water);
QWEN4_PAGED_KV_PAGES = floor(frac x nominal) / 16 x 16 with ``dram_budget`` of T under the spec flag (10-layer pages + paged index + drafter + ring records), accepted by ``check`` and nominal + 1 refused."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

P = "/home/ttuser/ssinghal/qwen4_program"
S4 = f"{P}/b7/b7-serving/s4"
BASE = f"{S4}/agentx_window/gate_spec_v4_tip/b4_1m_e4m3_tip.spec.json"
VLM_REF = f"{S4}/runtime_specs/qwen4_vlm_b4.runtime_spec.json"
VLM_TOOL = f"{S4}/agentx_window/make_vlm_variant_v1.py"
BUILT = "/home/ttuser/ssinghal/wt/qwen4_merged_build"
TREE = "/home/ttuser/ssinghal/wt/qwen4_serve_spec"
PAGE_ALIGN = 16
SPEC_ENV = {  # the g2 plan of record (g2_window_v3.sh W / CHUNK) + the K-S server keys
    "QWEN4_DFL_TAPS": "1", "QWEN4_WIDE_GDN": "chunk", "QWEN4_GDN_COMMIT_WIDE": "1", "QWEN4_GDN_DEPTH_OUT": "1", "QWEN4_GDN_CHUNK_OPT": "127", "QWEN4_GDN_OUTLINE": "1",
    "QWEN4_WIDE_PLE_BATCH": "1", "QWEN4_WIDE_COMMIT_BATCH": "1", "QWEN4_WIDE_FEED": "dev", "QWEN4_V2_READ0": "8",
    "VLLM_ENGINE_READY_TIMEOUT_S": "7200", "QWEN4_DRAFT_ROOT": f"{P}/g0/draft", "QWEN4_DRAFT_TRACE": "1", "QWEN4_SERVER_ROUND_LOG": "1", "QWEN4_BOOT_FACTS": "1", "QWEN4_STEP_TIMING": "1",
}  # fmt: skip
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def pages_for(T, env, B, tier, frac):
    """-> (usage dict, nominal, pages): T's own dram_budget (imported from T, env applied first) under the spec flag."""
    sys.path.insert(0, T)
    os.environ.update({k: str(v) for k, v in env.items() if k.startswith("QWEN4_")})
    os.environ.pop("QWEN4_PAGED_KV_PAGES", None)
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import PAGES_ENV
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import dram_budget as dram

    o = adapter.Qwen4MTPForCausalLM.model_options(B, tier)
    u = dram.usage(o)
    fixed = sum(
        u.get(k, 0)
        for k in (
            "slab",
            "block_map",
            "transient",
            "arena",
            "other",
            "idx_table",
            "idx_score",
            "idx_transient",
            "draft",
            "ring_arena",
        )
    )
    nominal = (int(env[dram.ENV]) - fixed) // (u["page_bytes"] + u.get("idx_page_bytes", 0))
    pages = int(frac * nominal) // PAGE_ALIGN * PAGE_ALIGN
    os.environ[PAGES_ENV] = str(pages)
    dram.check(o)  # must accept
    os.environ[PAGES_ENV] = str(nominal + 1)
    try:
        dram.check(o)
        raise AssertionError(f"dram_budget.check accepted nominal + 1 = {nominal + 1} pages")
    except ValueError:
        pass
    os.environ[PAGES_ENV] = str(pages)
    return dram.usage(o), nominal, pages, fixed


def build(T, B, k, trace_mb, frac, tier=1 << 20):
    T = os.path.realpath(T)
    spec = json.load(open(BASE))
    m = spec["device_model_spec"]
    env, was = m["env_vars"], dict(m["env_vars"])
    env["PYTHONPATH"] = f"{T}:{BUILT}/ttnn:{BUILT}:{BUILT}/tools:{BUILT}/tt_metal/tt-llk/tools/python"
    env["TT_METAL_KERNEL_PATH"], env["EXTRA_MODELS_DIR"], env["TT_METAL_RUNTIME_ROOT"] = (
        T,
        f"{T}/models/demos/blackhole",
        BUILT,
    )
    env["QWEN4_DFL_K"] = str(k)
    env.update(SPEC_ENV)
    if trace_mb != 1024:  # the OTHER item carries the trace region: more trace = less pool
        env["QWEN4_DRAM_OTHER_BYTES"] = str(_other_bytes(T) + ((trace_mb - 1024) << 20))
    u, nominal, pages, fixed = pages_for(T, env, 4, tier, frac)
    env["QWEN4_PAGED_KV_PAGES"] = str(pages)
    m["vllm_args"]["speculative_config"] = json.dumps(
        dict(json.loads(m["vllm_args"]["speculative_config"]), num_speculative_tokens=k)
    )
    ac = json.loads(m["vllm_args"]["additional_config"])
    ac["tt"]["trace_region_size"] = trace_mb << 20
    m["vllm_args"]["additional_config"] = json.dumps(ac)
    spec["impl"]["impl_id"] += f"_k{k}"
    spec["impl"]["impl_name"] += f"-k{k}"
    spec["model_id"] = spec["model_id"].replace("-vllm", f"_k{k}-vllm")
    changed = {n: (was.get(n), v) for n, v in env.items() if was.get(n) != v}
    gen = dict(tool=os.path.abspath(__file__), base=BASE, base_sha256=sha(BASE), T=T, B=4, k=k, trace_mb=trace_mb, frac=frac, nominal_pages=nominal, pages=pages, fixed_bytes=fixed,
               usage={a: b for a, b in u.items() if isinstance(b, int)}, budget=int(env["QWEN4_DRAM_BUDGET_BYTES"]), changed_env=changed)  # fmt: skip
    return spec, gen


def _other_bytes(T):
    sys.path.insert(0, T)
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import dram_budget as dram

    return dram.OTHER_BYTES


def write(spec, gen, out):
    with tempfile.TemporaryDirectory() as d:  # the VLM overlay is the existing tool, unchanged
        tmp = f"{d}/text.json"
        json.dump(spec, open(tmp, "w"), indent=2)
        subprocess.run([sys.executable, "-I", VLM_TOOL, tmp, VLM_REF, out], check=True, capture_output=True)
    gen["spec_sha256"] = sha(out)
    json.dump(gen, open(out + ".gen.json", "w"), indent=2)


def selftest():
    spec, gen = build(TREE, 4, 7, 1280, 0.97)
    e = spec["device_model_spec"]["env_vars"]
    d = tempfile.mkdtemp(prefix="spec_runtime_selftest_")
    out = f"{d}/spec.json"
    write(spec, gen, out)
    s = json.load(open(out))
    m = s["device_model_spec"]
    ev = m["env_vars"]
    assert ev["QWEN4_DFL_K"] == "7" and json.loads(m["vllm_args"]["speculative_config"])["num_speculative_tokens"] == 7
    assert (
        ev["QWEN4_DFL_TAPS"] == "1"
        and ev["QWEN4_GDN_OUTLINE"] == "1"
        and ev["QWEN4_PAGED_KV_ROW_BYTES"] == "576"
        and ev["QWEN4_KV_FMT"] == "e4m3"
    )
    assert (
        int(ev["QWEN4_PAGED_KV_PAGES"]) % PAGE_ALIGN == 0
        and int(ev["QWEN4_PAGED_KV_PAGES"]) >= gen["usage"]["min_pages"]
    ), gen["usage"]
    assert json.loads(m["vllm_args"]["additional_config"])["tt"]["trace_region_size"] == 1280 << 20 and ev[
        "QWEN4_DRAM_OTHER_BYTES"
    ] == str(_other_bytes(TREE) + (256 << 20))
    assert (
        ev["TT_MODEL_CLASS_OVERRIDES"].endswith("vlm:Qwen4MTPForConditionalGeneration")
        and s["model_type"] == "VLM"
        and "limit_mm_per_prompt" in m["vllm_args"]
    )
    assert (
        ev["TT_METAL_KERNEL_PATH"] == TREE
        and ev["PYTHONPATH"].startswith(TREE + ":")
        and m["max_concurrency"] == 4
        and m["max_context"] == 1 << 20
    )
    assert (
        gen["usage"]["pool"] // gen["usage"]["page_bytes"] == gen["pages"]
        and gen["usage"]["page_bytes"] == 10 * 128 * 576
    ), gen[
        "usage"
    ]  # 10 pool layers, not 11
    print(f"SPEC RUNTIME SELFTEST PASS: {out}: pages {gen['pages']} (nominal {gen['nominal_pages']}), page {gen['usage']['page_bytes']} B + idx {gen['usage'].get('idx_page_bytes')} B, "
          f"fixed {gen['fixed_bytes'] / (1 << 30):.3f} GiB of budget {gen['budget'] / (1 << 30):.3f} GiB, {len(gen['changed_env'])} env keys differ from the tip entry")  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gen", "selftest"])
    ap.add_argument("--T", default=TREE)
    ap.add_argument("--out")
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--trace-mb", type=int, default=1280)
    ap.add_argument("--frac", type=float, default=0.97)
    a = ap.parse_args()
    if a.mode == "selftest":
        selftest()
    else:
        spec, gen = build(a.T, 4, a.k, a.trace_mb, a.frac)
        write(spec, gen, a.out)
        print(
            f"wrote {a.out}: pages {gen['pages']} (nominal {gen['nominal_pages']}), K {a.k}, trace {a.trace_mb} MB, {len(gen['changed_env'])} env keys differ from the tip entry"
        )
