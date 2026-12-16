#!/usr/bin/env python3
"""make_spec_runtime_v2.py (K-S, KS_B8_B16_SERVE.md, D-759; v1 stays: its B = 4 spec is pinned by sha): v1 with --B 4|8|16: the runtime spec of the SPEC server = the shipped B / 1M / e4m3 / tip entry of that B + the Dflash2 K-draft env + the image-capable class.
ONE spec file serves the first-boot window AND the eval window: the JIT cache key holds the kernel path and every kernel define (D-691: a new TT_METAL_KERNEL_PATH boots 0 / 10627 hits), so both boots must see the same T and the same env.
  python make_spec_runtime_v2.py gen --B 8 --T TREE --out SPEC [--k 3] [--trace-mb 1280] [--frac 0.97] [--credit-stream-bytes 0] [--ksplit keep|0|1]     (python_env, CPU only, no device; writes SPEC and SPEC.gen.json)
  B = 4: K 3|4|5|7 (default 7) | B = 8: K 3 (W = 4) | B = 16: K 1 (W = 2; sets QWEN4_DFL_DRAFTER=1).  Which (B, K) BOOT is check_config's: refused until K-H (iface.SERVED) / K-E (block_rows) ship it.
  python make_spec_runtime_v2.py selftest                                                            (gen -> checks; one run)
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
TIPS = f"{S4}/agentx_window/gate_spec_v4_tip"
BASES = {
    4: f"{TIPS}/b4_1m_e4m3_tip.spec.json",
    8: f"{TIPS}/b8_1m_e4m3_tip.spec.json",
    16: f"{S4}/agentx_window/gate_spec_v5_chunked/b16_1m_e4m3_tip_control.spec.json",
}  # the AR entries (B = 16: the un-chunked control = the tip entry)
KS = {4: (3, 4, 5, 7), 8: (3,), 16: (1,)}  # W = K + 1, B x W <= 32 rows
VLM_REF = f"{S4}/runtime_specs/qwen4_vlm_b4.runtime_spec.json"
VLM_TOOL = f"{S4}/agentx_window/make_vlm_variant_v1.py"
BUILT = "/home/ttuser/ssinghal/wt/qwen4_merged_build"
TREE = "/home/ttuser/ssinghal/wt/qwen4_serve_spec"
PAGE_ALIGN = 16
L1_SMALL = 6144  # per core: the AR server's 4096 is spent (model 3584 after its traces, 512 free = 32 semaphores of 16 B); the drafter's CCL programs need their own (first boot 2026-12-16: TT_FATAL OOM 1760 B L1_SMALL in the drafter warmup); +2048 B = 128 semaphores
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


def build(T, B, k, trace_mb, frac, tier=1 << 20, credit_stream=0, ksplit="keep", l1_small=L1_SMALL):
    if B not in BASES or k not in KS[B]:
        raise SystemExit(f"B = {B}, K = {k}: served spec geometries {KS}")
    BASE = BASES[B]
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
    if k == 1:
        env[
            "QWEN4_DFL_DRAFTER"
        ] = "1"  # K = 1 alone is the in-model MTP head: the drafter-fed W = 2 round needs the flag (wide.spec_k)
    if ksplit != "keep":  # K-split (row 576 vs 512 B: 12.5 % of the pool); the entry's own value unless asked
        env["QWEN4_QSA_KSPLIT"] = ksplit
        env["QWEN4_PAGED_KV_ROW_BYTES"] = "576" if ksplit == "1" else "512"
        if ksplit == "1":
            env.setdefault("QWEN4_QSA_KSPLIT_X", "50")
        else:
            env.pop("QWEN4_QSA_KSPLIT_X", None)
    if (
        credit_stream
    ):  # the K-draft build never builds the stream experts (model_build.moe_stream_on: wide_plan.moe_stream_forced_off); only a first-boot fact (DRAM free after the model) may justify this
        env["QWEN4_DRAM_BUDGET_BYTES"] = str(int(env["QWEN4_DRAM_BUDGET_BYTES"]) + int(credit_stream))
    if trace_mb != 1024:  # the OTHER item carries the trace region: more trace = less pool
        env["QWEN4_DRAM_OTHER_BYTES"] = str(_other_bytes(T) + ((trace_mb - 1024) << 20))
    u, nominal, pages, fixed = pages_for(T, env, B, tier, frac)
    env["QWEN4_PAGED_KV_PAGES"] = str(pages)
    m["vllm_args"]["speculative_config"] = json.dumps(
        dict(json.loads(m["vllm_args"]["speculative_config"]), num_speculative_tokens=k)
    )
    ac = json.loads(m["vllm_args"]["additional_config"])
    ac["tt"]["trace_region_size"] = trace_mb << 20
    ac["tt"]["l1_small_size"] = l1_small
    m["vllm_args"]["additional_config"] = json.dumps(ac)
    spec["impl"]["impl_id"] += f"_k{k}"  # (b8: qwen4_mtp_b8_1m_k3, b16: ..._k1)
    spec["impl"]["impl_name"] += f"-k{k}"
    spec["model_id"] = spec["model_id"].replace("-vllm", f"_k{k}-vllm")
    changed = {n: (was.get(n), v) for n, v in env.items() if was.get(n) != v}
    gen = dict(tool=os.path.abspath(__file__), base=BASE, base_sha256=sha(BASE), T=T, B=B, k=k, credit_stream=int(credit_stream), l1_small=l1_small, trace_mb=trace_mb, frac=frac, nominal_pages=nominal, pages=pages, fixed_bytes=fixed,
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
    """B = 4 K = 7 in this process, B = 8 K = 3 and B = 16 K = 1 through the CLI (dram_budget keeps its env in the process)."""
    d = tempfile.mkdtemp(prefix="spec_runtime_selftest_")
    for B, k in ((4, 7), (8, 3), (16, 1)):
        out = f"{d}/b{B}.json"
        subprocess.run(
            [sys.executable, os.path.abspath(__file__), "gen", "--B", str(B), "--k", str(k), "--T", TREE, "--out", out],
            check=True,
            capture_output=True,
        )
        s, g = json.load(open(out)), json.load(open(out + ".gen.json"))
        m = s["device_model_spec"]
        ev = m["env_vars"]
        u = g["usage"]
        assert (
            ev["QWEN4_DFL_K"] == str(k)
            and json.loads(m["vllm_args"]["speculative_config"])["num_speculative_tokens"] == k
        )
        assert (
            (ev.get("QWEN4_DFL_DRAFTER") == "1") == (k == 1)
            and ev["QWEN4_DFL_TAPS"] == "1"
            and ev["QWEN4_KV_FMT"] == "e4m3"
        )
        assert m["max_concurrency"] == B and int(m["vllm_args"]["max_num_seqs"]) == B and m["max_context"] == 1 << 20, (
            m["max_concurrency"],
            B,
        )
        assert (
            int(ev["QWEN4_PAGED_KV_PAGES"]) % PAGE_ALIGN == 0 and int(ev["QWEN4_PAGED_KV_PAGES"]) >= u["min_pages"]
        ), u
        assert u["pool"] // u["page_bytes"] == g["pages"] and u["page_bytes"] == 10 * 128 * int(
            ev["QWEN4_PAGED_KV_ROW_BYTES"]
        ), u  # 10 pool layers, not 11
        assert (
            json.loads(m["vllm_args"]["additional_config"])["tt"]["trace_region_size"] == 1280 << 20
            and json.loads(m["vllm_args"]["additional_config"])["tt"]["l1_small_size"] == L1_SMALL
        )
        assert (
            ev["TT_MODEL_CLASS_OVERRIDES"].endswith("vlm:Qwen4MTPForConditionalGeneration")
            and s["model_type"] == "VLM"
            and ev["TT_METAL_KERNEL_PATH"] == TREE
        )
        print(f"SPEC RUNTIME SELFTEST B={B} K={k}: {out}: pages {g['pages']} (nominal {g['nominal_pages']}), page {u['page_bytes']} B + idx {u.get('idx_page_bytes')} B, "
              f"fixed {g['fixed_bytes'] / (1 << 30):.3f} GiB of budget {g['budget'] / (1 << 30):.3f} GiB, {len(g['changed_env'])} env keys differ from the AR entry")  # fmt: skip
    print("SPEC RUNTIME SELFTEST PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gen", "selftest"])
    ap.add_argument("--T", default=TREE)
    ap.add_argument("--out")
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--trace-mb", type=int, default=1280)
    ap.add_argument("--frac", type=float, default=0.97)
    ap.add_argument("--credit-stream-bytes", type=int, default=0)
    ap.add_argument("--l1-small", type=int, default=L1_SMALL)
    ap.add_argument("--ksplit", choices=["keep", "0", "1"], default="keep")
    a = ap.parse_args()
    if a.mode == "selftest":
        selftest()
    else:
        k = a.k if a.k is not None else KS[a.B][-1]
        spec, gen = build(
            a.T, a.B, k, a.trace_mb, a.frac, credit_stream=a.credit_stream_bytes, ksplit=a.ksplit, l1_small=a.l1_small
        )
        write(spec, gen, a.out)
        print(
            f"wrote {a.out}: B {a.B}, pages {gen['pages']} (nominal {gen['nominal_pages']}), K {k}, trace {a.trace_mb} MB, {len(gen['changed_env'])} env keys differ from the AR entry"
        )
