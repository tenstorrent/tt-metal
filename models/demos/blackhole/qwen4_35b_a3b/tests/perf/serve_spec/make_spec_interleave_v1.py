#!/usr/bin/env python3
"""make_spec_interleave_v1.py: the B=8 K=7 spec entry with prefill/decode interleave = the _k7int3_pin spec + the AR chunked keys (gate_spec_v5_chunked/b8_1m_e4m3_tip_chunked8k_vlm).  CPU only.
T (PYTHONPATH / EXTRA_MODELS_DIR) = the new tree, but TT_METAL_KERNEL_PATH stays the PIN tree: the JIT cache key holds the kernel path (D-691), the kernel sources of the two trees are byte-identical, so the warm cache applies.
The sidecar records it as ``kp``; serve_spec_lib_v3.sh checks ``e[TT_METAL_KERNEL_PATH] == g[kp]``.
  python3 make_spec_interleave_v1.py --T /home/ttuser/ssinghal/wt/qwen4_spec_il"""
import argparse
import hashlib
import json
import os

S = "/home/ttuser/ssinghal/qwen4_program/b7/b7-serving/s4/serve_spec"
SRC = f"{S}/b8_1m_e4m3_tip_k7_vlm_l1s6144_qsarows_k7int3_pin.spec.json"
PIN = "/home/ttuser/ssinghal/wt/qwen4_k7_pin"
AR_TT = {
    "prefill_chunk_alignment": 4096,
    "decode_interleave_enabled": True,
    "decode_interleave_prefill_steps": 2,
    "decode_interleave_decode_steps": 1,
}


def build(T):
    spec, gen = json.load(open(SRC)), json.load(open(SRC + ".gen.json"))
    d = spec["device_model_spec"]
    e, v = d["env_vars"], d["vllm_args"]
    old = gen["T"]
    for k in ("PYTHONPATH", "EXTRA_MODELS_DIR"):
        e[k] = e[k].replace(old, T)
    assert e["TT_METAL_KERNEL_PATH"] == PIN == old
    e["QWEN4_CHUNKED_PREFILL"], e["QWEN4_SPEC_CHUNKED_PREFILL"] = "1", "1"
    v.pop("no_enable_chunked_prefill")
    v.update(enable_chunked_prefill=True, max_num_batched_tokens="8192", long_prefill_token_threshold="4096")
    ac = json.loads(v["additional_config"])
    ac["tt"].update(AR_TT)
    v["additional_config"] = json.dumps(ac)
    return spec, gen


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", required=True)
    ap.add_argument("--out", default=SRC.replace("_pin.spec.json", "_pin_il.spec.json"))
    a = ap.parse_args()
    T = os.path.realpath(a.T)
    spec, gen = build(T)
    json.dump(spec, open(a.out, "w"), indent=2)
    gen.update(
        T=T,
        kp=PIN,
        base=SRC,
        variant=gen["variant"]
        + " | _pin_il: tree wt/qwen4_spec_il, QWEN4_CHUNKED_PREFILL=1 + QWEN4_SPEC_CHUNKED_PREFILL=1, chunked8k keys, kernel path = the pin tree",
        spec_sha256=hashlib.sha256(open(a.out, "rb").read()).hexdigest(),
    )
    json.dump(gen, open(a.out + ".gen.json", "w"), indent=2)
    print("wrote", a.out)
