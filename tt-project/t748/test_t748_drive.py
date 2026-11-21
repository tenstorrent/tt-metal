# FastH3 t748 driver: one ring joint SDPA call at 10Eros H3's shape (14 heads per chip, head dim 128, 9184 tokens per
# chip, q chunk 256, k chunk 512) on the 4x8 mesh, through the nightly test's own runner. Run only inside a blx06
# broker job (run748.sh): the nightly module detects the mesh at import and the runner opens it.
# T748_FIDELITY: lofi (the served default since #731: QK and PV matmuls at LoFi) or hifi2 (the test's default).
import json
import os
import time

import ttnn


def test_t748_sdpa(monkeypatch):
    import tests.nightly.blackhole.sdpa.test_ring_joint_sdpa as m

    fidelity = os.environ["T748_FIDELITY"]
    iters = int(os.environ.get("T748_ITERS", "2"))
    out = os.environ["T748_OUT"]
    assert fidelity in ("lofi", "hifi2"), fidelity
    mc = m.MESH_CONFIG
    assert (mc.tp_size, mc.sp_size) == (4, 8), f"expected the 4x8 mesh, got tp={mc.tp_size} sp={mc.sp_size}"
    model = m.RING_JOINT_PERF_MODEL_CONFIGS["minimax_h3_10s_768p"]

    seen = []
    real_config = ttnn.SDPAProgramConfig

    def config(**kw):
        if fidelity == "lofi":
            kw["matmul_math_fidelity"] = ttnn.MathFidelity.LoFi
        c = real_config(**kw)
        seen.append(str(getattr(c, "matmul_math_fidelity", "n/a")))
        return c

    monkeypatch.setattr(ttnn, "SDPAProgramConfig", config)

    # host wall time of each call, device queue drained before and after (first call: includes program compile)
    times = []
    real_call = m.call_sdpa

    def timed_call(*a, **kw):
        mesh = kw["mesh_device"]
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        r = real_call(*a, **kw)
        ttnn.synchronize_device(mesh)
        times.append(time.perf_counter() - t0)
        print(f"[t748] call {len(times)}: {times[-1] * 1e3:.2f} ms host wall", flush=True)
        return r

    monkeypatch.setattr(m, "call_sdpa", timed_call)

    nhq, nhk, nhv = m.scaled_model_heads_for_mesh(model, mc)
    t0 = time.perf_counter()
    m.run_ring_joint_sdpa(
        mc,
        m.BATCH_SIZE,
        nhq,
        nhk,
        model.seq_len * mc.sp_size,
        model.d_q,
        256,
        512,
        model.q_dtype,
        nhv=nhv,
        d_k=model.d_k,
        d_v=model.d_v,
        kv_dtype=model.kv_dtype,
        is_causal=False,
        is_balanced=False,
        do_check=False,
        num_iterations=iters,
    )
    res = {
        "fidelity": fidelity,
        "config_fidelity_seen": seen,
        "heads": [nhq, nhk, nhv],
        "seq": model.seq_len * mc.sp_size,
        "host_call_s": times,
        "runner_s": time.perf_counter() - t0,
    }
    with open(os.path.join(out, "driver.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"[t748] driver done: {res}", flush=True)
    assert len(times) == iters
