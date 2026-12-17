# Trial only: measure chunk_gdn_prep on its own, on one Blackhole card.
#
# Why: in the model, nulling this kernel's LLK work hangs two cores and takes the whole run with it, so
# the LLK part of an op worth 5.67 % of decode has no number. On its own the op costs minutes, not hours,
# a hang cannot poison a measurement that is not there, and its inputs come from the host, so they are
# real whatever the LLK does.
#
# Run it under tracy, once per arm, with its own kernel cache:
#   TT_METAL_CACHE=/tmp/c_base            python -m tracy -r -p -v -o out/base gdn_prep_isolation.py
#   TT_METAL_CACHE=/tmp/c_null TT_LLK_NULL=chunk_gdn_prep \
#                                         python -m tracy -r -p -v -o out/null gdn_prep_isolation.py
# The LLK part of the op is 1 - null/base on DEVICE KERNEL DURATION per call.

import os
import sys
import torch
import torch.nn.functional as F
import ttnn

_t = ttnn._ttnn.operations.transformer  # the prims are not registered as ttnn.transformer operations
KDIM = VDIM = 128
CHUNK = 32
REPS = int(os.environ.get("GDN_REPS", "20"))

# (bh, nc): the decode shape of Qwen3.8-27B is BH=12 at chunk_size 32 and key_dim 128 (from the op's
# ATTRIBUTES in run 48330234277). nc is swept because the profile does not state it; 16-8 is the unit
# test's full-grid case and is kept as a cross-check against a shape someone else already measures.
SHAPES = [(12, 1), (12, 4), (16, 8)]


def _up(device, t):
    return ttnn.from_torch(t.reshape(1, 1, *t.shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)


def _const_tiles(device, c=CHUNK):
    eye = torch.eye(c, dtype=torch.float32)
    tril = torch.tril(torch.ones(c, c, dtype=torch.float32))
    ones = torch.ones(c, c, dtype=torch.float32)
    ii, jj = torch.arange(32).unsqueeze(1), torch.arange(32).unsqueeze(0)
    lo_i, lo_j = ii < 16, jj < 16
    masks = torch.cat([(lo_i & lo_j).float(), (~lo_i & ~lo_j).float(), (~lo_i & lo_j).float()], dim=1)
    return (_up(device, eye), _up(device, tril), _up(device, ones), _up(device, masks))


def _make_inputs(bh, nc, seed=20260820):
    torch.manual_seed(seed)
    scale = KDIM**-0.5
    q = (F.normalize(torch.randn(bh, nc, CHUNK, KDIM), dim=-1) * scale).to(torch.bfloat16)
    k = F.normalize(torch.randn(bh, nc, CHUNK, KDIM), dim=-1).to(torch.bfloat16)
    v = (0.5 * torch.randn(bh, nc, CHUNK, VDIM)).to(torch.bfloat16)
    beta = torch.sigmoid(torch.randn(bh, nc, CHUNK))
    g = -F.softplus(torch.randn(bh, nc, CHUNK)) * 0.5
    return q, k, v, g, beta


def _gate(x):
    """[BH, NC, C] -> token-major [1, T, BH], as the prim reads it."""
    return x.reshape(x.shape[0], -1).transpose(0, 1).unsqueeze(0).contiguous()


def _dev(device, t, dtype):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def main():
    device = ttnn.open_device(device_id=0)
    try:
        consts = _const_tiles(device)
        for bh, nc in SHAPES:
            q, k, v, g, beta = _make_inputs(bh, nc)
            dq, dk, dv = _dev(device, q, ttnn.bfloat16), _dev(device, k, ttnn.bfloat16), _dev(device, v, ttnn.bfloat16)
            dg, db = _dev(device, _gate(g), ttnn.float32), _dev(device, _gate(beta), ttnn.float32)
            print(f"SHAPE bh={bh} nc={nc} reps={REPS}", flush=True)
            for _ in range(REPS):
                outs = _t.chunk_gdn_prep(dq, dk, dv, dg, db, *consts, chunk_size=CHUNK)
                for o in outs:
                    ttnn.deallocate(o)
            for t in (dq, dk, dv, dg, db):
                ttnn.deallocate(t)
            # Flush the device profiler here, not at close. Under the null build the op completes but
            # two cores never finish, so close_device times out and takes the unflushed data with it.
            ttnn.ReadDeviceProfiler(device)
            print(f"DONE bh={bh} nc={nc}", flush=True)
        ttnn.ReadDeviceProfiler(device)
    except Exception as e:
        print(f"ISOLATION FAILED: {e}", flush=True)
        raise
    print("ISOLATION OK", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    if os.environ.get("GDN_SKIP_CLOSE") == "1":
        # Only the arm that hangs at teardown leaves this way. The measurement is already on disk,
        # flushed per shape above. The base arm closes properly, because leaving a command queue open
        # puts the next arm's device open through cq_backing.
        os._exit(0)
    ttnn.close_device(device)


if __name__ == "__main__":
    main()
