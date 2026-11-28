"""t871: runs test_row_max_growth (both ids) on the arm's kernels and saves the op's output, so the arms can be
compared bit for bit: the row-max cut must not change it (c1 against c2), a broken rescale should (nors, nor2).
Copied by exa871.sh into the tree's tests/nightly/blackhole/sdpa folder. Env: T871_OUT (folder), T871_ARM."""
import hashlib
import json
import os

import pytest
import torch

from tests.nightly.blackhole.sdpa import test_sparse_ring_sdpa as T
from tests.nightly.blackhole.sdpa.test_sparse_ring_sdpa import runtime  # noqa: F401 (the device fixture)


@pytest.mark.parametrize("pooled", [True, False], ids=["pooled", "kept_only"])
def test_t871_growth(runtime, pooled, monkeypatch):  # noqa: F811
    out, arm = os.environ["T871_OUT"], os.environ["T871_ARM"]
    name = "pooled" if pooled else "kept_only"
    row = {"arm": arm, "id": f"test_row_max_growth[{name}]"}
    check = T._check

    def saving_check(tag, r, density, **kw):
        s = r["sparse"].float().contiguous()
        torch.save(s, f"{out}/{arm}-{name}.pt")
        row.update(
            md5=hashlib.md5(s.numpy().tobytes()).hexdigest(),
            shape=list(s.shape),
            finite=bool(torch.isfinite(s).all()),
            pcc_ref=T._pcc(r["ref"], r["sparse"]),
            scale=T._fit_scale(r["ref"], r["sparse"]),
            density=density,
        )
        return check(tag, r, density, **kw)

    monkeypatch.setattr(T, "_check", saving_check)
    try:
        T.test_row_max_growth(runtime, pooled)
        row["result"] = "passed"
    except AssertionError as e:
        row["result"] = f"failed: {e}"
    with open(f"{out}/growth.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
