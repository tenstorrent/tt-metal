# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CV.1 (OWNER 2026-12-02, convergence check before model_bringup is reset to model_bringup_batching): every single-request
cross-branch record this branch wrote (tests/test_cross_branch.py, CROSS_LABEL bt_cv1_*) against its model_bringup
counterpart (written in a model_bringup worktree with the same test file). CPU only: reads the records under
/scratch/$USER/bringup/deepseek_v41_flash_d_p/cross_branch/ (cross_branch_common.record_dir), no device, no model.

Pairs (batching record -> model_bringup record):
    bt_cv1_5120          -> mb_cl1_5120          (DECODER_SKIP off, chunk 5120; model_bringup's record at CL.1's tip)
    bt_cv1_8192          -> mb_cv1_8192          (off, 8192, MM_TUNED256 on both)
    bt_cv1_5120_decode   -> mb_cv1_5120_decode   (CROSS_SKIP=decode: the cap chunk and the 128-row encoder replay)
    bt_cv1_8192_decode   -> mb_cv1_8192_decode

Metrics: cv1_mismatch = entries that differ summed over the pairs (an entry only one record holds counts too: the two
branches must write the same records); cv1_compared = entries compared (both hold); per pair cv1_mismatch_<pair> /
cv1_compared_<pair>; cv1_repeat_mismatch = the records' own repeat mismatches (each record ran its workload twice).
Each pair must have run the same workload (chunk, prefix, CROSS_SKIP, golden hash) and the batching record must come from
model_bringup_batching, the other from model_bringup. The first differing entry of a pair is printed.

    PYTHONPATH=$PWD scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/test_cv1_records.py
"""

from __future__ import annotations

from models.demos.common.bringup.core import metrics
from models.demos.deepseek_v41_flash_d_p.tests import cross_branch_common as X

PAIRS = (
    ("bt_cv1_5120", "mb_cl1_5120"),
    ("bt_cv1_8192", "mb_cv1_8192"),
    ("bt_cv1_5120_decode", "mb_cv1_5120_decode"),
    ("bt_cv1_8192_decode", "mb_cv1_8192_decode"),
)
BT_BRANCH = "dnijemcevic/model_bringup_batching"
MB_BRANCH = "dnijemcevic/model_bringup"


def compare_pair(bt: dict, mb: dict) -> dict:
    """The two records' entries -> X.compare plus the workload checks; mismatch counts one-sided entries too."""
    for k in ("chunk", "prefix"):
        assert bt.get(k) == mb.get(k), f"{bt['label']} vs {mb['label']}: {k} {bt.get(k)} != {mb.get(k)}"
    assert bt.get("skip", "off") == mb.get("skip", "off"), (bt.get("skip"), mb.get("skip"))
    gb, gm = bt.get("golden", {}).get("hash"), mb.get("golden", {}).get("hash")
    assert gb == gm, f"{bt['label']} vs {mb['label']}: golden {gb} != {gm}"
    c = X.compare(bt["entries"], mb["entries"])
    c["mismatch_total"] = c["mismatch"] + len(c["only_here"]) + len(c["only_ref"])
    return c


def test_cv1_records():
    total_bad = total_cmp = total_rep = 0
    rows = []
    for bt_label, mb_label in PAIRS:
        bt, mb = X.read(bt_label), X.read(mb_label)
        assert bt.get("branch") == BT_BRANCH, f"{bt_label}: branch {bt.get('branch')} (wants {BT_BRANCH})"
        assert mb.get("branch") == MB_BRANCH, f"{mb_label}: branch {mb.get('branch')} (wants {MB_BRANCH})"
        c = compare_pair(bt, mb)
        rep = len(bt.get("repeat_mismatch", [])) + len(mb.get("repeat_mismatch", []))
        metrics.record(f"cv1_mismatch_{bt_label}", c["mismatch_total"])
        metrics.record(f"cv1_compared_{bt_label}", c["compared"])
        total_bad += c["mismatch_total"]
        total_cmp += c["compared"]
        total_rep += rep
        rows.append(
            f"| {bt_label} ({bt['head'][:11]}) | {mb_label} ({mb['head'][:11]}) | {bt.get('skip', 'off')} | "
            f"{c['compared']} | {c['mismatch_total']} | {c['first']} | {rep} |"
        )
        print(
            f"CV1 {bt_label} vs {mb_label}: {c['mismatch']} of {c['compared']} entries differ (first {c['first']}); "
            f"only here {c['only_here'][:6]}, only in {mb_label} {c['only_ref'][:6]}; repeat mismatches {rep}"
        )
    table = "\n".join(
        ["| batching record | model_bringup record | DECODER_SKIP | compared | differ | first differing | repeat |"]
        + ["|---|---|---|---|---|---|---|"]
        + rows
    )
    print(table)
    metrics.record("cv1_records_table", table)
    metrics.record("cv1_mismatch", total_bad)
    metrics.record("cv1_compared", total_cmp)
    metrics.record("cv1_repeat_mismatch", total_rep)
    assert total_rep == 0, f"{total_rep} entries differ between a record's own two runs"
    assert total_bad == 0, f"{total_bad} entries differ between the branches"
