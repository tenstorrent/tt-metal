# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU only (no ttnn import): Prefill.warm's bucket choice. Its prompts reach `bucket` tokens, so buckets above the
slot's token capacity (QSA block table = the state's max_seq_len) are skipped: test_generator_accuracy without the
long case sizes max_seq_len 4096 (32 blocks) and warm used to run the 8192 bucket into _plan's block table (IndexError).
warm_buckets and QSA_BLOCK_TOK are read from tt/prefill.py's source (the module imports ttnn); BLOCK_TOK is checked
against tt/qsa_prefill.py's.

  python models/autoports/qwen_qwen4_35b_a3b/tests/test_prefill_warm_cpu.py
"""

import ast
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TT = os.path.join(HERE, "..", "tt")


def load(path, names):
    tree = ast.parse(open(path).read())
    ns = {}
    nodes = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in names)
        or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in names for t in n.targets))
    ]
    exec(compile(ast.Module(nodes, []), path, "exec"), ns)
    return ns


def main():
    pf = load(os.path.join(TT, "prefill.py"), {"warm_buckets", "QSA_BLOCK_TOK"})
    qp = load(os.path.join(TT, "qsa_prefill.py"), {"BLOCK_TOK"})
    assert pf["QSA_BLOCK_TOK"] == qp["BLOCK_TOK"], (pf["QSA_BLOCK_TOK"], qp["BLOCK_TOK"])
    wb = pf["warm_buckets"]
    buckets = (128, 256, 512, 1024, 2048, 4096, 8192)
    ok = True
    for max_seq_len in (4000, 4088, 4096, 8000, 8184, 172032):
        # DeviceState: a slot has bpu = ceil((max_ctx + 8) / 128) blocks (its table row is padded to 16 blocks)
        bpu = math.ceil((max_seq_len + 8) / 128)
        cap = bpu * pf["QSA_BLOCK_TOK"]
        got = wb(buckets, cap)
        # every warm prompt (bucket - 1 tokens; WARM_CONT: 1 + bucket - 1) fits the table
        fits = all(b <= cap for b in got)
        # nothing that fits is dropped
        full = all(b in got for b in buckets if b <= cap)
        print(f"max_seq_len {max_seq_len}: table {cap} tokens, warm buckets {got}: fits {fits}, complete {full}")
        ok &= fits and full
    ok &= wb(buckets, None) == list(buckets)
    exp4096 = [128, 256, 512, 1024, 2048, 4096]
    ok &= wb(buckets, 4096) == exp4096  # the test_generator_accuracy case: 8192 skipped
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
