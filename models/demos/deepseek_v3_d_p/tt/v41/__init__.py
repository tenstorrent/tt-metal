# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# dnij port (DS41F-0183): copied from tt-metal-1017-serve, branch sdawle/dsv41p_1017_tt-d-gen, commit fddc0529841,
# models/demos/deepseek_v3_d_p/tt/v41/__init__.py;
# unchanged below this header except where marked "dnij port" (port plan: STUDY.md 5(c)).
"""DeepSeek-V4.1-Flash pure-ttnn prefill (the encoder half: layers 0..19 + layer 20's KV) for the disaggregated
prefill -> KV hand-off -> 48-stage decode ring (tt-blaze DS41F-0037). Plan: tt-blaze docs/deepseek_v4_1_flash/
disagg_prefill_plan.md."""
