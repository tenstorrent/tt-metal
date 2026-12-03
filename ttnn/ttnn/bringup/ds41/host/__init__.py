# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""deepseek_v41_flash_d_p's host-side helpers of its ops (no op lives here; F328: ds41/host is not an op):

    gmm        ttnn.bringup.ds41.grouped_matmul's shape check (plan / supported / column_split)
    gmm_bank   its bank-local weight layout (option w_layout): plan, regions, upload
    moe_weights      ttnn.bringup.ds41.moe_block.flat_routed_expert's weights in its bank layout (weights_nk), the plan
    expert_upload    the routed experts' pinned upload window (pinned_upload)
"""
