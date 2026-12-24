# Joint decode + prefill replica tables (moe_rc) - DeepSeek-V4.1-Flash 0.30

Loaded through `DSV41_MOE_RC_TABLE=<file>` (tt/moe_rc.py `Plan.load`: npz with `rep_r<R>` [40, 384] int64, the replica chip of each expert, -1 none; `pop` copied from the release file).
The catalog entries point at `/home/container_app_user/tt-metal/models/demos/blackhole/deepseek_v41_flash/tables/<file>` (the path of these files in the image).

| B | file | DSV41_MOE_RC setting | sha256 |
|---|---|---|---|
| 4 | rc_joint_b4.npz | DSV41_MOE_RC=2, all layers, DSV41_MOE_RC_MINMAX=1 | aa8c7a9ea4fc15b07b404ac93c79ab47465027a1f012c08b865e8b0fd1a4473d |
| 8 | rc_joint_b8.npz | DSV41_MOE_RC=2, all layers, DSV41_MOE_RC_MINMAX=1 | 7276ec6fe7e307023329ccedd8345d8f8850f99b3315c50198c2b19301cff504 |
| 16 | rc_joint_b16_r1_18.npz | DSV41_MOE_RC=1, DSV41_MOE_RC_LAYERS=2,3,5,7,8,10,11,12,14,16,18,20,22,24,25,26,28,37, DSV41_MOE_RC_MINMAX=1 | 206e98ff46b488189127a7703e4697ece67c741a0dc323de08a981a97c16181a |

Provenance: made by the rf-xspec lane on 2026-12-22 (files dated 04:59 / 18:52-18:53Z) from the served 0.29.2 AgentX captures (release catalog per B at c=B, the image's run_agentx.sh; decode rounds
and P chunks, each weighted by how often it ran); decode's moe_rc rules: one in-column copy per expert, <= R per chip; fit on the first half of the window. Generator: rf-xspec's `tools/lb_joint.py`
(with `tools/table.py`) in `/mnt/tt-data/ssinghal/dsv4-logs/program/decode_opt/rel11/roofline/xspec/` (method and caveats: LOADBALANCE.md section 4; per-file notes: tables/README.md there).
These are byte copies of the files the arms mounted at /home/container_app_user/xtables/ (sha256 above = xspec/tables/SHA256SUMS). `rc_joint_b16_r1_23.npz` is not shipped: no 0.30 catalog entry references it.
