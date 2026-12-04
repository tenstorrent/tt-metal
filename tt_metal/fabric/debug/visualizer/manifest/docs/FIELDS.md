# Fabric manifest fields

Every field the manifest records, with the compile-time argument or runtime argument that feeds it, and the compile-time arguments, defines and runtime arguments it leaves out. [FIELD_TABLES.md](FIELD_TABLES.md) explains the source tables, and [FORMAT.md](FORMAT.md) where fields sit in the manifest.

## Fields

### Router fields

Each `erisc<r>` of the `field_sets` block that `routers.<key>.fields` names.

| Key | Kind | Type | Category | Fed as | Written when |
| --- | --- | --- | --- | --- | --- |
| `edm_status` | l1 | `EDMStatus` | lifecycle | `EDM_STATUS_PTR_ADDR` |  |
| `termination_signal` | l1 | `TerminationSignal` | lifecycle | `TERMINATION_SIGNAL_ADDR` |  |
| `local_sync` | l1 | `unsigned int` | lifecycle | `EDM_LOCAL_SYNC_PTR_ADDR` |  |
| `local_tensix_sync` | l1 | `unsigned int` | lifecycle | `EDM_LOCAL_TENSIX_SYNC_PTR_ADDR` |  |
| `handshake` | l1 | `handshake_info_t` | lifecycle | `HANDSHAKE_ADDR` |  |
| `handshake_sender` | flag |  | lifecycle | `IS_HANDSHAKE_SENDER` |  |
| `erisc_sync` | stream_reg | `unsigned int` as `multi_risc_teardown_sync` | lifecycle | `MULTI_RISC_TEARDOWN_SYNC_STREAM_ID` |  |
| `retrain_sync` | stream_reg | `CoordinatedEriscContextSwitchState` as `eth_retrain_link_sync` | lifecycle | `ETH_RETRAIN_LINK_SYNC_STREAM_ID` |  |
| `notify_worker_src` | l1 | `unsigned int` | flow_control | `NOTIFY_WORKER_OF_READ_COUNTER_UPDATE_SRC_ADDR` |  |
| `my_direction` | enum | `eth_chan_directions` | kernel_params | `MY_DIRECTION` |  |
| `wait_for_host_signal` | flag |  | kernel_params | `WAIT_FOR_HOST_SIGNAL` |  |
| `idle_context_switching` | flag |  | kernel_params | `IDLE_CONTEXT_SWITCHING` |  |
| `context_switch_interval` | number |  | kernel_params | `SWITCH_INTERVAL` |  |
| `handshake_context_switch_timeout` | number |  | kernel_params | `DEFAULT_HANDSHAKE_CONTEXT_SWITCH_TIMEOUT` |  |
| `txq_spin_wait_completion_ack` | flag |  | kernel_params | `ETH_TXQ_SPIN_WAIT_RECEIVER_SEND_COMPLETION_ACK` |  |
| `txq_accept_ahead` | number |  | kernel_params | `DEFAULT_NUM_ETH_TXQ_DATA_PACKET_ACCEPT_AHEAD` |  |
| `txq_seq_update_timeout` | number |  | kernel_params | `ETH_TXQ_SEQ_UPDATE_TIMEOUT` |  |
| `risc_cpu_data_cache` | flag |  | kernel_params | `ENABLE_RISC_CPU_DATA_CACHE` |  |
| `vc0_bubble_flow_control` | flag |  | kernel_params | `ENABLE_DEADLOCK_AVOIDANCE` |  |
| `injection_min_free_slots` | number |  | flow_control | `BUBBLE_FLOW_CONTROL_INJECTION_SENDER_CHANNEL_MIN_FREE_SLOTS` (when `ENABLE_DEADLOCK_AVOIDANCE` is nonzero) |  |
| `speedy_vc0` | flag |  | kernel_params | `ENABLE_SPEEDY_VC0` |  |
| `forward_noc_vc` | number |  | kernel_params | `EDM_NOC_VC_FORWARD` |  |
| `local_write_noc_vc` | number |  | kernel_params | `EDM_NOC_VC_LOCAL_WRITE` |  |
| `all_paths_use_same_noc` | flag |  | kernel_params | `FORCE_ALL_PATHS_TO_USE_SAME_NOC` |  |
| `perf_telemetry` | l1 | `byte` × 32 | diagnostics | `PERF_TELEMETRY_BUFFER_ADDR` | `perf_telemetry_mode` is nonzero |
| `code_profiling` | l1 | `CodeProfilingTimerResult` | diagnostics | `CODE_PROFILING_BUFFER_ADDR` | `code_profiling_timers` is nonzero |
| `channel_trimming_capture_enabled` | flag |  | diagnostics | `ENABLE_CHANNEL_TRIMMING_RESOURCE_USAGE_CAPTURE` |  |
| `channel_trimming_capture` | l1 | `FabricDatapathUsageL1Results<true, 3, 10>` | diagnostics | `RESOURCE_USAGE_CAPTURE_OUTPUT_L1_ADDRESS` (when `ENABLE_CHANNEL_TRIMMING_RESOURCE_USAGE_CAPTURE` is nonzero) | `channel_trimming_capture_enabled` is nonzero |
| `local_handshake_master` | flag |  | lifecycle | `IS_LOCAL_HANDSHAKE_MASTER` |  |
| `handshake_enabled` | flag |  | kernel_params | `ENABLE_ETHERNET_HANDSHAKE` |  |
| `context_switch_enabled` | flag |  | kernel_params | `ENABLE_CONTEXT_SWITCH` |  |
| `opens_vc0_downstream_connections` | flag |  | lifecycle | `OPEN_DOWNSTREAM_VC0_CONNECTIONS` |  |
| `opens_vc1_downstream_connections` | flag |  | lifecycle | `OPEN_DOWNSTREAM_VC1_CONNECTIONS` |  |
| `teardown_check_iterations` | number |  | kernel_params | `ITERATIONS_BETWEEN_CTX_SWITCH_AND_TEARDOWN_CHECKS` |  |
| `telemetry_stats_mask` | number |  | kernel_params | `FABRIC_TELEMETRY_STATS_MASK` |  |
| `telemetry_enabled` | flag |  | diagnostics | `ENABLE_FABRIC_TELEMETRY` |  |
| `perf_telemetry_mode` | number |  | diagnostics | `PERF_TELEMETRY_MODE` |  |
| `code_profiling_timers` | number |  | diagnostics | `CODE_PROFILING_ENABLED_TIMERS` |  |
| `sender_txq` | number |  | kernel_params | `SENDER_TXQ_ID` |  |
| `receiver_txq` | number |  | kernel_params | `RECEIVER_TXQ_ID` |  |
| `intermesh_router` | flag |  | kernel_params | `IS_INTERMESH_ROUTER` |  |
| `intermesh_edge` | flag |  | kernel_params | `IS_INTERMESH_ROUTER_ON_EDGE` |  |
| `intramesh_edge` | flag |  | kernel_params | `IS_INTRAMESH_ROUTER_ON_EDGE` |  |
| `vc0_downstream_edm_size` | number |  | kernel_params | `VC0_DOWNSTREAM_EDM_SIZE` |  |
| `vc1_downstream_edm_size` | number |  | kernel_params | `VC1_DOWNSTREAM_EDM_SIZE` |  |
| `mesh_x_size` | number |  | kernel_params | `MESH_X_SIZE` (when `IS_2D_FABRIC` is nonzero) |  |
| `mesh_y_size` | number |  | kernel_params | `MESH_Y_SIZE` (when `IS_2D_FABRIC` is nonzero) |  |

### Sender channel fields

Each `erisc<r>` of the `field_sets` block that `routers.<key>.channels.senders.vc<v>.ch<c>.fields` names.

| Key | Kind | Type | Category | Fed as | Written when |
| --- | --- | --- | --- | --- | --- |
| `first_level_ack` | flag |  | flow_control | `ENABLE_FIRST_LEVEL_ACK_VC{}` |  |
| `is_injection_channel` | flag |  | flow_control | `SENDER_CH_{}_IS_INJECTION` |  |
| `free_slots` | stream_reg | `unsigned int` as `sender_free_slots` | flow_control | `SENDER_CHANNEL_{}_FREE_SLOTS_STREAM_ID` |  |
| `producer_credit_return_noc` | number |  | flow_control | `SENDER_CH_{}_ACK_NOC_ID` |  |
| `producer_credit_return_cmd_buf` | enum | `NocCmdBuf` | flow_control | `SENDER_CH_{}_ACK_CMD_BUF_ID` |  |
| `connection` | l1 | `ConnectionValue` | control_info | runtime argument `SENDER_CH_{}_CONNECTION_SEMAPHORE_ID` |  |
| `conn_info` | l1 | `EDMChannelWorkerLocationInfo` | control_info | `LOCAL_SENDER_CH_{}_CONN_INFO_ADDR` |  |
| `buffer_index_sem` | l1 | `SenderChannelProducerCursor` | control_info | runtime argument `SENDER_CH_{}_BUFFER_INDEX_SEMAPHORE_ID` |  |
| `static_connection` | flag |  | control_info | `SENDER_CH_{}_WAIT_STATIC_CONNECTION` |  |
| `live_check_skip` | flag |  | control_info | `SENDER_CH_{}_LIVE_CHECK_SKIP` |  |

### Receiver channel fields

Each `erisc<r>` of the `field_sets` block that `routers.<key>.channels.receivers.vc<v>.ch<c>.fields` names.

| Key | Kind | Type | Category | Fed as | Written when |
| --- | --- | --- | --- | --- | --- |
| `forwarding_disabled` | flag |  | kernel_params | `DISABLE_RX_CH{}_FORWARDING` |  |
| `intermesh_ingress` | flag |  | kernel_params | `IS_RECEIVER_CHANNEL_{}_INTERMESH_INGRESS` (when `IS_2D_FABRIC` is nonzero) |  |
| `forward_noc` | number |  | kernel_params | `RX_CH_{}_FWD_NOC_ID` |  |
| `forward_data_cmd_buf` | enum | `NocCmdBuf` | kernel_params | `RX_CH_{}_FWD_DATA_CMD_BUF_ID` |  |
| `forward_sync_cmd_buf` | enum | `NocCmdBuf` | kernel_params | `RX_CH_{}_FWD_SYNC_CMD_BUF_ID` |  |
| `downstream_sender_num_slots` | number |  | flow_control | `VC{}_DOWNSTREAM_SENDER_NUM_BUFFERS` |  |
| `local_write_noc` | number |  | kernel_params | `RX_CH_{}_LOCAL_WRITE_NOC_ID` |  |
| `local_write_cmd_buf` | enum | `NocCmdBuf` | kernel_params | `RX_CH_{}_LOCAL_WRITE_CMD_BUF_ID` |  |
| `pkts_sent` | stream_reg | `unsigned int` as `receiver_pkts_sent` | flow_control | `TO_RECEIVER_{}_PKTS_SENT_ID` |  |
| `completion_group_size` | number |  | flow_control | `RX_CH_{}_COMPLETION_GROUP_SIZE` |  |
| `num_trids` | number |  | kernel_params | `RX_CH_{}_NUM_TRIDS` |  |
| `trid_start` | number |  | kernel_params | `RX_CH_{}_TRID_START` |  |

### Downstream edge fields

Each `erisc<r>` of the `field_sets` block that `routers.<key>.intra_chip_downstream_edges.vc<v>.edge<n>.fields` names.

| Key | Kind | Type | Category | Fed as | Written when |
| --- | --- | --- | --- | --- | --- |
| `free_slots` | stream_reg | `unsigned int` as `downstream_free_slots` | flow_control | `VC{}_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_{}_STREAM_ID` |  |
| `teardown_sem` | l1 | `unsigned int` | control_info | runtime argument `VC{}_DOWNSTREAM_EDGE_{}_TEARDOWN_SEMAPHORE_ID` |  |
| `landing_ring_buffer_base` | number |  | control_info | runtime argument `VC{}_DOWNSTREAM_EDGE_{}_BUFFER_BASE` |  |
| `landing_noc_x` | number |  | control_info | runtime argument `VC{}_DOWNSTREAM_EDGE_{}_NOC_X` |  |
| `landing_noc_y` | number |  | control_info | runtime argument `VC{}_DOWNSTREAM_EDGE_{}_NOC_Y` |  |
| `landing_connection` | number |  | control_info | runtime argument `VC{}_DOWNSTREAM_EDGE_{}_REGISTRATION_ADDR` |  |
| `landing_conn_info` | number |  | control_info | runtime argument `VC{}_DOWNSTREAM_EDGE_{}_LOCATION_INFO_ADDR` |  |

## Arguments the manifest leaves out

The compile-time arguments, defines and runtime arguments the router kernel is fed that the manifest does not record, each with the reason. Runtime arguments are named by the label parse_runtime_args gives each word.

| Compile-time argument | Reason |
| --- | --- |
| `LOCAL_HANDSHAKE_MASTER_ETH_CHAN` | The local sync master's Ethernet channel, from KernelCreationContext. |
| `NUM_LOCAL_EDMS` | The chip's local_sync num_routers, from KernelCreationContext. |
| `EDM_CHANNELS_MASK` | The chip's local_sync router_channels_mask, from KernelCreationContext. |
| `MY_ERISC_ID` | The ERISC's index in the router's eriscs, which the manifest lists in RISC order. |
| `NUM_RECEIVER_CHANNELS` | The router's receiver count. The manifest lists the receivers from the builder's VC shape. |
| `DOWNSTREAM_VC{}_SENDER_POSITIONS` | Each downstream edge's landing channel as a fabric position (the VC's flat base plus the landing channel), 4 bits per edge slot; a slot with no edge holds a filler the router never forwards to. Each edge records its landing channel. |
| `SENDER_CH_{}_WORKER_CONNECTION_SEMAPHORE_ADDR` | A worker channel's connection semaphore, 0 on any other channel. The same L1 word as the sender's connection field, which reads it from the router's runtime args. |
| `LOCAL_ALLOC_NUM_ENTRIES` | The number of channel allocation entries. Each channel records its own entry's slots as its ring buffer, and the entries no channel uses are claimed through the sender positions that point at them. |
| `REMOTE_ALLOC_NUM_ENTRIES` | The number of the link peer's receiver allocation entries, one per receiver channel. Each receiver channel records the peer's at its index as its peer_receiver_slots. |
| `MAX_NUM_RECEIVER_CHANNELS` | builder_config::num_max_receiver_channels. |
| `MAX_NUM_VCS` | builder_config::MAX_NUM_VCS. |
| `SKIP_SRC_CH_ID_UPDATE` | Not read: the kernel derives the flag from FABRIC_TENSIX_EXTENSION_MUX_MODE (fabric_erisc_router_ct_args.hpp). |
| `PACKED_DOWNSTREAM_VC{}_SENDER_CHANNEL_IDS` | The edges' landing channels, packed; fed only in 2D with channel trimming capture. Each edge records its own. |
| `TO_SENDER_{}_PKTS_COMPLETED_ID` | A stream register for the channel's credits, which the router doesn't read: it takes every VC's credits through L1 counters (the router's credit_counters). |
| `TO_SENDER_{}_PKTS_ACKED_ID` | A stream register for the channel's credits, which the router doesn't read: it takes every VC's credits through L1 counters (the router's credit_counters). |
| `SENDER_CREDIT_AMORTIZATION_FREQUENCY` | Not read by the router: the kernel only checks it is nonzero on a speedy router (fabric_erisc_router_ct_args.hpp). |
| `RECEIVER_CREDIT_AMORTIZATION_FREQUENCY` | Not read by the router: the kernel only checks it is nonzero on a speedy router (fabric_erisc_router_ct_args.hpp). |
| `RISC_SERVICES_SENDER_CHANNELS` | Not read by the router: an ERISC's roles come from the channels it services (is_sender_role and is_receiver_role in router_common.hpp), which each channel's serviced_by_eriscs shows. |
| `RISC_SERVICES_RECEIVER_CHANNELS` | Not read by the router: an ERISC's roles come from the channels it services (is_sender_role and is_receiver_role in router_common.hpp), which each channel's serviced_by_eriscs shows. |
| `REMOTE_WORKER_SENDER_CHANNEL` | Not read by the router: in mux mode it takes the source channel of the packets it receives as 0. |
| `ETH_TXQ_SPIN_WAIT_SEND_NEXT_DATA` | Not read by the router. The host requires 0 (validate_router_config). |
| `ENABLE_INTERRUPTS` | Not read by the router. |
| `VC2_RECEIVER_FREE_SLOTS_STREAM_ID` | Not read by the router. |
| `NUM_DOWNSTREAM_CHANNELS` | Not read by the router. |
| `FUSE_RECEIVER_FLUSH_AND_COMPLETION_PTR` | Not read by the router beyond a static_assert that it is 1 (fabric_erisc_router_ct_args.hpp). |
| `NUM_ETH_PORTS` | Not read by the router. |
| `MY_ETH_CHANNEL` | Not yet described. |
| `NUM_DS_OR_LOCAL_TENSIX_CONNECTIONS` | Not yet described. |
| `LOCAL_RELAY_NUM_BUFFERS` | Not yet described. |
| `TENSIX_RELAY_LOCAL_FREE_SLOTS_STREAM_ID` | Not yet described. |
| `LINK_SYNC_ROLE` | The streaming profiler's link sync, fed on Blackhole when the profiler is on (link_sync::add_router_compile_args). Not yet described. |
| `LINK_SYNC_L1_ADDR` | The streaming profiler's link sync, fed on Blackhole when the profiler is on (link_sync::add_router_compile_args). Not yet described. |
| `LINK_SYNC_CHECK` | The streaming profiler's link sync, fed on Blackhole when the profiler is on (link_sync::add_router_compile_args). Not yet described. |

| Define | Reason |
| --- | --- |
| `FABRIC_2D` | The same fact as IS_2D_FABRIC: both come from is_2D_routing_enabled. |
| `ROUTING_MODE` | Fabric-wide: CreateEthernetKernel adds it to every fabric kernel (FabricContext::get_fabric_kernel_defines). |
| `UDM_MODE` | Fabric-wide: CreateEthernetKernel adds it to every fabric kernel (FabricContext::get_fabric_kernel_defines). |
| `FABRIC_1D_PKT_HDR_EXTENSION_WORDS` | Fabric-wide: CreateEthernetKernel adds it to every fabric kernel (FabricContext::get_fabric_kernel_defines). |
| `FABRIC_2D_PKT_HDR_ROUTE_BUFFER_SIZE` | Fabric-wide: CreateEthernetKernel adds it to every fabric kernel (FabricContext::get_fabric_kernel_defines). |
| `FABRIC_EXPRESS_ENABLED` | Fabric-wide: CreateEthernetKernel adds it to every fabric kernel (FabricContext::get_fabric_kernel_defines). |
| `FABRIC_EXPRESS_AXIS` | The mesh records it as express_axis. |
| `FORCE_WATCHER_OFF` | CreateEthernetKernel adds it when watcher is disabled on Ethernet cores. |

| Runtime argument | Reason |
| --- | --- |
| `RELAY_PRESENT` | Whether the UDM router has a relay connection; the relay's words follow only when it does (walk_router_relay_block). Not yet described. |
| `RELAY_BUFFER_BASE` | The UDM relay connection (walk_router_relay_block). Not yet described. |
| `RELAY_NOC_X` | The UDM relay connection (walk_router_relay_block). Not yet described. |
| `RELAY_NOC_Y` | The UDM relay connection (walk_router_relay_block). Not yet described. |
| `RELAY_REGISTRATION_ADDR` | The UDM relay connection (walk_router_relay_block). Not yet described. |
| `RELAY_LOCATION_INFO_ADDR` | The UDM relay connection (walk_router_relay_block). Not yet described. |
| `RELAY_FREE_SLOTS_STREAM_ID` | The UDM relay connection (walk_router_relay_block). Not yet described. |
| `RELAY_TEARDOWN_WORD` | The UDM relay connection (walk_router_relay_block). Not yet described. |
