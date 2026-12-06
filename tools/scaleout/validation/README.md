# Multi-Node Cluster Validation Tooling

This tool provides Tenstorrent Scaleout users with the ability to validate the connectivity and health of the Ethernet Interconnect backing their Multi-Node Cluster.

It performs Physical Discovery on the cluster, retrieving all Active Ethernet Connections between all visible chips.

The discovered state is then compared against an expected/golden representation of the cluster (passed in either as a Logical Cabling Descriptor and Deployment Descriptor, or as a Factory System Descriptor).

Any discrepancies, in the form of missing chips or connections are reported to the user.

Additionally, the user can choose to send point to point traffic across all discovered connections, and validate the health of the links.

For multi-node validation, this tool relies on **MPI** as the distributed process launcher. In these cases, wrap your validation call with **`mpirun`** and pass the appropriate **hostfile** (or equivalent host list). That pattern applies directly to `./build/tools/scaleout/run_cluster_validation`.

For **TT-Metal / TTNN** workloads that need **rank bindings** and a **Mesh Graph Descriptor** (for example SuperPod fabric tests), use **`tt-run`** instead of hand-rolling `mpirun` arguments when possible. `tt-run` can **auto-generate** rank bindings and rankfiles from an MGD plus `--hosts` (see [tt-run README](../../../ttnn/ttnn/distributed/README_ttrun.md)); you can still use **legacy** mode with an explicit `--rank-binding` and rankfile when you need full control.

## Usage

Arguments required by the tool are captured below:

```
./build/tools/scaleout/run_cluster_validation --help

Utility to validate Ethernet Links and Connections for a Multi-Node TT Cluster
Compares live system state against the requested Cabling and Deployment Specifications

Arguments:
  --cabling-descriptor-path: Path to cabling descriptor
  --deployment-descriptor-path: Path to deployment descriptor
  --factory-descriptor-path: Path to factory descriptor
  --global-descriptor-path: Path to global descriptor (for cases where the user wants validate pregenerated cluster state against the expected state - live discovery will not be performed in this case)
  --output-path: Path to output directory
  --hard-fail: Fail on warning
  --log-ethernet-metrics: Log live ethernet statistics
  --print-connectivity: Print Ethernet Connectivity between ASICs
  --send-traffic: Send traffic across detected links
  --num-iterations: Number of iterations to send traffic
  --data-size: Data size (bytes) sent across each link per iteration
  --packet-size-bytes: Packet size (bytes) sent across each link
  --sweep-traffic-configs: Sweep pre-generated traffic configurations across detected links (stress testing)
  --max-retrains: Number of times a missing link is retrained before it is reported as unretrainable
  --skip-retrain: Do not retrain or reset missing Ethernet links; report them and continue
  --qsfp-module-reset: On every retrain iteration, each host first resets the QSFP-DD modules on its side of the missing links (Blackhole Galaxy)
  --qsfp-reset-tool: Path to the tt-qsfp binary (default: tt-qsfp on PATH)
  --qsfp-reset-settle-s: Seconds to wait after all hosts have reset their modules (default: 1)
  --qsfp-reset-timeout-s: Timeout per tt-qsfp invocation, one per UBB (default: 120)
  --qsfp-reset-dry-run: Print the module resets that would be issued without touching the modules
  --qsfp-reset-via-ssh: Issue the module reset through ssh to this host (for running inside a container)
  --help: Print usage information

To run on a multi-node cluster, use mpirun with a --hostfile option
```

Notes:
 - Validating connectivity requires the user to pass in an expected representation of the cluster. This can be done by specifying the `--cabling-descriptor-path` and `--deployment-descriptor-path` arguments
 - Alternatively, the user can pass in a Factory System Descriptor (FSD) file, which is a serialized representation of the expected cluster state. This can be done by specifying the `--factory-descriptor-path` argument
 - The descriptors mentioned above are deployment specific. Instructions for generating and using these descriptors can be found in the [Cabling Generator README](../README.md)
 - For cases where the user wants to run validation in an automated environment (CI/CD), the user can specify the `--hard-fail` argument to ensure that errors are thrown if missing connections or unhealthy links are detected
 - To validate the health of all discovered links, the user can choose to send point to point traffic across the interconnect, using the `--send-traffic` argument
 - Links can be stress tested by sweeping over pregenerated traffic configurations across the interconnect, using the `--sweep-traffic-configs` argument
 - Alternatively, for advanced use cases, the user can specify their own traffic pattern by passing in the data and packet size arguments, along with the number of iterations they want to send traffic for
 - Live Ethernet Metrics (after every iteration of sending traffic) can be logged to the terminal by using the `--log-ethernet-metrics` argument
 - Physical Connectivity between the ASICs can be logged to the terminal by using the `--print-connectivity` argument

### QSFP module reset during link retrain (Blackhole Galaxy)

When validation finds links missing against the golden descriptor, it retrains them up to `--max-retrains` times: each iteration resets the Ethernet links on both ends and re-runs discovery. With `--qsfp-module-reset`, every iteration first has each host reset the QSFP-DD modules (cages) on its own side of the still-missing links, through the `tt-qsfp` tool (`reset` command, a CMIS SoftwareReset over IPMI I2C that the tool then confirms by waiting for the module to come back), then all hosts wait `--qsfp-reset-settle-s` seconds before the Ethernet link reset. Both ends of a cross-host cable are covered because each host sees its own endpoints. On-board (trace) links have no module and are left alone.

`tt-qsfp` ships in the `tt-syseng-diag` Debian package, version 0.2.0 or newer (it installs to `/usr/local/bin/tt-qsfp`; `man tt-qsfp` documents it). Older builds of the same tool (`bh_glx_cable_mgmt`) have no per-cage result codes and are not supported here.

Requirements and notes:
 - The tool must be at the same path on every host (`--qsfp-reset-tool`), and each host needs passwordless `sudo` for `ipmitool`, which the tool calls. A host without either logs the failure, stops issuing module resets for the rest of the run, and continues with the Ethernet link retrain.
 - Inside a container (for example `mpi-docker`), the process runs as the caller's uid and does not see the host's sudo rules. Pass `--qsfp-reset-via-ssh` so the tool runs on the host through `ssh <this host>`; key-based ssh to every host is already required by `mpirun`, but the container has no ssh agent, so the key itself must be readable from the caller's `$HOME`.
 - `--qsfp-reset-dry-run` prints the exact `tt-qsfp` commands per host without touching any module. Use it first on a new cluster to confirm the UBB and cage numbering.
 - A failed module reset never stops the Ethernet link retrain. Outcomes that cannot change within a run (tool missing, no `ipmitool`/sudo, bad arguments) disable further module resets on that host; cage-level outcomes (reset did not take, empty cage, bus fault, BMC timeout, unsupported) are retried on every iteration.
 - Not compatible with `--skip-retrain`.

Result codes: validation runs `tt-qsfp reset --format json` once per UBB and reads the per-cage `error_code` from the JSON report; the tool's exit status (the most severe code across the cages of that invocation) is the fallback when the report is missing. The outcome recorded per cage is one of:

| Outcome | tt-qsfp exit / `error_code` | Meaning |
|---|---|---|
| `ok` | 0 / `ok` | module reset and confirmed back |
| `failed` | 1 / `failed` | the cage answered but the reset did not take (detail carries the reason) |
| `usage_error` | 2 | bad argument; disables module reset on the host for the run |
| `not_present` | 3 / `not_present` | cage is empty |
| `bus_fault` | 4 / `bus_fault` | board or bus fault |
| `bmc_timeout` | 5 / `bmc_timeout` | the BMC did not answer |
| `ipmi_unavail` | 6 / `ipmi_unavail` | `ipmitool` or passwordless sudo missing; disables module reset on the host for the run |
| `not_supported` | 7 / `not_supported` | the module does not advertise the feature |
| `timed_out` | 124 | the invocation hit `--qsfp-reset-timeout-s` |
| `ssh_failed` | 255 with `--qsfp-reset-via-ssh` | ssh to the host failed |
| `tool_error` | anything else | tool not found or not executable, or no usable output; disables module reset on the host for the run |

Each UBB's result is logged per host (`[host] QSFP module reset ubb1: qsfp6 ok, qsfp7 failed (...)`), and the run writes a per-host `qsfp_module_reset_report_<hostname>.csv` in the output directory with the columns `Host,UBB,Port,Reset_Attempts,Reset_Ok,Last_Result,Last_Detail`.


## Extending to Multi-Node Clusters
As mentioned above, MPI is the distributed process launcher for multi-node discovery and validation. This is straightforward once you have MPI and cluster networking configured.

### `run_cluster_validation` with `mpirun`

For the Ethernet validation binary, call **`mpirun`** directly with a hostfile (or `--host`) and any site-specific MCA options:

```
mpirun --hostfile path/to/hostfile --deployment-specific-mpi-args ./build/tools/scaleout/run_cluster_validation --additional-arguments-depending-on-use-case
```

You may need extra MPI arguments for your environment (for example the NIC for TCP: `--mca btl self,tcp --mca btl_tcp_if_include <nic>`, CPU binding, etc.).

The hostfile lists the hosts that participate in validation. Example (four hosts, one slot each):

```
hostname0 slots=1
hostname1 slots=1
hostname2 slots=1
hostname3 slots=1
```

### `tt-run` for TT stack tests (fabric, multi-mesh, etc.)

For binaries that consume **rank bindings** and an **MGD** (see [SuperPod and Multi-Mesh Fabric Testing](#superpod-and-multi-mesh-fabric-testing) below), prefer **`tt-run`**. See the full launcher guide: [ttnn/ttnn/distributed/README_ttrun.md](../../../ttnn/ttnn/distributed/README_ttrun.md) (**auto allocation** vs **legacy** mode, `generated/ttrun/` cache, `--force-rediscovery`, mock clusters).

## Generated Output Files

The tool will generate the following output files to be viewed by the user:

- `global_system_descriptor_0.yaml`: The Global System Descriptor (GSD) for the cluster. This is a YAML file containing a serialized representation of the discovered cluster state. Compute Node and Cluster information are included in this file.
- `ethernet_metrics_report.csv`: This file contains Live Metrics collected across all links in the cluster, each time traffic was sent over the interconnect. This file is only generated when the `--log-ethernet-metrics` argument is used. Metrics include: Link Retrain Count, CRC Error Count, Corrected Codeword Count, Uncorrected Codeword Count, Mismatched Words
- `link_retrain_report.csv`: One row per link endpoint that was retrained, with its retrain count. Only written when at least one retrain happened.
- `unretrainable_channels.yaml`: The endpoints still missing after the retrain budget was spent. Only written on that failure path.
- `qsfp_module_reset_report_<hostname>.csv`: One file per host, one row per QSFP-DD cage (UBB, port) with the number of module resets attempted, how many `tt-qsfp` reported as `ok`, and the last result code and detail. Only written with `--qsfp-module-reset` when at least one module reset was attempted.

## Common Usage Patterns

Validate Connectivity Only (with expected cabling and deployment descriptors):
```
./build/tools/scaleout/run_cluster_validation --cabling-descriptor-path <path_to_cabling_descriptor> --deployment-descriptor-path <path_to_deployment_descriptor>
```

Validate Connectivity Only (with expected factory system descriptor):
```
./build/tools/scaleout/run_cluster_validation --factory-descriptor-path <path_to_factory_descriptor>
```

Validate Connectivity and Send Traffic:
```
./build/tools/scaleout/run_cluster_validation --cabling-descriptor-path <path_to_cabling_descriptor> --deployment-descriptor-path <path_to_deployment_descriptor> --send-traffic
```

Validate Connectivity and Run Stress Test:
```
./build/tools/scaleout/run_cluster_validation --cabling-descriptor-path <path_to_cabling_descriptor> --deployment-descriptor-path <path_to_deployment_descriptor> --send-traffic --sweep-traffic-configs
```

Logging Live Ethernet Metrics and Printing Connectivity:
```
./build/tools/scaleout/run_cluster_validation --send-traffic --log-ethernet-metrics --print-connectivity
```

Stress Testing with Custom Traffic Configuration:
```
./build/tools/scaleout/run_cluster_validation --cabling-descriptor-path <path_to_cabling_descriptor> --deployment-descriptor-path <path_to_deployment_descriptor> --send-traffic --data-size <data_size> --packet-size-bytes <packet_size_bytes> --num-iterations <num_iterations>
```

## Understanding the Terminal Output

If the cluster is in a healthy state, the user should see the following output:
```
| info     |     Distributed | ✓ All Detected Links are healthy.
```

In case the cluster is in an unhealthy state, the user will be which links are unhealthy, why they are unhealthy (missing connections, increasing Retrain Count, CRC Errors, etc.) and a failure report will be generated.

The log below is an example of a failure report that gets generated when links are unable to route traffic.

```
╔═══════════════════════════════════════════════════════════════════════════════════════════════════╗
║                              FAULTY LINKS REPORT                                                  ║
╚═══════════════════════════════════════════════════════════════════════════════════════════════════╝
Total Faulty Link Occurrences: 40
Total Failure Instances: 40

Host                Tray  ASIC  Ch   Unique ID     Retrains    CRC Err       Uncorrected CW    Mismatch Words  Failure Type      Pkt Size    Data Size
---------------------------------------------------------------------------------------------------------------------------------------------------------
metal-wh-15         3     1     6    0x036190e058  0           0x0           0x0               1               Data Mismatch     64 B        155648 B
metal-wh-15         3     1     0    0x036190e058  0           0x0           0x0               1               Data Mismatch     64 B        155648 B
metal-wh-15         1     1     7    0x036190e019  0           0x0           0x0               1               Data Mismatch     64 B        155648 B
metal-wh-15         1     1     0    0x036190e019  0           0x0           0x0               1               Data Mismatch     64 B        155648 B
metal-wh-15         4     1     0    0x036190e00c  0           0x0           0x0               1               Data Mismatch     64 B        155648 B
metal-wh-15         4     1     6    0x036190e00c  0           0x0           0x0               1               Data Mismatch     64 B        155648 B
metal-wh-15         1     0     14   0x026190e019  0           0x0           0x0               1               Data Mismatch     64 B        155648 B
metal-wh-15         1     0     6    0x026190e019  0           0x0           0x0               1               Data Mismatch     64 B        155648 B
metal-wh-15         1     0     7    0x026190e019  0           0x0           0x0               1               Data Mismatch     64 B        155648 B
metal-wh-15         3     1     1    0x036190e058  0           0x0           0x0               1               Data Mismatch     64 B        155648 B
```

If missing connections are detected, they will be logged to the terminal in the following format:
```
Channel Connections found in FSD but missing in GSD (11 connections):
  - PhysicalChannelEndpoint{hostname='metal-wh-09', tray_id=1, asic_channel=AsicChannel{asic_location=0, channel_id=6}} <-> PhysicalChannelEndpoint{hostname='metal-wh-09', tray_id=4, asic_channel=AsicChannel{asic_location=0, channel_id=6}}
  - PhysicalChannelEndpoint{hostname='metal-wh-09', tray_id=1, asic_channel=AsicChannel{asic_location=0, channel_id=7}} <-> PhysicalChannelEndpoint{hostname='metal-wh-09', tray_id=4, asic_channel=AsicChannel{asic_location=0, channel_id=7}}
  - PhysicalChannelEndpoint{hostname='metal-wh-09', tray_id=3, asic_channel=AsicChannel{asic_location=0, channel_id=14}} <-> PhysicalChannelEndpoint{hostname='metal-wh-09', tray_id=4, asic_channel=AsicChannel{asic_location=0, channel_id=14}}
  - PhysicalChannelEndpoint{hostname='metal-wh-09', tray_id=3, asic_channel=AsicChannel{asic_location=0, channel_id=15}} <-> PhysicalChannelEndpoint{hostname='metal-wh-09', tray_id=4, asic_channel=AsicChannel{asic_location=0, channel_id=15}}
  - PhysicalChannelEndpoint{hostname='metal-wh-09', tray_id=4, asic_channel=AsicChannel{asic_location=0, channel_id=9}} <-> PhysicalChannelEndpoint{hostname='metal-wh-09', tray_id=4, asic_channel=AsicChannel{asic_location=1, channel_id=1}}
  - PhysicalChannelEndpoint{hostname='metal-wh-10', tray_id=1, asic_channel=AsicChannel{asic_location=0, channel_id=14}} <-> PhysicalChannelEndpoint{hostname='metal-wh-10', tray_id=2, asic_channel=AsicChannel{asic_location=0, channel_id=14}}
  - PhysicalChannelEndpoint{hostname='metal-wh-10', tray_id=1, asic_channel=AsicChannel{asic_location=0, channel_id=15}} <-> PhysicalChannelEndpoint{hostname='metal-wh-10', tray_id=2, asic_channel=AsicChannel{asic_location=0, channel_id=15}}
  - PhysicalChannelEndpoint{hostname='metal-wh-10', tray_id=2, asic_channel=AsicChannel{asic_location=0, channel_id=6}} <-> PhysicalChannelEndpoint{hostname='metal-wh-11', tray_id=2, asic_channel=AsicChannel{asic_location=0, channel_id=6}}
  - PhysicalChannelEndpoint{hostname='metal-wh-10', tray_id=2, asic_channel=AsicChannel{asic_location=0, channel_id=7}} <-> PhysicalChannelEndpoint{hostname='metal-wh-11', tray_id=2, asic_channel=AsicChannel{asic_location=0, channel_id=7}}
  - PhysicalChannelEndpoint{hostname='metal-wh-10', tray_id=2, asic_channel=AsicChannel{asic_location=0, channel_id=8}} <-> PhysicalChannelEndpoint{hostname='metal-wh-10', tray_id=2, asic_channel=AsicChannel{asic_location=1, channel_id=0}}
  - PhysicalChannelEndpoint{hostname='metal-wh-10', tray_id=2, asic_channel=AsicChannel{asic_location=0, channel_id=9}} <-> PhysicalChannelEndpoint{hostname='metal-wh-10', tray_id=2, asic_channel=AsicChannel{asic_location=1, channel_id=1}}

Port Connections found in FSD but missing in GSD (6 connections):
  - PhysicalPortEndpoint{hostname='metal-wh-09', aisle='A', rack=2, shelf_u=32, tray_id=1, port_type=QSFP_DD, port_id=1} <-> PhysicalPortEndpoint{hostname='metal-wh-09', aisle='A', rack=2, shelf_u=32, tray_id=4, port_type=QSFP_DD, port_id=1}
  - PhysicalPortEndpoint{hostname='metal-wh-09', aisle='A', rack=2, shelf_u=32, tray_id=3, port_type=WARP100, port_id=1} <-> PhysicalPortEndpoint{hostname='metal-wh-09', aisle='A', rack=2, shelf_u=32, tray_id=4, port_type=WARP100, port_id=1}
  - PhysicalPortEndpoint{hostname='metal-wh-09', aisle='A', rack=2, shelf_u=32, tray_id=4, port_type=TRACE, port_id=1} <-> PhysicalPortEndpoint{hostname='metal-wh-09', aisle='A', rack=2, shelf_u=32, tray_id=4, port_type=TRACE, port_id=2}
  - PhysicalPortEndpoint{hostname='metal-wh-10', aisle='A', rack=2, shelf_u=28, tray_id=1, port_type=WARP100, port_id=1} <-> PhysicalPortEndpoint{hostname='metal-wh-10', aisle='A', rack=2, shelf_u=28, tray_id=2, port_type=WARP100, port_id=1}
  - PhysicalPortEndpoint{hostname='metal-wh-10', aisle='A', rack=2, shelf_u=28, tray_id=2, port_type=TRACE, port_id=1} <-> PhysicalPortEndpoint{hostname='metal-wh-10', aisle='A', rack=2, shelf_u=28, tray_id=2, port_type=TRACE, port_id=2}
  - PhysicalPortEndpoint{hostname='metal-wh-10', aisle='A', rack=2, shelf_u=28, tray_id=2, port_type=QSFP_DD, port_id=1} <-> PhysicalPortEndpoint{hostname='metal-wh-11', aisle='A', rack=2, shelf_u=22, tray_id=2, port_type=QSFP_DD, port_id=1}
```

The logs above shows missing connections in a three host cluster (metal-wh-09, metal-wh-10, metal-wh-11). These connections have been specified in the Factory System Descriptor (FSD) but are not visible in the Global System Descriptor (GSD: Discovered State).

For most use cases, the user would be interested in the missing ports between Trays, since these correspond to either broken physical links or broken/disconnected cables.

Missing connections are physically specified in the following hierarchy:

```
Host (Hostname + Physical Location) -> Tray -> ASIC Location (Within the Tray) -> Port ID (Within the ASIC. This includes the cable type expected to be seen at this port).
```

To visualize the discovered connectivity, the user can use the `--print-connectivity` argument. This will print the connectivity between all ASICs and Compute Nodes in the cluster (grouped by hostname and cable type). Example output (for two connected compute nodes):


```
============================== HOST-LOCAL CONNECTIONS ===============================

  =============================== Hostname: metal-wh-09 ===============================

             ---------------------- Port Type: QSFP_DD ----------------------

 [metal-wh-09] Unique ID: 26190e0a4 Tray: 1, ASIC Location: 0, Ethernet Channel: 7
        Connected to [metal-wh-09] Unique ID: 26190e0cb Tray: 4, ASIC Location: 0, Ethernet Channel: 7

 [metal-wh-09] Unique ID: 26190e0a4 Tray: 1, ASIC Location: 0, Ethernet Channel: 6
        Connected to [metal-wh-09] Unique ID: 26190e0cb Tray: 4, ASIC Location: 0, Ethernet Channel: 6

 [metal-wh-09] Unique ID: 26190e0cb Tray: 4, ASIC Location: 0, Ethernet Channel: 7
        Connected to [metal-wh-09] Unique ID: 26190e0a4 Tray: 1, ASIC Location: 0, Ethernet Channel: 7

 [metal-wh-09] Unique ID: 26190e0cb Tray: 4, ASIC Location: 0, Ethernet Channel: 6
        Connected to [metal-wh-09] Unique ID: 26190e0a4 Tray: 1, ASIC Location: 0, Ethernet Channel: 6


  =============================== Hostname: metal-wh-10 ===============================

             ---------------------- Port Type: QSFP_DD ----------------------

 [metal-wh-10] Unique ID: 26190e008 Tray: 1, ASIC Location: 0, Ethernet Channel: 7
        Connected to [metal-wh-10] Unique ID: 26190e0d1 Tray: 4, ASIC Location: 0, Ethernet Channel: 7

 [metal-wh-10] Unique ID: 26190e008 Tray: 1, ASIC Location: 0, Ethernet Channel: 6
        Connected to [metal-wh-10] Unique ID: 26190e0d1 Tray: 4, ASIC Location: 0, Ethernet Channel: 6

 [metal-wh-10] Unique ID: 26190e0d1 Tray: 4, ASIC Location: 0, Ethernet Channel: 7
        Connected to [metal-wh-10] Unique ID: 26190e008 Tray: 1, ASIC Location: 0, Ethernet Channel: 7

 [metal-wh-10] Unique ID: 26190e0d1 Tray: 4, ASIC Location: 0, Ethernet Channel: 6
        Connected to [metal-wh-10] Unique ID: 26190e008 Tray: 1, ASIC Location: 0, Ethernet Channel: 6

 ============================== CROSS-HOST CONNECTIONS ===============================

  =============================== Hostname: metal-wh-09 ===============================

             ---------------------- Port Type: QSFP_DD ----------------------

 [metal-wh-09] Unique ID: 26190e003 Tray: 3, ASIC Location: 0, Ethernet Channel: 7
        Connected to [metal-wh-10] Unique ID: 26190e06f Tray: 3, ASIC Location: 0, Ethernet Channel: 7

 [metal-wh-09] Unique ID: 26190e003 Tray: 3, ASIC Location: 0, Ethernet Channel: 6
        Connected to [metal-wh-10] Unique ID: 26190e06f Tray: 3, ASIC Location: 0, Ethernet Channel: 6

  =============================== Hostname: metal-wh-10 ===============================

             ---------------------- Port Type: QSFP_DD ----------------------

 [metal-wh-10] Unique ID: 26190e06f Tray: 3, ASIC Location: 0, Ethernet Channel: 7
        Connected to [metal-wh-09] Unique ID: 26190e003 Tray: 3, ASIC Location: 0, Ethernet Channel: 7

 [metal-wh-10] Unique ID: 26190e06f Tray: 3, ASIC Location: 0, Ethernet Channel: 6
        Connected to [metal-wh-09] Unique ID: 26190e003 Tray: 3, ASIC Location: 0, Ethernet Channel: 6

```

## SuperPod and Multi-Mesh Fabric Testing

SuperPod testing goes beyond single-pod validation: it exercises the fabric across multiple pods (meshes) and requires matching Mesh Graph Descriptors, rank bindings, and MPI placement to your physical deployment.

### Mainlined Artifacts

The following artifacts are provided for minimal multi-pod (SuperPod) fabric testing:

- **Fabric test config (2D torus, multi-mesh):**
  `tests/tt_metal/tt_fabric/test_infra/test_yamls/test_bh_glx_2d_torus_multi_mesh.yaml`
  Defines fabric tests (e.g. RandomPairingMesh, AllToAllMesh, and 2D Torus XY variants) for Mesh and Torus topologies.

- **Minimal 4-mesh (e.g. 4× SuperPod, each pod 32×4) Mesh Graph Descriptor:**
  `tt_metal/fabric/mesh_graph_descriptors/bh_galaxy_sp4_torus_xy_graph_descriptor.textproto`
  Describes four meshes (each 32×4, 4 hosts per mesh) with full 2D torus-style connectivity between meshes (SP4 = Super-Pod 4).

### Building Your Mesh Graph Descriptor

Your Mesh Graph Descriptor must match your physical SuperPod layout:

- **Number of meshes** — One graph instance per pod (or per logical mesh).
- **Shape of each mesh** — e.g. 32×4 (device dims) and host topology (e.g. 4×1) must match how many hosts and devices you have per pod.
- **Connectivity** — Inter-pod links (and optional torus wrap) must reflect how pods are wired (e.g. XY torus between pods).

Descriptor files live under `tt_metal/fabric/mesh_graph_descriptors/`. Use the mainlined `bh_galaxy_sp4_torus_xy_graph_descriptor.textproto` as a reference; adapt or add descriptors for different pod counts and shapes. See the [Cabling Generator README](../README.md) and fabric docs for generating or customizing descriptors from your deployment.

### Rank Files and Rank Binding Files

Fabric tests use rank bindings to map MPI ranks to [mesh_id, mesh_host_rank]. These parameters specify where a Galaxy Node "lives" in the graph, and correspond to the Mesh Graph Descriptor.

When building rank bindings manually, you effectively stamp out the config for a single pod multiple times.

**Auto allocation (recommended for many deployments):** With **`tt-run --mesh-graph-descriptor <mgd> --hosts <comma-separated-hosts>`**, Phase 1 runs `generate_rank_bindings` (or uses a cache hit under `generated/ttrun/<cache_id>/`) and writes **`rank_bindings.yaml`**, **`rankfile`**, and **`hostfile`** there. You do not need to author a rankfile by hand unless you switch to **legacy** mode or edit the generated files. Host order for MPI ranks follows **lexicographic sort** of the host multiset (see [README_ttrun.md](../../../ttnn/ttnn/distributed/README_ttrun.md)). If cached bindings are stale after a cluster change, use **`--force-rediscovery`**.

**Legacy / hand-crafted files:**

- **Rank bindings file** — YAML listing each rank’s `mesh_id`, `mesh_host_rank`, and optional `env_overrides`; plus top-level `mesh_graph_desc_path` pointing at your Mesh Graph Descriptor.
- **Rankfile** — OpenMPI rankfile that maps each rank to a (hostname, slot). Create one per deployment (do not commit; deployment-specific). **How to create one:** one line per MPI rank in order (rank 0, 1, 2, …), form `rank <N>=<hostname> slot=0`. Line count must equal the number of ranks in your rank bindings; hostnames and order must match your `--host` list. Example:

  ```
  rank 0=myhost-01 slot=0
  rank 1=myhost-02 slot=0
  rank 2=myhost-03 slot=0
  rank 3=myhost-04 slot=0
  ```

**Rank bindings** for 4 meshes × 4 hosts (16 ranks): see `tests/tt_metal/distributed/config/bh_galaxy_sp4_rank_bindings.yaml` for the full file. Excerpt:

```yaml
rank_bindings:
  - rank: 0
    mesh_id: 0
    mesh_host_rank: 0
  - rank: 1
    mesh_id: 0
    mesh_host_rank: 1
  # ... one entry per rank (16 for 4 meshes × 4 hosts)
mesh_graph_desc_path: "tt_metal/fabric/mesh_graph_descriptors/bh_galaxy_sp4_torus_xy_graph_descriptor.textproto"
```

### Examples

This section walks through how rank bindings and the Mesh Graph Descriptor are built for Dual Pod (SP2) and Quad Pod (SP4) configurations, how to assign hostnames to MPI ranks from your physical topology, and a visual example for SP2.

#### Building rank bindings and Mesh Graph Descriptor for SP2 and SP4

- **SP2 (Dual Pod)** — Two meshes (pods). The Mesh Graph Descriptor defines two mesh instances and the links between them (e.g. a single connection or torus XY). Rank bindings repeat the per-pod pattern twice: one block of entries for mesh_id 0 (ranks 0 … N−1, where N = hosts per mesh) and one for mesh_id 1 (ranks N … 2N−1). Each entry sets `mesh_id`, `mesh_host_rank`, and the file includes `mesh_graph_desc_path` to your two-mesh descriptor.

- **SP4 (Quad Pod)** — Four meshes (pods). Same idea at larger scale: the mainlined `bh_galaxy_sp4_torus_xy_graph_descriptor.textproto` defines four mesh instances with 2D torus connectivity. The mainlined `bh_galaxy_sp4_rank_bindings.yaml` stamps out the config for one pod four times — 4 meshes × 4 hosts = 16 ranks, with `mesh_id` 0..3 and `mesh_host_rank` 0..3 in each mesh. The descriptor path in that file points at the SP4 MGD.

In both cases, the MGD must match your real pod count, mesh shape (device and host topology), and inter-pod wiring; rank bindings must have one entry per MPI rank and the same `mesh_graph_desc_path`.


#### Assigning hostnames to MPI ranks

MPI ranks must align with the rank bindings. Each rank's (mesh_id, mesh_host_rank) identifies where that host sits in the graph. Typically: rank = mesh_id × hosts_per_mesh + mesh_host_rank.

The rankfile maps hostnames to ranks (line 1 = rank 0, line 2 = rank 1, etc.). Map each physical host to its (mesh_id, mesh_host_rank) from your deployment, then list hostnames in rank order.

#### Visualization: SP2 with MPI rank, mesh_id, and mesh_host_rank

Below is a sketch of a Dual Pod (SP2) system with 2 meshes and 4 hosts per mesh (8 ranks). Each box is a host; the label shows (mesh_id, mesh_host_rank) and the MPI rank.

```
    Mesh 0 (mesh_id=0)              Mesh 1 (mesh_id=1)
    ┌─────────┬─────────┐            ┌─────────┬─────────┐
    │ (0,0)   │ (0,1)   │            │ (1,0)   │ (1,1)   │
    │ rank 0  │ rank 1  │  ═══════►  │ rank 4  │ rank 5  │
    ├─────────┼─────────┤   link     ├─────────┼─────────┤
    │ (0,2)   │ (0,3)   │            │ (1,2)   │ (1,3)   │
    │ rank 2  │ rank 3  │            │ rank 6  │ rank 7  │
    └─────────┴─────────┘            └─────────┴─────────┘
```

In this example: rank 0 → (0,0), rank 1 → (0,1), rank 4 → (1,0), etc. The rankfile lists hostnames in this rank order. For SP4, the same pattern extends to 4 meshes and 16 ranks.

### Running Fabric Tests with tt-run

The test binary is `./build/test/tt_metal/tt_fabric/test_infra/test_tt_fabric`. Pass the fabric test config with **`--test_config`**.

**Preferred — auto allocation:** Provide the **Mesh Graph Descriptor** and **`--hosts`**; `tt-run` runs Phase 1 (or uses `generated/ttrun/…` cache), then launches with the generated rankfile and host binding. Set **`--tcp-interface`** to your MPI NIC (equivalent to wiring `btl_tcp_if_include`); `tt-run` also applies its usual multihost defaults, **`--bind-to none`**, and **`--tag-output`** unless you pass **`--bare`**.

```bash
tt-run \
  --mesh-graph-descriptor tt_metal/fabric/mesh_graph_descriptors/bh_galaxy_sp4_torus_xy_graph_descriptor.textproto \
  --hosts <host0>,<host1>,... \
  --tcp-interface <nic> \
  ./build/test/tt_metal/tt_fabric/test_infra/test_tt_fabric \
  --test_config tests/tt_metal/tt_fabric/test_infra/test_yamls/test_bh_glx_2d_torus_multi_mesh.yaml
```

Fix the MGD path if your file lives under a different name; the mainlined SP4 descriptor is `tt_metal/fabric/mesh_graph_descriptors/bh_galaxy_sp4_torus_xy_graph_descriptor.textproto`.

**Legacy mode — explicit rank binding:** Use a checked-in or hand-written **`--rank-binding`** and pass **`--map-by rankfile:file=…`** via **`--mpi-args`** together with **`--host`** and TCP MCA options if you are not relying on `tt-run`’s defaults:

```bash
tt-run \
  --rank-binding tests/tt_metal/distributed/config/bh_galaxy_sp4_rank_bindings.yaml \
  --mpi-args "--host <host0>,<host1>,... --map-by rankfile:file=<your_rankfile> --mca btl self,tcp --mca btl_tcp_if_include <nic> --bind-to none --tag-output" \
  ./build/test/tt_metal/tt_fabric/test_infra/test_tt_fabric \
  --test_config tests/tt_metal/tt_fabric/test_infra/test_yamls/test_bh_glx_2d_torus_multi_mesh.yaml
```

After a successful **auto allocation** run, `tt-run` logs a **Phase 2–only** command using paths under `generated/ttrun/<cache_id>/` so you can re-run without Phase 1 when the cache still matches.

For mock / single-machine 16-rank runs, use **`--mock-cluster-rank-binding`** with auto allocation (no `--hosts`); see [README_ttrun.md](../../../ttnn/ttnn/distributed/README_ttrun.md) and [tt-cluster-descriptors/README.md](../../../tt_metal/third_party/tt-cluster-descriptors/README.md).

For rankfiles and generating cluster descriptors from multiple hosts, see [README_generate_cluster_descriptors.md](../../../scripts/scaleout/README_generate_cluster_descriptors.md).

### Validating the setup (without a SuperPod)

You can sanity-check the mainlined artifacts before running on real hardware. All commands below assume you run from the **repository root** (paths are relative to repo root).

1. **Build the test binary** (from repo root): `./build_metal.sh --build-tests` builds all tests; the fabric test binary is at `./build/test/tt_metal/tt_fabric/test_infra/test_tt_fabric`.

2. **Validate the fabric test config YAML** (parses and has expected structure):
   ```bash
   python3 -c "
   import yaml
   with open('tests/tt_metal/tt_fabric/test_infra/test_yamls/test_bh_glx_2d_torus_multi_mesh.yaml') as f:
       d = yaml.safe_load(f)
   assert 'Tests' in d and len(d['Tests']) >= 1
   print('YAML OK:', len(d['Tests']), 'test(s)')
   "
   ```

3. **Validate the mesh graph descriptor** (parses and loads):
   ```bash
   ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MeshGraphDescriptorTests.ParsesBhGalaxySp4TorusXY"
   ```
   Run from repo root so the descriptor path resolves.

4. **Validate the rank bindings YAML** (optional):
   ```bash
   python3 -c "
   import yaml
   with open('tests/tt_metal/distributed/config/bh_galaxy_sp4_rank_bindings.yaml') as f:
       d = yaml.safe_load(f)
   assert 'rank_bindings' in d and 'mesh_graph_desc_path' in d
   print('Rank bindings OK:', len(d['rank_bindings']), 'ranks')
   "
   ```

**Full end-to-end** validation requires either a 16-host SuperPod (run the **auto allocation** `tt-run` example above) or a mock cluster: use **`tt-run --mesh-graph-descriptor … --mock-cluster-rank-binding <mapping>`** so Phase 1 generates rank bindings and the rankfile (add **`--mpi-args "--allow-run-as-root"`** if your OpenMPI setup requires it), or use **legacy** mode with an explicit `--rank-binding` and rankfile. See [tt-cluster-descriptors/README.md](../../../tt_metal/third_party/tt-cluster-descriptors/README.md).

## Directed Link Retrains (Wormhole Only)

The validation tool supports directed link recovery on Wormhole based clusters. If a missing connection is detected, the tool will attempt to recover the link by retraining the affected links.

Validation will then be performed again, with the tool trying to recover any leftover missing connections. This process will be repeated up to 5 times, after which the tool will fail if links are still missing.

This functionality is fairly limited in scope and can only be used to recover flaky links. Broken physical links or cables will not be recovered by this mechanism.

The user will be notified of all retrains attempted and the final state of the cluster post recovery.
