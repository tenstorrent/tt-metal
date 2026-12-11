# Teardown sanity — structure and groupings

A dedicated test suite for the distributed-teardown plan (tt-metal #56902, tt-blaze `tools/teardown_probe`). It
is **not a fabric test**: it does not exercise the fabric or a device. It asks one question — *after a single
failure, does a distributed tt-metal / tt-run job tear down correctly?* — and answers it one fault at a time:
one fault, one assertion per row.

A row that passes today is a **gate**: the behavior already holds and the row guards it. A row for a known gap is a
**strict xfail** naming what fixes it (most: the rank side, #64546): the lane stays green, and the row turns red
(XPASS) the day the fix makes it pass, so the marker is dropped in that PR.

## How a job stops

Every way a job ends, and what tt-run and each rank do. tt-run starts each rank inside `tt-run-rank`
(`tools/scaleout/src/tt_run_rank.cpp`). A stop is SIGTERM to every rank on every host through PRRTE job control
(PMIx), sent by tt-run itself (`tt-run-guard --uri … --signal N`), by a wrapper when a workload requests job-wide STOP or cannot receive a peer notification; never the launcher's own
kill path (SIGTERM, SIGKILL 250 ms later). The MPI rows here check that the stop reaches the ranks (`caught signal 15`
from every rank). The TTNN tests open a mesh on each rank and check that native close returns on both
healthy exit and cooperative STOP. The wrapper retains the first failing rank’s exit code and gives the
other ranks their stop grace to finish. See the [rank shutdown policy](../../../../../tt_metal/distributed/multihost/README.md).

| ending | what happens | tt-run returns | rows |
|---|---|---|---|
| Ctrl-C / SIGTERM at tt-run | SIGTERM to every rank through job control; every rank detects it | 130 / 143 | `test_ttrun_stop[ctrl_c, sigterm]`, `test_teardown_sanity.py::test_ctrl_c_in_deadlock`, `test_sigterm_at_ttrun` |
| neither `tt-run-rank` nor `tt-run-guard` (not in the build tree, not on PATH) | a warning at the start; the job runs unwrapped and unguarded, a stop is forced through the launcher with the device warning, and SIGUSR1/2, SIGALRM, SIGTSTP and SIGCONT still reach the ranks through prterun (SIGQUIT and SIGWINCH cannot). (Built, `tt-run-rank` takes PMIx from the ULFM install, else the Open MPI tt-metal finds, else the distribution's libpmix; with none it still wraps and guards, and stops are forced the same way.) | 130 | `test_ttrun_stop[ctrl_c_no_helper]`, `test_ttrun.py::test_run_launcher_passes_signals_through_the_launcher_without_a_signal_tool` |
| a rank killed, aborting or exiting non-zero | its wrapper notifies peers; a survivor without a notification handler requests STOP. tt-run names the original rank and returns its code | 128 + signal / the code | `test_ttrun_dead_rank`, `test_ttrun_abort_ends` |
| Explicit `DistributedContext::abort(2)` | The wrapped rank requests job-wide STOP. Under bare mpirun, Open MPI aborts the communicator. | 2 | `test_failure_stops_the_job[abort_2]`, `test_explicit_abort_without_rank_wrapper` |
| a rank exits cleanly or is killed with a detached worker still running | its wrapper terminates and reaps the orphan on the rank's host | original rank status (0 or 137) | `test_ttrun.py::TestJobOwnership::test_wrapper_reaps_orphaned_worker` |
| a peer fails while both workloads have workers | the failed rank's wrapper reaps its orphan and the survivor can still use its own worker | 3 from the failed rank | `test_teardown_sanity_mpi.py::test_notify_preserves_surviving_ranks_worker` |
| A wrapped rank dies while two survivors wait in an unbounded barrier | Both catch `PeerExitError`, explicitly revoke and shrink the communicator, and complete a two-rank barrier. | original rank status | C++ and Python `test_peer_exit_notify_survivors_recover` |
| A wrapped rank is killed and the survivor lets `PeerExitError` escape with a mock mesh open | C++ checks the retained mesh was closed by the exit hook. Python checks that native close returned from the owner's finally block. Both check the cluster destructor completed. | 137 from the killed rank | C++ and Python `test_uncaught_peer_exit_closes_mesh` |
| One survivor catches a peer failure and enters shrink while the other lets the exception escape | Rank 2 observes the revoked communicator and requests STOP. Rank 0 leaves recovery before the shutdown deadline. | 137 from rank 1 | `test_uncaught_peer_exit_stops_survivor_in_shrink` |
| Two survivors each let the same peer notification escape | A survivor that lets the exception escape requests job-wide STOP. Each survivor either reports the same peer or processes the other survivor’s STOP. The launcher retains rank 1 as the original failure. | 137 from rank 1 | C++ and Python `test_uncaught_peer_exit_on_both_survivors` |
| a Python rank unwinds after a caught workload error under bare mpirun | the native close on its mock mesh completes before MPI finalization | 0 | `test_teardown_sanity.py::test_bare_mpirun_closes_mesh` |
| the daemon on a host dies (a killed `prted`, a lost node) | each rank's wrapper there sees its daemon gone and stops its rank (SIGTERM, SIGKILL 10 s later); prterun ends the job but exits 0, so tt-run fails it, naming the host | 1 | `multihost_remote_daemon_death` (SC4), `test_ttrun.py::test_rank_wrapper_stops_its_rank_when_its_daemon_dies` |
| the job reaches tt-run's `--job-timeout N` (off by default) | SIGTERM to every rank at N s, as for Ctrl-C | 241 | `test_ttrun_hang_timeout`, `test_teardown_cpp.py::test_job_timeout` |
| `--mpi-args "--timeout N"` | PRRTE's own clock, passed to it unchanged: tt-run warns at the start; at N s PRRTE kills every rank at once, tt-run says the job was forced; with tt-metal ranks both context ranks report entering teardown | 241 | `test_ttrun_mpi_args_timeout_is_prrtes_own`, `test_teardown_cpp.py::test_prte_timeout` |
| Ctrl-C (or SIGTERM) a second time | forces at once: SIGINT to the launcher (prterun runs with SIGTERM blocked), which kills every rank still running (SIGTERM, then SIGKILL 250 ms later), with a warning to run `tt-smi -r` | 128 + the first signal | `test_ttrun.py::test_run_launcher_stops_the_ranks_with_sigterm[second_signal]` |
| ranks still running when the stop grace runs out | forced the same way, with the same warning | 128 + the signal | `test_ttrun.py::test_run_launcher_stops_the_ranks_with_sigterm[grace_expired]` |
| tt-run itself killed (SIGKILL, an abort, a crash) | tt-run cannot act; its guard (`tt-run-guard`, started next to the launcher in a session of its own) sees tt-run gone and stops the job as tt-run would: SIGTERM to every rank, the grace, then the force; with tt-metal ranks, every rank closes its mesh (`test_teardown_sanity.py::test_ttrun_killed_ranks_tear_down`) | (tt-run is gone) | `test_ttrun_killed_stops_the_ranks`, `test_ttrun.py::test_rank_wrapper_guard_stops_the_job_when_tt_run_dies`, `test_teardown_sanity.py::test_ttrun_killed_ranks_tear_down` |
| SIGQUIT, SIGUSR1, SIGUSR2, SIGALRM, SIGWINCH, SIGCONT at tt-run | passed on to every rank unchanged (job control, then each rank's wrapper); the job goes on. A rank with no handler for it dies of it, and its wrapper reports the failure to peers: SIGUSR1, SIGUSR2 and SIGALRM end a Python rank by default, so Slurm's `--signal=USR1@60` warning ends a job whose ranks do not handle SIGUSR1. A burst (a window being resized) goes once, and a stop that arrives meanwhile is acted on first | the job's own | `test_ttrun_passes_signals_on[SIGUSR1, SIGQUIT]`, `test_ttrun.py::test_run_launcher_passes_other_signals_on_to_the_ranks` (every signal) |
| Ctrl-Z (SIGTSTP) at tt-run | passed on to every rank, which pauses; then tt-run pauses itself. `fg` / `bg` resumes tt-run, which passes the SIGCONT on and the ranks resume | the job's own | `test_ttrun_ctrl_z_pauses_and_resumes_the_ranks`, `test_teardown_sanity.py::test_ctrl_z_pauses_and_resumes_the_job` |
| a remote host without the MPI / PMIx install | PRRTE cannot start its daemon there (`prted` fails to load): tt-run ends the job at once, "host HOST cannot take part: its MPI daemon could not start ('...libpmix.so.2...'). No rank ran. Install Open MPI and PMIx on HOST at the same version as the launch host, or fix PATH and LD_LIBRARY_PATH for ssh logins there". Reproduced with a stand-in launch agent (`ssh_agent.sh`, PRRTE's `plm_ssh_agent`) | 127 | `test_remote_host_without_pmix_fails_fast`, `test_remote_host_through_agent_runs` |
| a remote host whose daemon never completes the launch | The guard checks the wrappers' `up` reports against `--launch-timeout` (120 s by default, 0 off). On a timeout it sends a structured report to tt-run, which stops the job and names the missing ranks. `--job-timeout` also bounds the launch | 242 (241 at `--job-timeout`) | `test_remote_daemon_never_completes_the_launch_ends_at_the_launch_clock`, `test_remote_daemon_never_starts_ends_at_the_clock`, `test_ttrun.py::test_run_launcher_startup_guard` |
| both rank programs start, but one stalls inside `MPI_Init_thread` | The guard uses the original `--launch-timeout` deadline while MPI initialization is pending | 242 | `test_teardown_cpp.py::test_launch_timeout_ends_stalled_mpi_init`, `test_ttrun.py::test_run_launcher_startup_guard[shared_budget]` |
| rank binding generation and workload checkpoints | Both ranks report entering and completing MPI initialization in each phase. Each workload wrapper reports application ID 17 as completed, attaches rank and host, and preserves quoted and multiline detail | 0 | `test_teardown_cpp.py::test_application_checkpoint` |
| the checkout, the build or the Python environment is missing on a host | the wrapper's exec of the program fails: its stop line is "cannot run PROGRAM: No such file or directory" with exit 127. The other wrappers receive its failure report. When `tt-run-rank` itself is missing there, prterun's own banner comes instead and tt-run turns it into "host HOST cannot take part: the program could not be started there (EXE: ...) while starting rank N ... Sync the checkout, the build (tt-run-rank) and the Python environment on HOST" | 127 / 183 | `test_program_missing_on_a_host_stops_the_job`, `test_ttrun.py::test_run_launcher_names_a_host_that_cannot_take_part` |
| a host with another Open MPI version | tt-run forwards the launch host's version (`TT_RUN_LAUNCH_MPI`, from `mpirun --version`); every wrapper prints its host's libmpi and PMIx versions (`[rank N] mpi: Open MPI vX, PMIx Y (on HOST)`) and, when they differ, a hard warning naming both; tt-run repeats it once per host. The job goes on: a mixed install is unsupported and may fail or hang later, but it is not stopped | the job's own | `test_host_with_another_open_mpi_warns_and_runs`, `test_remote_host_through_agent_runs` (no warning when they match) |
| SIGHUP at tt-run (its terminal closed, an ssh session dropped) | ignored for tt-run's whole run (before Phase 1, between the phases, at the end too): the job keeps running under tt-run, which logs `SIGHUP received … stop it with kill -INT <pid>`; tmux or screen keep the output too | the job's own | `test_ttrun_hangup_keeps_the_job`, `test_ttrun.py::test_run_launcher_keeps_the_job_on_a_hangup` |
| an uncaught C++ exception in a rank | `std::terminate` reports the original rank failure with exit 1. Other ranks receive a peer notification. The test’s survivor lets it escape, requests STOP and closes its mesh. | 1 | `test_teardown_cpp.py::test_failure_stops_the_job[uncaught_exception]` |
| a Python exception, `sys.exit(n)` or a TT_FATAL raised in Python | the failing rank marks itself failed in the mesh close the exception unwinds through (or in the excepthook, if nothing closes) and goes through teardown. Surviving workloads that let the peer error escape request STOP and clean up. | the rank's code, rank named | `test_teardown_sanity.py` (`test_exit1_stops_the_job`, `test_raise_after_open`, `test_sigint_one_rank`) |
| a receive from a rank that does not exist, uncaught | `MPI_ERR_RANK` is raised at once (an argument error, nothing on the wire); the exception unwinds into the mesh close, which fails the rank; the peer leaves its barrier on `PeerExitError` | 1, rank named | `test_teardown_sanity.py::test_invalid_rank_uncaught_stops_the_job` (caught: `TestRankAPI::test_invalid_rank`) |
| a rank raises while its peer is inside `split` or `create_sub_context` | the two blocking communicator calls (no non-blocking form in MPI) run on a helper thread and are polled like every other wait, so a peer notification can interrupt them | 1, rank named | `test_teardown_sanity.py::test_raise_while_peer_in_split` |
| Two ranks finish normally with open mock meshes | Both workloads return from native mesh close before exiting. | 0 | `test_mesh_close_before_rank_exit[healthy]` |
| Rank 0 receives SIGTERM in a barrier with its mesh open | The wrapper reports rank 0 and both ranks exit. Native close returns on each live rank. | 143 | `test_mesh_close_before_rank_exit[sigterm]` |
| a rank hung in a collective, then Ctrl-C | its polled wait leaves on the SIGTERM; it tears down like the others | 130 | `test_teardown_sanity.py::test_ctrl_c_in_deadlock` |
| a rank that does not react to the SIGTERM (a device wait) | the others tear down; tt-run forces on a second Ctrl-C or after the stop grace, with the `tt-smi -r` warning | 130 | `test_teardown_sanity.py::test_stuck_rank_is_forced[*]` |
| a tt-metal rank SIGKILLed or segfaulting | its wrapper notifies the survivors and stays up while they recover or tear down | 128 + signal, rank named | `test_teardown_cpp.py::test_death_stops_the_job` |
| clean, one rank exits 0 while another still works | nothing: an exit 0 starts no stop; the job waits for the others | 0 | `test_teardown_sanity.py::test_clean_exit_waits_for_a_slow_rank` |
| a process still exiting after the launcher returned | waited for up to the grace after a clean finish (not at all after a stop: it already had the grace), then SIGTERM, then SIGKILL 10 s later; a zombie counts as ended. Only a stop (Ctrl-C, SIGTERM) ends the wait early: any other signal at tt-run meanwhile is passed on to it (Ctrl-Z pauses it with SIGSTOP, its process group being orphaned) and the wait goes on | 0 if it exits in time | `test_ttrun.py` (`TestJobOwnership`) |
| clean | normal finalize | 0 | `test_ttrun_clean` |

tt-run resolves `--stop-grace` (environment fallback `TT_RUN_STOP_GRACE_S`, default 120 s) and passes the guard and rank wrappers their shutdown intervals via `--stop-grace`.
A stop logs a warning with the grace; ranks still running when it runs out are forced through the launcher, with a
warning to run `tt-smi -r`. Every other bound is fixed: a process tt-run signals to end it (the launcher on a force, with
SIGINT; a leftover or a launcher still up after a rank's `MPI_Abort`, with SIGTERM) is SIGKILLed 10 s later. The constants are at the top of
tt-run's `ttrun.py`. The wrappers hold the ranks' exits for at most the grace + 10 s, so tt-run's force comes first.

Under Slurm, `scancel` and a time limit send SIGTERM to the job step's process group, which is tt-run's: tt-run stops
the job as for a SIGTERM at tt-run. Measured with a real `scancel` of an sbatch job and of an `srun` step on
bh-glx-120-a07u02: every rank got the SIGTERM, took its time to close and exited, and tt-run returned 143. Slurm
SIGKILLs what is left after its `KillWait` (30 s there), so under Slurm the stop grace is at most `KillWait`. tt-run
starts prterun with SIGTERM blocked (and forces it with SIGINT), so a SIGTERM delivered to every process at once (a
Slurm that signals the whole cgroup, `pkill -TERM -u`, a container stop) does not start prterun's kill path either
(`test_ttrun_sigterm_to_every_process_stops_gracefully`; without the block every rank is SIGKILLed during its exit).

tt-run passes `--mca mpi_ft_enable 1` with the wrapper: without it Open MPI aborts a rank whose peer's TCP socket
closes before the stop reaches it. A raw MPI program (no tt-metal context) that exits non-zero while still inside
`MPI_Finalize` cannot be seen by the wrapper (`test_ttrun_error_exit_fails_fast_not_hang`, a strict xfail).

---

## Part 1 — tt-run, the launcher (PR #65121, base)

*Does tt-run address each MPI/launcher failure, and does the MPI install meet what tt-run needs?* The fault rows
launch the raw C++ probe (`sanity_mpi_probe.cpp`) **through tt-run** (no heavy Python import, seconds per row) and assert
tt-run ends the job correctly: the right exit code, every rank gone, nothing left in `/dev/shm`. The multi-host
group (D) runs the same probe across hosts on the production `mpirun` line. The install group (E) queries the
OpenMPI / PRRTE build directly. The rank-wrapper rows run tt-run-rank under tt-run and under a plain mpirun (every
ending, the exit order, the stop grace, the peer-exit modes). Three-rank launches reuse the existing `bh_galaxy_1x1_chain_rank_bindings.yaml` configuration.

### Group A — fault classes
How tt-run ends the job for each class of single-rank failure, each launched through tt-run.
| test | what tt-run must do |
|---|---|
| `test_ttrun_clean` | a healthy job finishes: exit 0, every rank gone, nothing in `/dev/shm` |
| `test_ttrun_dead_rank` | a rank killed by a signal → the wrapper notifies the survivors and a missing handler triggers STOP and tt-run returns the rank's 137, naming it |
| `test_ttrun_abort_ends` | a rank that aborts (SIGABRT) → the job ends fast, with no stall for a core dump, and every survivor is torn down |
| `test_ttrun_hang_timeout` | a rank that spins forever → tt-run's opt-in `--job-timeout` stops the job gracefully with exit 241, nothing left (PRRTE's own `--mpi-args "--timeout"` is `test_ttrun_mpi_args_timeout_is_prrtes_own`) |
| `test_ttrun_stop[ctrl_c, sigterm]` | Ctrl-C / SIGTERM at tt-run: every rank gets SIGTERM through PRRTE job control and exits; 128 + the signal |
| `test_ttrun_stop[ctrl_c_no_helper]` | with neither launcher binary (a source tree without `build/`, none on PATH) tt-run warns, forces through the launcher and says the devices may need a reset |
| `test_phase1_stop`, `test_phase1_dead_rank`, `test_phase1_job_timeout` | the same while Phase 1 (new mode, `generate_rank_bindings`) runs: its ranks run in `tt-run-rank` like Phase 2's, `--job-timeout` covers both phases, and tt-run returns Phase 1's code (130, the rank's 137, 241) |

### Group B — the mpirun transport/config line
tt-run launches every job with a fixed line: the point-to-point layer `pml ob1` over the TCP byte transport
(`--mca btl self,tcp`), with TCP pinned to a chosen NIC (`--mca btl_tcp_if_include <nic>`). These rows change **one
variable** of that line (through `--mpi-args`) and check that tt-run still ends the job with a predictable shape —
never a hang, never a leak — whatever the transport config does.
| test | what it changes | expected result |
|---|---|---|
| `test_ttrun_bad_interface` | a TCP interface that does not exist | the job fails fast with a non-zero code — it does not hang trying to connect |
| `test_scripts_tcp_only` | static check, no job launched | every multihost script in the repo carries `--mca btl self,tcp` |

### Group C — tt-run unit tests
`test_ttrun.py` (the whole file runs in this group): the launcher logic in isolation — the clock is
off by default, a user `--timeout` in `--mpi-args` is passed through, the timeout exit code is preserved, signals
are passed on (also to a leftover during the wait after the launcher), a leftover still running after the grace makes
the job fail (one that exits within it does not), and the pre-launch stale-segment sweep removes an unmapped
`/dev/shm` segment while keeping a mapped one.

### Group D — tt-run and MPI launcher teardown

The `teardown-sanity-mpi` group runs a C++ MPI probe through tt-run. Each case also checks for surviving probe processes on every selected host.

| Case | Behavior checked |
|---|---|
| Clean finish | All ranks finish and tt-run returns 0. |
| Rank receives SIGKILL | The last rank dies and tt-run returns 137. |
| Hung rank | The 30-second job deadline stops the job with exit 241. |
| Remote daemon dies | The injector finds and kills this job’s worker `prted`. The job fails before the harness deadline. Requires two hosts. |
| Ctrl-C at tt-run | Every workload rank catches SIGTERM and tt-run returns 130. |
| Ctrl-C during Phase 1 | Every discovery rank catches SIGTERM and tt-run returns 130. Discovery starts one rank per host. |

### Group E — MPI install & configuration requirements
Gates that check the OpenMPI / PRRTE install itself (no job fault injected), so a host with the wrong MPI on
`PATH`, or a build missing something tt-run's launch line relies on, is caught before any teardown row runs.
Honours `TT_SANITY_MPI_PREFIX`, so a second install can be checked with the same rows.
| test | what it requires of the install |
|---|---|
| `test_mpi_build_is_open_mpi_5_plus` | the `mpirun` tt-run would use is Open MPI 5.x / PRRTE |
| `test_required_mca_components_available` | `ompi_info` lists btl `self`, btl `tcp`, and pml `ob1` |
| `test_production_transport_line_runs_clean` | a trivial job under `pml ob1` + `--mca btl self,tcp` actually runs |
| ULFM launch in `run_fabric_cpu_only_unit_tests.sh --group teardown-sanity-mpi` | `mpirun-ulfm` is installed and a `--with-ft ulfm` job runs |

---

## Part 2 — tt-metal, the rank side, in two levels

A peer's death is delivered two ways and the rows cover both: through the dead rank's wrapper (a peer notification followed by STOP if uncaught,
`test_peer_dead_ulfm_requests_stop`), and, when the wrapper died with the rank (a lost
node, `test_peer_dead_with_its_wrapper_is_named_by_the_survivor`), through ULFM alone: the survivor's wait gets
`MPI_ERR_PROC_FAILED`, waits 2 s for a signal that never comes, then fails naming the dead world ranks.

| Suite | Behavior it owns | Rank program |
|---|---|---|
| `test_teardown_cpp.py` | MPI initialization, signals during native waits, per-call deadlines, failure reporting, peer exit and communicator recovery | `teardown_rank_probe` |
| `test_teardown_cpp.py` | Failure during mesh open, descriptor and fabric conflicts, shutdown with a mesh open, fatal signals and core dumps | `teardown_rank_probe --mesh` |
| `test_teardown_sanity.py` | Python API calls, `PeerExitError` recovery, interpreter cleanup, and exceptions that unwind through mesh close (`SystemExit`, `KeyboardInterrupt`, `RuntimeError`) | Direct Python calls for API checks. For coordinated fault tests, tt-run executes the same file as the rank program, with `--mesh` for mesh cases. |

The two positive C++ wait cases run directly in `distributed_mpi_cleanup_tests`. Python API cases run as ordinary pytest tests on each rank in a fresh MPI job. With `BUILD_TESTS` enabled, build both `distributed_mpi_cleanup_tests` and `teardown_rank_probe`. The probe accepts `--mesh` for native fault cases that open a device. The parent pytest process checks the launcher exit code, the surviving ranks and process cleanup using `sanity_common.py`.

### Group G — raw-MPI expectation gate
`test_mpi_delivers_proc_failed_ulfm` (in `test_teardown_sanity_mpi.py`): under ULFM a dead rank is delivered to the
survivors as a process failure, which the rank side's polled waits rely on.

### Group H — DistributedContext teardown with a mock mesh

The `teardown-sanity-ttmetal` group launches two ranks through tt-run. Eight cases run the native mesh executable. The two Python cases exercise `sys.exit(1)` and exception unwinding after mesh open. Each case checks the launcher exit code and looks for surviving probe processes on the selected hosts.

| Case | Behavior checked |
|---|---|
| Clean finish | The launcher reports a clean exit with code 0. |
| Ctrl-C or SIGTERM at tt-run | Both blocked ranks enter teardown. The launcher reports a stopped job and returns 130 or 143. |
| SIGTERM to rank 1 | Both ranks enter teardown. Rank 1’s wrapper reports exit 143 on its host. |
| Python exit or exception on rank 1 | Both ranks enter teardown. Rank 1’s wrapper reports `SystemExit: 1` or `RuntimeError` and tt-run returns 1. |
| SIGKILL or SIGSEGV on rank 1 | Rank 0 enters teardown. Rank 1’s wrapper identifies the signal and tt-run returns 137 or 139. |
| Second Ctrl-C with an unresponsive rank | Rank 0 enters teardown. The launcher reports forced shutdown on the second interrupt and returns 130. |
| Rank 1 skips all-gather | Rank 0 reports that the call exceeded its 15-second deadline. Both ranks enter teardown and tt-run returns 1. |

### Healthy mesh shutdown and graceful STOP

The paired Python test runs the same two-rank mock mesh with and without SIGTERM. Each rank prints
`native_mesh_close_returned` only after `ttnn.close_mesh_device(mesh)` returns. On STOP, rank 0 is in a
barrier while rank 1 delays joining. Signal delivery, rank attribution, exit code and leftover-process
checks accompany the close assertion. The native C++ test also interrupts two ranks waiting in different
barriers. It checks that each mesh owner finishes closing before the process exits. The peer-death cases
require the surviving rank to close even when its peer can never join the close barrier.
Two Ctrl-C cases check that both mesh owners finish closing and the job returns 130. One signals
the launcher of a C++ job. The other signals a Python rank, checks its wrapper reports the original
`KeyboardInterrupt`, and checks that both cluster destructors finish after mesh close. The Python test observes the explicit
native close. The C++ audit below also checks the return from `~MeshDevice()` on scope exit.

The optional [GDB audit](audit_mesh_close.gdb) checks **function returns** in a C++ workload.
It needs a symbol-bearing build and permission to debug a child process. From the repository root, run

```bash
tt-run --rank-binding tests/tt_metal/distributed/config/dual_bh_galaxy_rank_binding.yaml \
  --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/blackhole/dual_glx_2.5d_torus/dual_glx_2.5d_torus_cluster_desc_mapping.yaml \
  --mpi-args '--oversubscribe --mca mpi_ft_enable 1' \
  gdb -nx -q -batch --return-child-result \
  -x tests/tt_metal/distributed/multiprocess/teardown_sanity/audit_mesh_close.gdb \
  --args build/test/tt_metal/distributed/teardown_rank_probe --mesh
```

| Healthy owner | What completed on both mock ranks |
|---|---|
| Mesh and devices | `MeshDeviceImpl::close_impl`, the mesh destructor, `DeviceManager::close_devices`, and local device close. |
| Metal runtime | Dispatch-state teardown, `MetalContext::teardown`, and the device-manager and MetalContext destructors. |
| Environment and control plane | System mesh, control plane, cluster, MetalEnv and MetalEnvImpl teardown. The local build also returned from HAL, runtime-options and build-environment destructors. |
| MPI | `MPI_Finalize` returned after a healthy launch. A rank shutting down after peer loss cannot assume all peers will join this operation. |

Mock firmware initializers can return via a mock-specific early exit. Hardware router shutdown needs a fabric-enabled
device test. The default mock run did not observe a `FabricContext` destructor.

To audit an interrupted C++ rank, use the same command with `PROBE_COLL=disjoint_barriers` exported
and send SIGTERM to the workload PID printed in its `coll_barrier_enter` marker. The audit requires
the same local destructor returns as on healthy exit and checks that the stopped process skips
`MPI_Finalize`. See the [rank shutdown policy](../../../../../tt_metal/distributed/multihost/README.md).

## Running it

Run the single-host CPU teardown suites from a built checkout with the tt-metal Python environment and Open MPI:

```bash
python -m pytest tests/tt_metal/distributed/multiprocess/teardown_sanity tests/ttnn/distributed/teardown_sanity -p no:benchmark
```

The native directory groups launcher and raw MPI cases in `test_teardown_sanity_mpi.py`, and Metal context and mock mesh cases in `test_teardown_cpp.py`. Both modules and the TTNN suite use `sanity_common.py` to launch ranks, inject faults, and check process cleanup.

For the multi-host cases, use the existing shell runner:

```bash
./tests/scripts/multihost/run_teardown_multihost_tests.sh --hosts host1,host2
```

Omit `--hosts` to run the shell cases locally. Select a group with `--group teardown-sanity-mpi` or `--group teardown-sanity-ttmetal`. The launcher group uses every listed host. The context group uses the first two and requires the `tt-cluster-descriptors` submodule. The runner uses SSH by default and supports `TEARDOWN_REMOTE=srun` inside a Slurm allocation.

In CI the single-host groups run as `teardown-sanity-mpi` (Part 1) and `teardown-sanity-ttmetal` (Part 2); each is
its own matrix entry, so they are reported as teardown, not folded into the fabric suite. Both multi-host groups (D,
H) run on the SC4 lane; `TEARDOWN_REMOTE=srun` runs it inside a
Slurm allocation. Deadlines: `TT_SANITY_DEADLINE` (a row that must end) and
`TT_SANITY_DEADLINE_HANG` (a row that hangs today); the tt-metal rows count theirs from when both ranks have imported
their Python modules, within `TT_SANITY_STARTUP_S` (600 s by default). `TT_SANITY_MPI_PREFIX=/opt/openmpi-<version>` reruns the MPI
rows, install group E included, against another install.

### SC4 teardown on a single TM Fabric CPU runner

TM Fabric runs the SC4 teardown driver on two containers attached to a private Docker bridge. Each container has its own hostname, IP address, PID namespace, SSH server, and `/tmp`. From the first container, CI uses the same command and assertions as the physical SC4 lane:

```bash
tests/scripts/multihost/run_teardown_multihost_tests.sh --hosts node-a,node-b
```

The six launcher cases cover healthy completion, remote rank death, a hung rank reaching the job deadline, loss of the remote PRRTE daemon, and Ctrl-C in each of the two launch phases. The driver checks the surviving processes on each host. Both containers share the runner’s Linux kernel and physical NIC. The physical SC4 lane covers the inter-machine network and hardware.

The distributed PR also runs the ten `teardown-sanity-ttmetal` cases with a mock mesh, using this build’s native probe, shared libraries, TTNN wheel, firmware and mock cluster descriptors on both nodes. These cases check healthy cleanup, launcher and rank signals, Python failures, fatal signals, forced shutdown, and the operation deadline.

### Per-rank MPI containers

Run the Docker group on a Linux host with Docker Engine and `mpirun-ulfm`. Use an image built for the tested commit with a compatible Open MPI/PMIx installation and native test binaries. Select an active host interface for TCP. The normal SC4 and local groups can still run independently.

```bash
tests/scripts/multihost/run_teardown_multihost_tests.sh --group teardown-sanity-docker \
    --image "$TEST_IMAGE" --mpi-interface eth0 --image-build-dir /opt/tt/build
```

`--image-build-dir` defaults to `./build` relative to the image's working directory. The image needs `tools/scaleout/tt-run-rank` and `test/tt_metal/distributed/teardown_mpi_probe` under that directory. The script calls the repository's `mpi-docker` with one container per rank on the same host, host networking and TCP. It verifies separate PID namespaces, a healthy barrier, peer-exit delivery, and job-wide STOP when a survivor lacks a notification handler. Each run labels its containers and checks they have exited.

The distributed group also requires `test/tt_metal/distributed/teardown_rank_probe` and its TT-Metal runtime libraries in the image. Two three-rank cases check that the survivors can explicitly shrink and complete another barrier, and that an uncaught peer exit interrupts another survivor's shrink. Both run without opening a mesh device.
