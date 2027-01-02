.. SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
.. SPDX-License-Identifier: Apache-2.0

Compute-kernel API ordering checker
===================================

The compute kernel API (``tt_metal/hw/inc/api/compute/``) is a thin wrapper over the
stateful LLK API (``tt_metal/hw/ckernels/<arch>/metal/llk_api/``).  Most operations
only work after a matching initialisation call configured the Tensix engine, an init
snapshot must still match the operand/format configuration at execute time, a
different init on the same engine replaces the seated operation, and a curated set
of operations must be uninitialised before the kernel returns.  These rules used to
exist only as prose and were caught (if at all) by the runtime LLK sanitizer or by
wrong results on hardware.

``check_compute_api_order.py`` turns the protocol into data
(``compute_api_order_rules.yaml`` plus the generated
``compute_api_order_sfpu.yaml``) and checks it statically over a kernel's real
compiled translation unit.  It follows calls through the compute API and helper
headers, so hidden init/uninit calls are seen; it analyses each TRISC compilation
separately, so preprocessor and ``if constexpr`` variants are the ones the device
build sees; and it reports a value it cannot prove as *unknown* rather than guessing.

What it reports
---------------

.. list-table::
   :header-rows: 1

   * - Rule
     - Meaning
   * - ``missing-init``
     - an operation has no preceding matching init on some path
   * - ``init-arg-mismatch``
     - the init's compile-time arguments differ from the operation's
   * - ``operand-format-mismatch``
     - the last unpack format reconfiguration puts the operand formats on
       different SrcA / SrcB operands than the operation expects (for example the
       matmul mapping from issue #39199)
   * - ``wrong-init``
     - an init for a different operation (or a reconfiguration that invalidated the
       init) sits between the init and its operation, or a sequence postcondition
       between two inits does not hold
   * - ``missing-uninit``
     - a curated operation that arms persistent state is never uninitialised
   * - ``deprecated-init``
     - a deprecated init API is used (``[[deprecated]]`` or
       ``.github/deprecations.json``)
   * - ``deprecated-api``
     - any other deprecated API is used (for example the legacy
       ``acquire_dst`` / ``release_dst`` pair)
   * - ``dst-balance``
     - an unmatched DST window: MATH ``tile_regs_acquire`` / ``tile_regs_commit``
       or PACK ``tile_regs_wait`` / ``tile_regs_release`` is open at kernel
       return, closed without opening, nested, or unbalanced within a loop
       iteration that acquires its own window
   * - ``cb-balance``
     - ``cb_pop_front`` exceeds the tiles credited by ``cb_wait_front`` on
       UNPACK, or ``cb_push_back`` exceeds ``cb_reserve_back`` on PACK; both CB
       id and tile count must constant-fold through ``ExprEval``
   * - ``sfpu-clobber``
     - an SFPU execute relies on kernel-visible shared register or address-mode
       state (``vConstFloatPrgm0..2`` / LREG12..14, the SFPU control register,
       or persistent broadcast/address-mode state) overwritten by another SFPU
       call since its matching init
   * - ``llk-assert-failed``
     - a constant-folded ``LLK_ASSERT(condition, message)`` condition folds
       strictly to false through ``ExprEval``; conditions that stay symbolic are
       never reported
   * - ``loop-invariant-init``
     - warning only: an init that does not depend on the loop variable is re-run
       every iteration

Every finding names the rule, the kernel source line, and the earlier call it
conflicts with.  The checker is advisory: it exits 0 for findings unless
``--fail-on-findings`` is passed.  A run that cannot analyse an input exits 2.

Deprecation is read from the called function's C++ declaration, so a new
``[[deprecated]]`` annotation is reported without editing the rule table.
``deprecated-init`` covers init-style functions; every other deprecated function
is ``deprecated-api``.

Sequence postconditions live in the ``sequence_rules`` table.  After following a
trigger init body, the checker verifies that a required operation was seated with
matching arguments.  For example, ``tilize_init(icb, block, ocb)`` must re-point
the packer at ``ocb``; otherwise a previous operation's tile geometry is silently
reused (issue #52175).  A reconfiguration that invalidates a seated init is the
same mechanism in the other direction.  The ``compute.tilize_pack`` rule models
#61146 for Blackhole only: ``pack_reconfig_data_format`` resets the two-face
Tilize Z stride on Blackhole, while Wormhole's stride setup has no mode toggle,
so the same sequence is clean on Wormhole.  Architecture-specific invalidations
are expressed in the rule table as ``{function, architectures}`` entries.

Case-balance and shared-state rules are table-driven in the same YAML file.
``balance_rules`` names the per-thread DST open/close functions and the CB
credit/consume functions; ``assertion_rules`` selects the constant-folded
``LLK_ASSERT`` diagnostic; and ``sfpu_state_rules`` declares shared SFPU
resources, writers (including generic ``*_tile_init`` control-register resets
and per-op programmable-constant loads), and requirements.  The analysis prelude
routes ``LLK_ASSERT`` through a marker call so the checker can evaluate its
condition with ``ExprEval``; only a strictly-false constant is reported.  CB
balance reports only when both the CB id and tile bound fold to integers, and a
symbolic wait/reserve bound conservatively makes the credit unknown instead of
guessing.  This models kernel-visible shared SFPU register/address-mode clobbers
between operations; the #50381 failure remains documented as an API-internal
per-op register rewrite rather than a kernel-order rule.

The unpack format state is tracked independently of the init snapshots.  The
last ``llk_unpack_reconfig_data_format*`` call records which operands were placed
on SrcA and SrcB, and each operation can declare its ``format_operands`` mapping
in the rule table.  Matmul maps ``arg1`` to SrcA and ``arg0`` to SrcB, whereas
binary operations map ``arg0`` to SrcA and ``arg1`` to SrcB.  A subsequent
execute whose SrcA / SrcB operands are the reverse of the last reconfigured
pair is reported as ``operand-format-mismatch``; a one-sided alias switch is not
reported because the compile-time operands do not carry per-CB format data.
This catches the reversed ``reconfig_data_format(in0, in1)`` pattern fixed by
#39945 / tracked by #39199; the opposite, correctly ordered pair is clean,
including through compile-time conditionals, helper wrappers, lambdas, and
repeated call sites.  The historical regression fixtures live next to the
checker (``history_39199_reconfig_order_mismatch.cpp``,
``history_39199_reconfig_order_ok.cpp``,
``operand_format_binary_mismatch.cpp``, ``operand_format_binary_ok.cpp``,
``operand_format_conditional_lambda_ok.cpp``, and
``history_59276_transpose_init.cpp`` / ``history_59276_unpack_a_mismatch.cpp``).

Helper-local ``constexpr`` predicates are folded from the function body when all
of their template arguments are compile-time known.  This resolves paths such as
``constexpr bool is_sfpu = is_sfpu_reduce_path<...>()`` in the compute kernel
library instead of assuming the unknown branch.  The analysis prelude supplies
``get_compile_time_arg_val`` and ``get_named_compile_time_arg_val`` (up to 64
positional arguments) so compute-only kernels resolve their CB IDs consistently;
macro-expanded cursors whose libclang token stream is empty fall back to their
source slice instead of collapsing to an empty operand.  Unresolved calls and
experimental LLK APIs annotated ``SAN_HOOK(unsupported())`` mark the path state
unknown instead of being treated as no-ops, namespace-scope ``inline bool``
startup guards fold their literal initializer, and a conditional init recorded
inside a loop is remembered per loop across path runs so skipped-guard branches
do not re-report missing-init for an operation in the same loop.



Running it locally
------------------

The checker needs the Clang Python bindings (``libclang`` >= 17) and the SFPI
headers.  The tt-metal build installs SFPI under ``runtime/sfpi``.

.. code-block:: bash

   pip install clang pyyaml

   # One kernel, one thread.  The checker synthesizes JIT-like flags.
   python3 tt_metal/tt-llk/infra/check_compute_api_order.py \
       --kernel path/to/compute.cpp --arch wormhole_b0 --thread MATH

   # A whole compile database (the kernel clang-tidy flow can produce one):
   python3 tt_metal/tt-llk/infra/check_compute_api_order.py \
       --compile-db /tmp/kernel_tidy/compile_commands.json

   # A captured JIT build log (the recommended way to get real per-kernel flags):
   TT_METAL_LOG_KERNELS_COMPILE_COMMANDS=1 TT_LOGGER_LEVEL=info <workload> 2>&1 | tee build.log
   python3 tt_metal/tt-llk/infra/check_compute_api_order.py --log build.log

Captured commands are translated from SFPI ``g++`` to clang using their real
flags, including the generated kernel descriptors, and the analysis prelude is
injected even when the capture has its own PCH ``-include``.  Both ``--log`` and
``--compile-db`` use this path; the corpus runner replays captured entries with
the same per-entry arguments rather than re-synthesizing flags.

Use ``--format json`` or ``--format sarif`` for machine-readable output and
``--output FILE`` to write the report.  SARIF results map error findings to
``error`` and the advisory ``loop-invariant-init`` rule to ``note``.  JSON and
corpus reports include exact counts of calls that hit the unknown-state fallback
(unresolved calls, experimental ``SAN_HOOK(unsupported())`` APIs, and missing
LLK bodies) for recall transparency.  ``--list-rules`` prints the operation
table with citations.

The corpus runner aggregates findings over discovery or a captured database and
renders a Markdown report with coverage, triage, and false-positive accounting.
It uses a supervised multiprocessing pool: workers reuse one libclang parse
environment and one precompiled preamble (``libclang -include-pch``) per
``(arch, thread)`` pair, recycle periodically to bound memory, and a worker crash
is recorded as a coverage hole instead of losing the run.  The current discovery set is 1,058
kernel files across ``ttnn``, ``models``, ``tests`` (including
``test_kernels/``), ``tt-train`` and ``tt_metal`` (6,348 units across both
architectures and all three threads).  Discovery also covers direct,
legacy/test, unified-helper, and fused/micro-op kernel layouts (for example
``ttnn/kernel/compute``, ``kernel_lib/tests``, ``sol_kernels``, and
``fused_ops``/``micro_ops``).  The report keeps advisory warnings
(currently ``loop-invariant-init``) in a separate table, so the error table's
total and false-positive rate are not diluted by warning-only findings.

.. code-block:: bash

   python3 tt_metal/tt-llk/infra/run_compute_api_order_corpus.py \
       --discover --arch wormhole_b0 --arch blackhole \
       --threads UNPACK MATH PACK --jobs 8 --max-paths 4 \
       --output /tmp/compute_api_order_corpus.md

   python3 tt_metal/tt-llk/infra/run_compute_api_order_corpus.py \
       --log build.log --triage triage.yaml \
       --output /tmp/compute_api_order_corpus.md

   # Compiling mutation tests (discard non-compiling mutants; equivalent mutants stay clean)
   python3 tt_metal/tt-llk/infra/tests/test_compute_api_order_mutations.py --json

Corpus report
-------------

The reviewed bounded corpus run lives next to the checker:

- ``tt_metal/tt-llk/infra/compute_api_order_corpus.md`` — per-rule counts, each
  finding, its triage verdict, and the false-positive rate;
- ``tt_metal/tt-llk/infra/compute_api_order_corpus_triage.yaml`` — the exact
  fingerprint-to-verdict map used to render the report;
- ``tt_metal/tt-llk/infra/compute_api_order_true_positives.md`` — the reviewed
  true positives grouped by pattern with the suggested fix;
- ``tt_metal/tt-llk/infra/compute_api_order_ttsim_verification.md`` — the
  CPU-only ttsim run, including the injected-bug comparison.

Adding a rule
-------------

1. Add an operation (or transition) to
   ``tt_metal/tt-llk/infra/compute_api_order_rules.yaml``.  Key it on the LLK API
   function that performs the state change, not on a compute-API wrapper: wrappers
   are expanded by the checker and can hide a different init or an uninit.
2. Fill ``match.template`` / ``match.args`` with the ``[init index, execute index]``
   pairs that must agree, and list the fields under ``compared_fields`` so the
   sanitizer-agreement test can check them against the ``SAN_HOOK`` field names.
3. Add the operation to ``invalidated_by`` when a reconfiguration changes a field
   the init snapshotted.
4. Cite the source: an API doc comment, the sanitizer hook, or the bug that
   motivated the rule.
5. Add positive and negative kernels under
   ``tt_metal/tt-llk/infra/tests/compute_api_order_fixtures/`` and a case in
   ``tests/test_check_compute_api_order.py``.

SFPU ``*_tile_init`` / ``*_tile`` pairs are generated from
``ttnn/cpp/ttnn/operations/eltwise/unary/common/unary_op_utils.cpp``.  To refresh
them run ``python3 tt_metal/tt-llk/infra/gen_compute_api_order_sfpu.py``; the tests
fail if the committed YAML is stale.

The sanitizer-agreement test parses the ``SAN_HOOK`` calls in both architecture
trees and fails if the table and the LLK Sanitizer disagree about an operation they
both cover.  This keeps the static rules and the runtime reference model from
drifting apart.

Limitations
-----------

* A value that is not a compile-time constant is reported as unknown.  The checker
  never guesses a mismatch from a runtime value.
* A kernel translation unit that clang cannot parse (typically because host-generated
  defines or descriptor headers are absent) is reported as a coverage hole in the
  corpus report, never as clean.
* Captured commands are replayed with their real arguments.  Pass ``--sfpi`` (or
  set ``TT_METAL_SFPI_ROOT``) to substitute an analysis toolchain's headers for
  the paths baked into a log; the pinned SFPI 8.7.0 include order and both
  ``wh-ilp32`` / ``bh-ilp32`` multilib paths are supported, and the synthesized
  ``--kernel`` / ``--discover`` modes use the same discovery.
* Loop analysis is may-analysis: an init inside a loop is assumed not to cover the
  next iteration, and the loop-invariant check is advisory.
* The corpus runner explores a bounded number of correlated condition paths per
  translation unit (``--max-paths``, default 8) and recycles workers after 50
  units by default; both bounds trade some recall for runtime and memory.
* Quasar, dataflow (NoC) kernels, the folded LLK 2.0 execution APIs, and changes to
  the compute/LLK APIs are out of scope, matching the bounty terms.  The SFPU
  init/operation pairs are not modelled by the LLK sanitizer and are checked only
  from the host-side generator.
* Kernel-visible SFPU shared-register and address-mode clobbers are modelled
  from the table; API-internal register-assignment order inside one operation
  is not.  The #50381 failure was an API-internal per-op rewrite of a
  once-per-kernel SFPU config register, not a kernel-level init/execute
  ordering mistake; the checker reports the latter and keeps #50381 documented
  as API-internal rather than inventing a kernel-order rule for it.

CI
--

``.github/workflows/llk-compute-api-order.yaml`` runs the unit tests and a bounded
corpus sweep as a **non-blocking** check (``continue-on-error: true``) and uploads
the report as an artifact.  The full corpus run uses a captured kernel compile
database from the weekly kernel clang-tidy job.
