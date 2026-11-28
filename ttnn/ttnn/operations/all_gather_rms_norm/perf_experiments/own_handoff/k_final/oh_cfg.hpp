// own_handoff experiment knobs (perf_experiments/own_handoff): 0/1 each.
#pragma once
#ifndef OH_BAL
#define OH_BAL 1  // direct copies: worker parity picks which NoC carries the fwd / bwd copy (each port gets both NoCs)
#endif
#ifndef OH_FLUSH
#define OH_FLUSH 1  // writes flushed (not acked) before the sem_direct increment: same NoC / VC / route as the data
#endif
#ifndef OH_PKT
#define OH_PKT 1  // per-packet readiness: sem_direct carries 8-bit fields (packets 0, 1, 2, rest)
#endif
#ifndef OH_EARLY
#define OH_EARLY 1  // normalize (16-bit DEST LN): x / K / d loads run before the rstd wait (wait inside the chain)
#endif
#ifndef OH_PORT_PREP
#define OH_PORT_PREP 0  // port reader: a direct packet's descriptor / slot bookkeeping before its readiness wait
#endif
#ifndef OH_RDCB
#define OH_RDCB \
    1  // NoC-split reader waits cb_out_block's pages-received counter itself (no writer -> reader semaphore)
#endif
