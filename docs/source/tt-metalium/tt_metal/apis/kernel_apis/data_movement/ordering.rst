

Ordering (NOC, CMD_BUF, VC)
===========================

NoC requests/responses are usually asynchronous, but they can have an implicit ordering, or you could enforce an explicit ordering. In this section, we will go over
command buffers (`CMD_BUF`), virtual channels (`VC`), and allocation of virtual channels.

Wormhole and Blackhole have two NoCs (NoC-0 and NoC-1) that are completely physically replicated and separated.
The only communication between these NoCs is through software or L1 memory. Quasar has one NoC (NoC-0).
On Wormhole and Blackhole, each NoC has 4 command buffers: `RD_CMD_BUF`, `WR_CMD_BUF`, `WR_REG_CMD_BUF`, `AT_CMD_BUF`.
We usually use the `WR_CMD_BUF` for all writes, except for the atomic ones where we use `AT_CMD_BUF`, e.g.
`noc_semaphore_inc` uses `AT_CMD_BUF`.

On Wormhole and Blackhole, NoC requests use 6 `VC` (numbered 0-5): 0-3 for unicast and 4-5 for multicast. Each `VC` is usually
used for a different purpose. For example,
all unicast writes go on `NOC_UNICAST_WRITE_VC`, which is `VC` 1, and all multicast writes go on `NOC_MULTICAST_WRITE_VC`, which is `VC` 4.
Quasar has one NoC, with 16 `VC` (numbered 0-15): requests use 0-7 for unicast and 8-11 for multicast (from `NOC_BCAST_VC_START`),
and responses use 12-15. `NOC_UNICAST_WRITE_VC` is also `VC` 1, and `NOC_MULTICAST_WRITE_VC` is `VC` 8.

We can allocate `VC` either statically or dynamically. We can allocate `VC` statically using `NOC_CMD_STATIC_VC`, which is usually the case
for noc writes. For noc reads, the read requests can use a statically allocated `VC`. On Wormhole and Blackhole, read responses
always use a dynamically allocated `VC`, so there's really no way to control ordering for data reads.

On Quasar, a request also sets the `VC` its response comes back on (`NOC_RESP_STATIC_VC`). By default, read data comes back on
`VC` 12, write acknowledgements on `VC` 13, and multicast write acknowledgements on `VC` 14. Read data and write acknowledgements
must come back on different `VC`: the NIU can deadlock when they share one.

As for ordering of the NoC writes:

* If writes are on different NoCs, there is no ordering guarantees.

* If writes are on the same NoC but different VCs, there's also no ordering guarantees. You might as well use different CMD_BUFs to avoid serialization.

* If writes are on the same NoC and same VC, they will be ordered based on program order, regardless whether you use the same CMD_BUF or different ones.
