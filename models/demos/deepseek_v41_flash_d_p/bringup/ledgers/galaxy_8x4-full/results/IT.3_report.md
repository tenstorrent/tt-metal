# IT.3 report: served isolation through HS.3's fallback branches

Verdict: PASS (gate IT.3 --check, 750 s; determinism_max_abs_diff 0). No HS.3 mismatch.

| Brief's side | Reached? | How | Result |
|---|---|---|---|
| Non-glued packed chunk (begin_packed, `PendingIds.get`) | yes | prefill_packed with a one-lane `ChunkDescriptor.single` (as_run_desc keeps it, not glued); shipped load, PACKED_GLUED stays on | 9 one-lane calls, PendingIds.get 18 |
| Single entry fed host tokens with a PendingIds (embed's `resolve`) | yes | the same one-lane chunk: glued_dev_ids is None for a non-glued header, so embed(PendingIds, dev_ids=None) resolves on the host. prefill_chunk itself always hands the reorder's device ids under POS_DYNAMIC=on | host resolves 9 = one-lane calls 9 |
| State readout after a chunk with the engram tail (`to_torch` engram_tail) | yes | `to_torch(1, cap)` of each segment's slot right after the call (before an explicit wait_engram), digested into the served records | 15 / 15 readouts, all equal to alone |
| A glued chunk with no engram layers | **no, unreachable** | adapter._ids_async needs model._engram_pool, made only when model.engram is non-empty (model.py:1032); without engram layers no PendingIds exists, so begin_packed's `not self.engram` case with a PendingIds has no served caller | n/a |

fb side (IDS_READ_ASYNC=on): synced 6 + b2b 6 segments; outputs 0 (max |diff| 0), served 0, acks 0, canary 0; PendingIds
16 / chains 16 in 16 calls; fallback 0; builds 0. The on / off sides as IT.2 (0 everywhere, 27 / 27 and 0 / 0); alone
references on vs off identical; builds after warm-up 0 in 70 calls. Test wall 419 s (compile 92 s), the fb side ~30 s.
