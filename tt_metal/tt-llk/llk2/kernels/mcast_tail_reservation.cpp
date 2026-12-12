// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/mcast_tail_reservation.cpp, selected by the
// 1D multicast matmul factory (reserve_multicast_tail) behind the LLK 2.0 switch. The 1.0 kernel's body is empty: it
// only binds the multicast DFB as its consumer ("reserved") on the idle tail cores of a rectangular multicast, so the
// DFB's L1 storage is reserved there; it never waits, pops or computes. The same binding with the same empty body is
// the whole port: no LLK call, no buffer call, no Dest, no SFPU (the binding is the factory's, unchanged).

void kernel_main()
{
}
