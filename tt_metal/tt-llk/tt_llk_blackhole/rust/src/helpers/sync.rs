// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! Waiting and handshakes: the points a TRISC blocks on its own Tensix thread, the eight Tensix semaphores the
//! three threads meet on, the mutex around read-modify-writes of shared config words, and the mailboxes.
use super::hw::{PC_BUF_BASE, TENSIX_MAILBOX_BASE, load_blocking, rd32, semaphore_addr, store_blocking, wr32};

/// The semaphores (ckernel_structs.h `semaphore`), by index.
pub const SEM_MATH_PACK: u32 = 1; // math <-> pack on Dst
pub const SEM_UNPACK_TO_DEST: u32 = 2; // unpack <-> math on an unpack to Dst
pub const SEM_UNPACK_SYNC: u32 = 5; // TRISC <-> unpacker: config contexts in use
pub const SEM_MATH_DONE: u32 = 7; // math <-> unpack: math has finished with Dst
pub const SEMAPHORE_MAX_VALUE: u32 = 15;

/// Mutex 0 serializes read-modify-writes of config words the threads share (mutex::REG_RMW).
pub const MUTEX_REG_RMW: u32 = 0;

/// The receiving threads of the mailboxes (ThreadId).
pub const THREAD_UNPACK: usize = 1;
pub const THREAD_MATH: usize = 2;

/// A semaphore's bit in the `sem_sel` of SEMINIT, SEMPOST, SEMGET and SEMWAIT.
pub const fn sem(index: u32) -> u32 {
    1 << index
}

/// Blocks this TRISC until its Tensix thread has drained every instruction issued so far.
#[inline(always)]
pub fn tensix_sync() {
    store_blocking(PC_BUF_BASE + 4, 0);
}

/// Blocks this TRISC until its MOP expander is idle: the template registers must not change under a running MOP.
#[inline(always)]
pub fn mop_sync() {
    store_blocking(PC_BUF_BASE + 8, 0);
}

#[inline(always)]
pub fn semaphore_read(index: u32) -> u32 {
    rd32(semaphore_addr(index)) & 0xff
}

/// Adds one to a semaphore from the RISC: at once, not in order with the thread's Tensix instructions.
#[inline(always)]
pub fn semaphore_post(index: u32) {
    llk_assert!(semaphore_read(index) < SEMAPHORE_MAX_VALUE);
    wr32(semaphore_addr(index), 0);
}

/// Takes one from a semaphore from the RISC.
#[inline(always)]
pub fn semaphore_get(index: u32) {
    llk_assert!(semaphore_read(index) > 0);
    wr32(semaphore_addr(index), 1);
}

/// Sends `data` to `thread`'s mailbox.
#[inline(always)]
pub fn mailbox_write(thread: usize, data: u32) {
    wr32(TENSIX_MAILBOX_BASE[thread], data);
}

/// The next word `thread` sent to this TRISC; returns only once it has arrived.
#[inline(always)]
pub fn mailbox_read(thread: usize) -> u32 {
    load_blocking(TENSIX_MAILBOX_BASE[thread])
}
