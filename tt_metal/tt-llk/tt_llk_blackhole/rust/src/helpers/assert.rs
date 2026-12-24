// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! LLK_ASSERT: the kernels' checks of their arguments and of the hardware's state. A build decides whether they
//! run (the C++ LLK's `ENABLE_LLK_ASSERT`); as the Rust kernels are compiled before the variants are known, a test
//! hands the choice over at run time. A failed check stops the kernel on an `ebreak` (hw.rs).
use core::sync::atomic::{AtomicBool, Ordering};

static ENABLED: AtomicBool = AtomicBool::new(true);

/// Whether `llk_assert!` checks from here on. A test calls this before its first kernel.
pub fn set_asserts(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}

#[inline(always)]
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

macro_rules! llk_assert {
    ($cond:expr) => {
        if $crate::llk::helpers::assert::enabled() && !($cond) {
            $crate::llk::helpers::hw::assert_failed();
        }
    };
}
