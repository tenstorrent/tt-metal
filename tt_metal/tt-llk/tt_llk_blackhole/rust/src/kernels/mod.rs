// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

//! The kernels (the C++ LLK's llk_lib), each under its C++ header's name less the `llk_`. A build holds the kernels
//! of one thread: unpack (L1 to SrcA/SrcB or Dst), math (SrcA/SrcB to Dst, and the SFPU on Dst), or pack (Dst to
//! L1).

#[cfg(trisc = "math")]
pub mod math_common;
#[cfg(trisc = "math")]
pub mod math_eltwise_unary_datacopy;
#[cfg(trisc = "math")]
pub mod math_eltwise_unary_sfpu;
#[cfg(trisc = "pack")]
pub mod pack;
#[cfg(trisc = "pack")]
pub mod pack_common;
#[cfg(trisc = "unpack")]
pub mod unpack_a;
#[cfg(trisc = "unpack")]
pub mod unpack_common;
#[cfg(trisc = "unpack")]
pub mod unpack_tilize;
