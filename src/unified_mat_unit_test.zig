// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Top-level `src/` test entry for `src/quant/unified_mat.zig` (and its
//! cross-directory `hal`/`loader`/`cpu` integration tests).

test {
    _ = @import("quant/unified_mat.zig");
}
