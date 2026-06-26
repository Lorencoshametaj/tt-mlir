// SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#ifndef TTMLIR_DIALECT_TTNN_TRANSFORMS_WORKAROUNDS_DECOMPOSITION_CCLCONFIGREWRITEPATTERN_H
#define TTMLIR_DIALECT_TTNN_TRANSFORMS_WORKAROUNDS_DECOMPOSITION_CCLCONFIGREWRITEPATTERN_H

#include "ttmlir/Dialect/TTNN/IR/TTNNOps.h"

#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir::tt::ttnn::workarounds::decomposition {

// Workaround which adds a high-precision DeviceComputeKernelConfig to a CCL op
// (AllReduceOp / ReduceScatterOp) when no config is present.
// Sets math_fidelity=HiFi4 and fp32_dest_acc_en=true for improved numerical
// accuracy of the reduction.
// Related metal issues:
// https://github.com/tenstorrent/tt-metal/issues/37883
// https://github.com/tenstorrent/tt-metal/issues/37884
template <typename CCLOp>
class CCLConfigRewritePattern : public OpRewritePattern<CCLOp> {
public:
  using OpRewritePattern<CCLOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(CCLOp srcOp,
                                PatternRewriter &rewriter) const override;
};

extern template class CCLConfigRewritePattern<ttnn::AllReduceOp>;
extern template class CCLConfigRewritePattern<ttnn::ReduceScatterOp>;

} // namespace mlir::tt::ttnn::workarounds::decomposition

#endif // TTMLIR_DIALECT_TTNN_TRANSFORMS_WORKAROUNDS_DECOMPOSITION_CCLCONFIGREWRITEPATTERN_H
