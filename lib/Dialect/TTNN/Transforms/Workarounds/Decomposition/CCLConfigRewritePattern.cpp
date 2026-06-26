// SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "ttmlir/Dialect/TTNN/Transforms/Workarounds/Decomposition/CCLConfigRewritePattern.h"

#include "ttmlir/Dialect/TTNN/IR/TTNNOpsAttrs.h"

namespace mlir::tt::ttnn::workarounds::decomposition {

template <typename CCLOp>
LogicalResult CCLConfigRewritePattern<CCLOp>::matchAndRewrite(
    CCLOp srcOp, PatternRewriter &rewriter) const {
  if (srcOp.getComputeConfigAttr()) {
    return failure();
  }

  MLIRContext *context = srcOp.getContext();
  auto computeConfig = DeviceComputeKernelConfigAttr::get(
      context,
      /*mathFidelity=*/MathFidelity::HiFi4,
      /*mathApproxMode=*/BoolAttr::get(context, false),
      /*fp32DestAccEn=*/BoolAttr::get(context, true),
      /*packerL1Acc=*/BoolAttr::get(context, false),
      /*dstFullSyncEn=*/nullptr);

  rewriter.modifyOpInPlace(
      srcOp, [&]() { srcOp.setComputeConfigAttr(computeConfig); });
  return success();
}

template class CCLConfigRewritePattern<ttnn::AllReduceOp>;
template class CCLConfigRewritePattern<ttnn::ReduceScatterOp>;

} // namespace mlir::tt::ttnn::workarounds::decomposition
