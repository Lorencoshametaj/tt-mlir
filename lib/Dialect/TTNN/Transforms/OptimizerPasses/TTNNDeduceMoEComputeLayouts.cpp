// SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "ttmlir/Dialect/TTCore/IR/TTCoreOps.h"
#include "ttmlir/Dialect/TTNN/IR/TTNNOps.h"
#include "ttmlir/Dialect/TTNN/IR/TTNNOpsAttrs.h"
#include "ttmlir/Dialect/TTNN/Transforms/Passes.h"
#include "ttmlir/Dialect/TTNN/Utils/TransformUtils.h"
#include "ttmlir/Dialect/TTNN/Utils/Utils.h"
#include "ttmlir/OpModel/TTNN/SingletonDeviceContext.h"
#include "ttmlir/OpModel/TTNN/TTNNOutputTensorInference.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::tt::ttnn {
#define GEN_PASS_DEF_TTNNDEDUCEMOECOMPUTELAYOUTS
#include "ttmlir/Dialect/TTNN/Transforms/Passes.h.inc"

class TTNNDeduceMoEComputeLayouts
    : public impl::TTNNDeduceMoEComputeLayoutsBase<
          TTNNDeduceMoEComputeLayouts> {
public:
  using impl::TTNNDeduceMoEComputeLayoutsBase<
      TTNNDeduceMoEComputeLayouts>::TTNNDeduceMoEComputeLayoutsBase;

  // If a deduced result feeds directly into a func.return, the enclosing
  // function's result type must be refreshed to match. (Other consumers read
  // the type through use-def so they don't need an explicit fix-up.)
  void refreshEnclosingFuncReturnType(mlir::Value refinedResult) {
    for (mlir::OpOperand &use : refinedResult.getUses()) {
      auto retOp = mlir::dyn_cast<mlir::func::ReturnOp>(use.getOwner());
      if (!retOp) {
        continue;
      }
      auto funcOp = retOp->getParentOfType<mlir::func::FuncOp>();
      if (!funcOp) {
        continue;
      }
      llvm::SmallVector<mlir::Type> newResultTypes(
          funcOp.getFunctionType().getResults().begin(),
          funcOp.getFunctionType().getResults().end());
      newResultTypes[use.getOperandNumber()] = refinedResult.getType();
      funcOp.setFunctionType(mlir::FunctionType::get(
          funcOp.getContext(), funcOp.getFunctionType().getInputs(),
          newResultTypes));

      // When the function is const-eval-hoisted, it is invoked via
      // ttcore.load_cached; its results map 1:1 to the function returns, so
      // refine the matching cached result too.
      auto moduleOp = funcOp->getParentOfType<mlir::ModuleOp>();
      if (!moduleOp) {
        continue;
      }
      moduleOp.walk([&](ttcore::LoadCachedOp loadCachedOp) {
        if (loadCachedOp.getCallee() == funcOp.getName()) {
          loadCachedOp.getResult(use.getOperandNumber())
              .setType(refinedResult.getType());
        }
      });
    }
  }

  // Drain-core layout for an indices/scores tensor: ROW_MAJOR L1 single-core
  // HEIGHT_SHARDED (the kernel reads these untilized).
  mlir::RankedTensorType makeDrainType(mlir::RankedTensorType type,
                                       CoreRangeSetAttr drainCoreRangeSet) {
    llvm::SmallVector<int64_t, 2> gridShape{1, 1};
    TTNNLayoutAttr drainLayout =
        TTNNLayoutAttr::Builder(type)
            .setLayout(Layout::RowMajor)
            .setBufferType(BufferType::L1)
            .setMemoryLayout(TensorMemoryLayoutAttr::get(
                type.getContext(), TensorMemoryLayout::HeightSharded))
            .setGridShape(gridShape)
            .setCoreRangeSet(drainCoreRangeSet)
            .build();
    return utils::RankedTensorTypeFactory::create(type, drainLayout);
  }

  // Row-major DRAM-interleaved layout. tt-metal's a2a kernel emits its sparse
  // token (dispatched) output ROW_MAJOR; the layout optimizer may have tilized
  // the result type, so reset it here.
  mlir::RankedTensorType makeRowMajorDramType(mlir::RankedTensorType type) {
    TTNNLayoutAttr rmLayout =
        TTNNLayoutAttr::Builder(type)
            .setLayout(Layout::RowMajor)
            .setBufferType(BufferType::DRAM)
            .setMemoryLayout(TensorMemoryLayout::Interleaved)
            .build();
    return utils::RankedTensorTypeFactory::create(type, rmLayout);
  }

  // Reshard a moe_compute indices/scores input onto the tilize-drain core.
  void reshardTilizeInputToDrainCore(ttnn::MoeComputeOp op, unsigned operandIdx,
                                     CoreRangeSetAttr drainCoreRangeSet) {
    mlir::IRRewriter rewriter(op.getContext());
    rewriter.setInsertionPoint(op);
    auto inputValue = mlir::cast<mlir::TypedValue<mlir::RankedTensorType>>(
        op->getOperand(operandIdx));
    auto drainType = makeDrainType(inputValue.getType(), drainCoreRangeSet);
    auto toMemCfg = rewriter.create<ttnn::ToMemoryConfigOp>(op.getLoc(),
                                                            drainType, inputValue);
    rewriter.modifyOpInPlace(
        op, [&]() { op->setOperand(operandIdx, toMemCfg.getResult()); });
  }

  // Trace a moe_compute metadata operand back (through layout-only ops) to the
  // feeding all_to_all_dispatch_metadata, or null.
  static ttnn::AllToAllDispatchMetadataOp findFeedingA2A(mlir::Value v) {
    for (Operation *def = v.getDefiningOp(); def;
         def = def->getOperand(0).getDefiningOp()) {
      if (auto a2a = mlir::dyn_cast<ttnn::AllToAllDispatchMetadataOp>(def)) {
        return a2a;
      }
      if (def->getNumOperands() == 0 ||
          !mlir::isa<ttnn::ToMemoryConfigOp, ttnn::ToLayoutOp, ttnn::TypecastOp,
                     ttnn::ReshapeOp>(def)) {
        return nullptr;
      }
    }
    return nullptr;
  }

  // Fused a2a->moe path: place a2a's metadata on the drain core and wire
  // moe_compute to read it directly, with no reshard. Resharding the L1-sharded
  // ui16 metadata is illegal -- its k*dtype-byte shard page (e.g. 12B for k=6)
  // is not 16B-aligned. Returns true if a feeding a2a was rewired.
  bool pointFeedingA2ADrainCore(ttnn::MoeComputeOp op,
                                CoreRangeSetAttr drainCoreRangeSet) {
    if (drainCoreRangeSet.getCoreRanges().empty()) {
      return false;
    }
    ttnn::AllToAllDispatchMetadataOp a2a = findFeedingA2A(op->getOperand(1));
    if (!a2a) {
      a2a = findFeedingA2A(op->getOperand(2));
    }
    if (!a2a) {
      return false;
    }

    // Persistent-mode a2a has no drain_core attribute: the kernel derives the
    // drain core from the metadata shard spec, which the makeDrainType retyping
    // below pins (drainCoreRangeSet). Nothing to set on the op here.

    // tt-metal's all_to_all_dispatch_metadata kernel requires input_tensor (0),
    // expert_indices (1), and expert_scores (2) in ROW_MAJOR. The layout
    // optimizer (TTNNOptimizer / RowMajorLayoutPropagation, which run before
    // this pass) may tilize them, so force row-major here. This pass runs after
    // the optimizer and before op validation, so it sticks.
    {
      auto interleaved = TensorMemoryLayoutAttr::get(
          a2a.getContext(), TensorMemoryLayout::Interleaved);
      mlir::IRRewriter rewriter(a2a.getContext());
      for (unsigned opIdx : {0u, 1u, 2u}) {
        mlir::Value operand = a2a->getOperand(opIdx);
        auto opTy = mlir::dyn_cast<RankedTensorType>(operand.getType());
        if (!opTy) {
          continue;
        }
        auto opLayout =
            mlir::dyn_cast_or_null<TTNNLayoutAttr>(opTy.getEncoding());
        if (!opLayout || opLayout.getLayout() == Layout::RowMajor) {
          continue;
        }
        rewriter.setInsertionPoint(a2a);
        // Row-major DRAM-interleaved is valid regardless of the optimizer's
        // chosen (possibly sharded) layout for the operand.
        auto rm = utils::createToLayoutOp(
            a2a, mlir::cast<mlir::TypedValue<RankedTensorType>>(operand),
            rewriter, Layout::RowMajor, BufferType::DRAM, interleaved,
            opLayout.getDataType(), "_a2a_in_row_major");
        a2a->setOperand(opIdx, rm.getResult());
      }
    }

    // Re-type a2a's metadata results + their bound ttnn.empty buffers onto the
    // drain core, then point moe_compute straight at them (dead layout-system
    // conversion is DCE'd).
    auto toDrain = [&](mlir::Value result, mlir::Value buffer) {
      auto t = makeDrainType(
          mlir::cast<mlir::RankedTensorType>(result.getType()),
          drainCoreRangeSet);
      result.setType(t);
      if (buffer) {
        buffer.setType(t);
      }
    };
    toDrain(a2a.getIndices(), a2a.getIndicesBuffer());
    toDrain(a2a.getScores(), a2a.getScoresBuffer());
    op->setOperand(1, a2a.getIndices());
    op->setOperand(2, a2a.getScores());

    // tt-metal requires the a2a dispatched (sparse token) output ROW_MAJOR too.
    auto rmDispatched = makeRowMajorDramType(
        mlir::cast<mlir::RankedTensorType>(a2a.getDispatched().getType()));
    a2a.getDispatched().setType(rmDispatched);
    if (a2a.getDispatchedBuffer()) {
      a2a.getDispatchedBuffer().setType(rmDispatched);
    }
    return true;
  }

  // The weight-prep ops are created with placeholder result types. Replace them
  // with the device-derived specs OpModel computes via graph-captured query of
  // the matching tt-metal invocation. Consumers read the deduced types via
  // use-def. Also reshards moe_compute's expert indices/scores inputs onto the
  // device-derived tilize drain core.
  void runOnOperation() final {
#ifndef TTMLIR_ENABLE_OPMODEL
    llvm::llvm_unreachable_internal("TTNNDeduceMoEComputeLayouts requires "
                                    "OpModel support to be enabled.");
#else
    op_model::ScopedSingletonDeviceGuard deviceGuard(getOperation());
    ModuleOp moduleOp = getOperation();

    moduleOp.walk([&](ttnn::PrepareMoEComputeW0W1WeightsOp op) {
      op.getResult().setType(
          op_model::getPreparedMoEComputeW0W1WeightsOutputType(&op));
      refreshEnclosingFuncReturnType(op.getResult());
    });

    moduleOp.walk([&](ttnn::PrepareMoEComputeW2WeightsOp op) {
      op.getResult().setType(
          op_model::getPreparedMoEComputeW2WeightsOutputType(&op));
      refreshEnclosingFuncReturnType(op.getResult());
    });

    moduleOp.walk([&](ttnn::MoeComputeOp op) {
      CoreRangeSetAttr drainCoreRangeSet =
          op_model::getMoeTilizeDrainCoreRangeSet(&op);
      // Fused a2a->moe wires the metadata directly; standalone moe reshards
      // its (host-presharded) indices/scores onto the drain core.
      if (!pointFeedingA2ADrainCore(op, drainCoreRangeSet)) {
        reshardTilizeInputToDrainCore(op, /*operandIdx=*/1, drainCoreRangeSet);
        reshardTilizeInputToDrainCore(op, /*operandIdx=*/2, drainCoreRangeSet);
      }
    });
#endif // TTMLIR_ENABLE_OPMODEL
  }
};

} // namespace mlir::tt::ttnn
