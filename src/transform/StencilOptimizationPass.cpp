#include "Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/raw_ostream.h"
#include <cassert>
#include <cstdint>
#include <optional>
#include <utility>

using namespace mlir;

namespace xla_jit {
#define GEN_PASS_DEF_STENCILOPTIMIZATIONPASS
#include "transform/Passes.h.inc"
} // namespace xla_jit

namespace {

struct DynUpSliceBox {
  llvm::SmallVector<int64_t> arraySizes;
  llvm::SmallVector<int64_t> starts;
  llvm::SmallVector<int64_t> updateSizes;
};

static std::optional<DynUpSliceBox>
createDynUpSliceBox(stablehlo::DynamicUpdateSliceOp dop) {
  DynUpSliceBox box;

  auto operandsTy =
      llvm::cast<mlir::RankedTensorType>(dop.getOperand().getType());
  assert(operandsTy);
  box.arraySizes = llvm::to_vector(operandsTy.getShape());

  auto updatesTy =
      llvm::cast<mlir::RankedTensorType>(dop.getUpdate().getType());
  assert(updatesTy);
  box.updateSizes = llvm::to_vector(updatesTy.getShape());

  assert(box.arraySizes.size() == box.updateSizes.size());

  box.starts.reserve(dop.getStartIndices().size());
  for (auto [i, si] : llvm::enumerate(dop.getStartIndices())) {
    APInt value;
    if (!matchPattern(si, m_ConstantInt(&value))) {
      // INFO: if si is a computing result of constants, this will not match,
      // but this is as expected as folding should be done in other passes.
      return std::nullopt;
    }
    int64_t sv = value.getSExtValue();
    if (sv < 0 || sv + box.updateSizes[i] > box.arraySizes[i]) {
      return std::nullopt;
    }
    box.starts.push_back(sv);
  }
  return box;
}

struct StencilUpdateOps : OpRewritePattern<stablehlo::DynamicUpdateSliceOp> {
  double minWrittenFraction;

  StencilUpdateOps(MLIRContext *ctx, double minWrittenFraction)
      : OpRewritePattern(ctx), minWrittenFraction(minWrittenFraction) {}

  // suppose we have something like:
  // ```
  // b[i] = (a[i-1] + a[i] + a[i+1]) / 3
  // ```
  // notice that the offsets of a is also constants.
  // it is supposed to be translated into stablehlo like following:
  // ```
  // b[1:n-1] = stablhlo.div (a[0:n-2] + a[1:n-1] + a[2:n]), 3
  // stablehlo.dynamic_update_slice original_b, b[1:n-1], 1
  // ```
  //
  // Some counter examples:
  // ```
  // b[i] = a[i + 1]
  // ```
  // will be come:
  // ```
  // b[0:n-1] = a[1:n]
  // ```
  // can still generate all-gather.
  //
  // should not care:
  // ```
  // b[i] = a[n - i]
  // ```
  // which will become
  // ```
  // %b = stablehlo.reverse %a
  // ```
  bool defBySlice(Value val, llvm::DenseSet<Value> &visited) const {
    if (visited.contains(val)) {
      return false;
    }
    visited.insert(val);
    auto defOp = val.getDefiningOp();
    if (!defOp) {
      return false;
    }
    if (auto slice = llvm::dyn_cast<stablehlo::SliceOp>(defOp)) {
      if (!llvm::all_of(slice.getStrides(),
                        [](int64_t stride) -> bool { return stride == 1; })) {
        return false;
      }
      return true;
    }
    if (defOp->hasTrait<OpTrait::Elementwise>() ||
        llvm::isa<stablehlo::SelectOp, stablehlo::ClampOp>(defOp)) {
      if (llvm::any_of(defOp->getOperands(), [&](const Value operand) -> bool {
            return defBySlice(operand, visited);
          })) {
        return true;
      }
    }
    return false;
  }

  std::pair<stablehlo::PadOp, Value>
  createPadOpAndMask(PatternRewriter &rewriter, ::mlir::Location loc,
                     stablehlo::DynamicUpdateSliceOp dop,
                     const DynUpSliceBox &box) const {
    MLIRContext *ctx = dop.getContext();
    // NOTE: exact padding value, as we will mask them
    auto paddingValType = RankedTensorType::get({}, getElementTypeOrSelf(dop.getUpdate())); 
    auto paddingVal =
        stablehlo::ConstantOp::create(rewriter, loc, rewriter.getZeroAttr(paddingValType));
    auto paddingLow = mlir::DenseI64ArrayAttr::get(ctx, box.starts);
    auto dimSize = box.arraySizes.size();
    llvm::SmallVector<int64_t> paddingHighContent;
    paddingHighContent.reserve(dimSize);
    for (int i = 0; i < dimSize; ++i) {
      paddingHighContent.push_back(box.arraySizes[i] -
                                   (box.starts[i] + box.updateSizes[i]));
    }
    auto paddingHigh = mlir::DenseI64ArrayAttr::get(ctx, paddingHighContent);
    auto interiorPadding = mlir::DenseI64ArrayAttr::get(
        ctx, llvm::SmallVector<int64_t>(dimSize, 0));

    // static PadOp create(::mlir::OpBuilder &builder, ::mlir::Location
    // location, ::mlir::Type resultType0, ::mlir::Value operand, ::mlir::Value
    // padding_value, ::mlir::DenseI64ArrayAttr edge_padding_low,
    // ::mlir::DenseI64ArrayAttr edge_padding_high, ::mlir::DenseI64ArrayAttr
    // interior_padding);
    auto padOp = stablehlo::PadOp::create(
        /*builder=*/rewriter,
        /*location=*/loc,
        /*resultType0=*/dop.getResult().getType(),
        /*operand=*/dop.getUpdate(),
        /*padding_value=*/paddingVal,
        /*edge_padding_low=*/paddingLow,
        /*edge_padding_high=*/paddingHigh,
        /*interior_padding=*/interiorPadding);

    // create mask
    auto indexTy = RankedTensorType::get(box.arraySizes, rewriter.getI64Type());
    Value mask;
    for (size_t d = 0; d < box.arraySizes.size(); ++d) {
      auto iotaOp = stablehlo::IotaOp::create(rewriter, loc, indexTy, d);
      auto lb = stablehlo::ConstantOp::create(rewriter, loc, DenseElementsAttr::get(indexTy, box.starts[d]));
      auto hb = stablehlo::ConstantOp::create(rewriter, loc, DenseElementsAttr::get(indexTy, box.starts[d] + box.updateSizes[d]));
      auto cond = stablehlo::AndOp::create(rewriter, loc, {
        stablehlo::CompareOp::create(rewriter, loc, iotaOp, lb, stablehlo::ComparisonDirection::GE),
        stablehlo::CompareOp::create(rewriter, loc, iotaOp, hb, stablehlo::ComparisonDirection::LT)
      });
      if (!mask) {
        mask = cond;
      } else {
        mask = stablehlo::AndOp::create(rewriter, loc, {mask, cond});
      }
    }
    
    return std::make_pair(padOp, mask);
  }

  LogicalResult
  matchAndRewrite(stablehlo::DynamicUpdateSliceOp dynamicUpdateSliceOp,
                  PatternRewriter &rewriter) const override {
    // llvm::errs() << dynamicUpdateSliceOp << "\n";

    auto boxOpt = createDynUpSliceBox(dynamicUpdateSliceOp);
    if (!boxOpt.has_value()) {
      return failure();
    }

    // The select reads and writes the whole array, however little is written:
    // on one GPU, writing a fraction f of it gets up to 1/f times slower.
    // E.g. b(2,:) = a(3,:) on 12000x12000: 65 us -> 1670 us.
    int64_t arrayElements = ShapedType::getNumElements(boxOpt->arraySizes);
    int64_t writtenElements = ShapedType::getNumElements(boxOpt->updateSizes);
    if (writtenElements < minWrittenFraction * arrayElements) {
      return failure();
    }

    llvm::DenseSet<Value> visited;
    if (defBySlice(dynamicUpdateSliceOp.getUpdate(), visited)) {
      // padding
      auto [padOp, mask] =
          createPadOpAndMask(rewriter, dynamicUpdateSliceOp.getLoc(),
                             dynamicUpdateSliceOp, boxOpt.value());
      // stablehlo::SelectOp::create(rewriter, dynamicUpdateSliceOp.getLoc(),
      // mask, padOp, dynamicUpdateSliceOp.getOperand());
      rewriter.replaceOpWithNewOp<stablehlo::SelectOp>(
          dynamicUpdateSliceOp, mask, padOp, dynamicUpdateSliceOp.getOperand());
      return success();
    }
    return failure();
  }
};

struct StencilOptimizationPass
    : public xla_jit::impl::StencilOptimizationPassBase<
          StencilOptimizationPass> {
  using StencilOptimizationPassBase::StencilOptimizationPassBase;

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    MLIRContext *ctx = getOperation()->getContext();
    RewritePatternSet patterns(ctx);
    patterns.add<StencilUpdateOps>(ctx, minWrittenFraction);

    GreedyRewriteConfig config;
    config.enableFolding();
    FrozenRewritePatternSet frozenPatterns(std::move(patterns));
    if (failed(applyPatternsGreedily(funcOp, frozenPatterns))) {
      signalPassFailure();
      return;
    }
    return;
  }
};
} // namespace
