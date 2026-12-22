#include "Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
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

static std::optional<DynUpSliceBox> createDynUpSliceBox(stablehlo::DynamicUpdateSliceOp dop) {
  DynUpSliceBox box;

  auto operandsTy = llvm::cast<mlir::RankedTensorType>(dop.getOperand().getType());
  assert(operandsTy);
  box.arraySizes = llvm::to_vector(operandsTy.getShape());

  auto updatesTy = llvm::cast<mlir::RankedTensorType>(dop.getUpdate().getType());
  assert(updatesTy);
  box.updateSizes = llvm::to_vector(updatesTy.getShape());

  assert(box.arraySizes.size() == box.updateSizes.size());

  box.starts.reserve(dop.getStartIndices().size());
  for (auto [i, si] : llvm::enumerate(dop.getStartIndices())) {
    APInt value;
    if (!matchPattern(si, m_ConstantInt(&value))) {
      // INFO: if si is a computing result of constants, this will not match, but this is as expected as folding should be done in other passes. 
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
  using OpRewritePattern::OpRewritePattern;


  bool isStencil(stablehlo::DynamicUpdateSliceOp dynamicUpdateSliceOp) const {
    auto update = dynamicUpdateSliceOp.getUpdate();
    auto defOp = update.getDefiningOp();
    // llvm::TypeSwitch<Operation*>(defOp)
    //   .Case([&](stablehlo::AddOp addOp){
    //   });
    return false;
  }

  LogicalResult
  matchAndRewrite(stablehlo::DynamicUpdateSliceOp dynamicUpdateSliceOp,
                  PatternRewriter& rewriter) const override {
    llvm::errs() << dynamicUpdateSliceOp << "\n";

    auto boxOpt = createDynUpSliceBox(dynamicUpdateSliceOp);
    if (!boxOpt.has_value()) {
      return failure();
    }

    if (isStencil(dynamicUpdateSliceOp)) {
            
      // TODO: need to add...

      return failure(); 
    }  
    return failure();
  }
};

struct StencilOptimizationPass
    : public xla_jit::impl::StencilOptimizationPassBase<
          StencilOptimizationPass> {

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    MLIRContext* ctx = getOperation()->getContext();
    RewritePatternSet patterns(ctx); 
    patterns.add<StencilUpdateOps>(ctx);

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
