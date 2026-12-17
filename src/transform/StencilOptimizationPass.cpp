#include "Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

namespace xla_jit {
#define GEN_PASS_DEF_STENCILOPTIMIZATIONPASS
#include "transform/Passes.h.inc"
} // namespace xla_jit

namespace {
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
    if (isStencil(dynamicUpdateSliceOp)) {
      // auto operand = dynamicUpdateSliceOp.getOperand();
      // auto update = dynamicUpdateSliceOp.getUpdate();
      // auto starts = dynamicUpdateSliceOp.getStartIndices();
      //
      // insert padding

      return success(); 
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
