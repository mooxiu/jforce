#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "Passes.h"
#include "support/jit-attributes.h"
#include <memory>

using namespace mlir; 

namespace xla_jit {
#define GEN_PASS_DEF_ALIASINGPASS
#include "transform/Passes.h.inc"
} // namespace xla_jit

namespace {
struct AliasingPass
    : public xla_jit::impl::AliasingPassBase<AliasingPass> {
  // Ref: https://openxla.org/xla/aliasing
  // XLA code: `xla/hlo/translate/mhlo_to_hlo/mlir_hlo_to_hlo.cc`,
  // function: `ConvertToHloModule::RunOnFunction`
  void runOnOperation() override {
    auto funcOp = getOperation();
    auto context = funcOp.getContext();
    OpBuilder opBuilder(context);
    for (int i = 0; i < funcOp.getNumArguments(); i++) {
      // do not donate literal buffers, as we will not reuse
      if (funcOp.getArgument(i).getType().isSignlessIntOrIndexOrFloat()) {
        continue;
      }
      // Donate read-only arguments too: they are returned as is, and without
      // the donation XLA copies them at every launch.
      // Assumes no aliasing: PJRT rejects a launch that passes one buffer to
      // two donated arguments, e.g. RIMP2_ENERGYIJ(..., B32(1,J), B32(1,J), ...).
      funcOp.setArgAttr(i, ALIASING_ATTRIBUTE, opBuilder.getI64IntegerAttr(i));
    }
    return;
  }

};
} // namespace
