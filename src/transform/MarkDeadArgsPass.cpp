#include "Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "support/jit-attributes.h"
#include "llvm/ADT/STLExtras.h"
#include <memory>

using namespace mlir;

namespace xla_jit {
#define GEN_PASS_DEF_MARKDEADARGSPASS
#include "transform/Passes.h.inc"
} // namespace xla_jit

namespace {
// INFO: this pass is different from the original TrimArgsPass.cpp, which only
// concerns about the shape arguments in workdistribute cases. The objective of
// this pass is to run an analysis and mark those loop variant which is
// eliminated in the final StableHLO code as dead args so they can also be
// trimmed. And this kind of args only appear in DO loop programs.
struct MarkDeadArgsPass
    : public xla_jit::impl::MarkDeadArgsPassBase<MarkDeadArgsPass> {
  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    if (funcOp.isExternal()) {
      return;
    }
    auto ret = llvm::dyn_cast<func::ReturnOp>(
        funcOp.getBody().front().getTerminator());
    if (!ret) {
      return;
    }
    UnitAttr unit = UnitAttr::get(funcOp.getContext());
    for (unsigned i = 0; i < funcOp.getNumArguments(); i++) {
      if (!funcOp.getArgAttr(i, JIT_LITERAL_VAL_ATTR_NAME)) {
        continue;
      }
      bool onlyReturnedAsIs =
          llvm::all_of(funcOp.getArgument(i).getUses(), [&](OpOperand &use) {
            return use.getOwner() == ret.getOperation() &&
                   use.getOperandNumber() == i;
          });
      if (onlyReturnedAsIs) {
        funcOp.setArgAttr(i, JIT_DEAD_ARG_ATTR_NAME, unit);
      }
    }
  }
};
} // namespace
