#include "Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "support/jit-attributes.h"
#include "llvm/ADT/STLExtras.h"
#include <memory>

using namespace mlir;

namespace {
// INFO: this pass is different from the original TrimArgsPass.cpp, which only
// concerns about the shape arguments in workdistribute cases. The objective of
// this pass is to run an analysis and mark those loop variant which is
// eliminated in the final StableHLO code as dead args so they can also be
// trimmed. And this kind of args only appear in DO loop programs.
struct MarkDeadArgsPass
    : public PassWrapper<MarkDeadArgsPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MarkDeadArgsPass)

  StringRef getArgument() const override { return "jforce-mark-dead-args"; }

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

namespace xla_jit {
std::unique_ptr<mlir::Pass> createMarkDeadArgsPass() {
  return std::make_unique<MarkDeadArgsPass>();
}

void registerMarkDeadArgsPass() {
  ::mlir::registerPass(
      []() -> std::unique_ptr<mlir::Pass> { return createMarkDeadArgsPass(); });
}
} // namespace xla_jit
