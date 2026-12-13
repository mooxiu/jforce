#include "../support/utilities.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/TypeID.h"
#include "support/jit-attributes.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/Debug.h"
#include <cassert>
#include <utility>

using namespace mlir;

namespace {

// return a pair of <value, width>
static std::pair<int64_t, unsigned> retrieveConstVal(Type argType, IntegerAttr intAttr) {
  auto eleTy = getDTypeFromValueType(argType);
  assert((eleTy == DType::I32 || eleTy == DType::I64) &&
         "Supposed to be shape size!\n");
  auto eleVal = extractLiteralPtr(intAttr.getInt(), eleTy);
  if (eleTy == DType::I32) {
    return std::make_pair(eleVal.valI32, 32);
  }
  return std::make_pair(eleVal.valI64, 64);
}

// The memory of a shape argument: the argument and the results of its
// hlfir.declare, e.g. %arg2, %9#0 and %9#1 for
//   %9:2 = hlfir.declare %arg2 {uniq_name = "_QFFkernEk"}
static llvm::SmallPtrSet<Value, 4> getSlots(BlockArgument arg) {
  llvm::SmallPtrSet<Value, 4> slots;
  slots.insert(arg);
  for (Operation *user : arg.getUsers()) {
    if (auto declareOp = llvm::dyn_cast<hlfir::DeclareOp>(user)) {
      slots.insert(declareOp->result_begin(), declareOp->result_end());
    }
  }
  return slots;
}

// Whether op, or an op nested in it, may write to the slots: any use of a
// slot that is not a load or a declare, e.g. a store, an assign, or a call
// that takes the address.
static bool mayWrite(Operation *op, const llvm::SmallPtrSetImpl<Value> &slots) {
  WalkResult result = op->walk([&](Operation *nested) {
    if (llvm::isa<fir::LoadOp, hlfir::DeclareOp>(nested)) {
      return WalkResult::advance();
    }
    for (Value operand : nested->getOperands()) {
      if (slots.contains(operand)) {
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return result.wasInterrupted();
}

// Replace each load of the slots in block, in program order, with the value
// last written there (cur, the literal at entry). e.g. case 1 of
// tests/shape-arg-rewrite, where k (%arg2) is 3:
//                                   cur = 3
//   %10 = fir.load %9#0             -> 3 (bound of loop 1)
//   %13 = fir.do_loop ... { }       no write to k inside: cur stays 3
//   %14 = fir.load %9#0             -> 3
//   %15 = arith.addi %14, %c2_i32
//   hlfir.assign %15 to %9#0        cur = %15
//   %16 = fir.load %9#0             -> %15 (bound of loop 2, folds to 5)
// After a write that cannot be followed (e.g. in a loop body, or through a
// call), cur is unknown and the later loads stay.
static void forwardStores(Block &block,
                          const llvm::SmallPtrSetImpl<Value> &slots,
                          Value &cur) {
  for (Operation &op : llvm::make_early_inc_range(block)) {
    if (auto loadOp = llvm::dyn_cast<fir::LoadOp>(op)) {
      if (cur && slots.contains(loadOp.getMemref())) {
        loadOp.replaceAllUsesWith(cur);
        loadOp.erase();
      }
      continue;
    }
    if (auto storeOp = llvm::dyn_cast<fir::StoreOp>(op)) {
      if (slots.contains(storeOp.getMemref())) {
        cur = storeOp.getValue();
        continue;
      }
    }
    if (auto assignOp = llvm::dyn_cast<hlfir::AssignOp>(op)) {
      if (slots.contains(assignOp.getLhs())) {
        // Only a scalar of the slot's type, e.g. hlfir.assign %15 to %9#0 : i32
        Type slotTy = fir::unwrapRefType(assignOp.getLhs().getType());
        if (assignOp.getRhs().getType() == slotTy) {
          cur = assignOp.getRhs();
        } else {
          cur = Value();
        }
        continue;
      }
    }
    if (mayWrite(&op, slots)) {
      cur = Value();
      continue;
    }
    // Nothing inside writes the slots, so cur holds in the nested blocks too.
    for (Region &region : op.getRegions()) {
      for (Block &nested : region) {
        Value nestedCur = cur;
        forwardStores(nested, slots, nestedCur);
      }
    }
  }
}

static void materializeShapeArgs(func::FuncOp funcOp, OpBuilder &opBuilder) {
  for (unsigned i = 0; i < funcOp.getNumArguments(); i++) {
    if (funcOp.getArgAttrOfType<UnitAttr>(i, JIT_SHAPE_ARG_ATTR_NAME)) {
      auto intAttr =
          funcOp.getArgAttrOfType<IntegerAttr>(i, JIT_LITERAL_VAL_ATTR_NAME);
      if (!intAttr) {
        llvm::dbgs() << "\n[DEBUG] Include dynamic shape!\n";
        continue;
      }
      auto pair = retrieveConstVal(funcOp.getArgumentTypes()[i], intAttr);
      opBuilder.setInsertionPointToStart(&funcOp.front());
      auto constOp = arith::ConstantIntOp::create(opBuilder, funcOp.getLoc(), pair.first, pair.second);
      auto blockArg = funcOp.getArgument(i);
      // The argument holds the literal at entry. No fir.store of it: the
      // program does not write it there, and TranslatePass has no fir.store.
      Value cur = constOp.getResult();
      forwardStores(funcOp.front(), getSlots(blockArg), cur);
    }
  }
}

struct PropagateConstantsPass
    : public mlir::PassWrapper<PropagateConstantsPass,
                               mlir::OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PropagateConstantsPass)

  StringRef getArgument() const override {
    return "jforce-propagate-constants";
  }

  void runOnOperation() override {
    auto funcOp = getOperation();
    OpBuilder opBuilder(funcOp.getContext());
    materializeShapeArgs(funcOp, opBuilder);
  }
};
} // namespace

namespace xla_jit {
std::unique_ptr<mlir::Pass> createPropagateConstantsPass() {
  return std::make_unique<PropagateConstantsPass>();
}

void registerPropagateConstantsPass() {
  ::mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return createPropagateConstantsPass();
  });
};
} // namespace xla_jit
