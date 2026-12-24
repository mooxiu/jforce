#include "flang/Optimizer/Dialect/FIROps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/SmallVector.h"
#include <cassert>
#include <cstdlib>
#include <optional>

using namespace mlir;

namespace xla_jit {
#define GEN_PASS_DEF_CLEANFIRLOOPPASS
#include "transform/Passes.h.inc"
} // namespace xla_jit

namespace {
enum StoreOpType {
  FIR_STORE,
  MEMREF_STORE
};

struct IterArgsBuffer {
  std::optional<StoreOpType> StoreInst;
  Value Mem;
};

IterArgsBuffer buffer;

// example: 
//  %8 = fir.do_loop %arg9 = %c1 to %c4 step %c1 iter_args(%arg10 = %7) -> (i32) {
// Inducation Variable (IV): %arg9 which we should use.
// Iteration Arg: %arg10 which would be loaded and stored, we should avoid use it (them).
static void replaceIterArgs(mlir::OpBuilder& opBuilder, fir::DoLoopOp doLoop) {
  llvm::SmallVector<Operation*> toDeleteOps;
  auto loopIV = doLoop.getInductionVar();
  assert(doLoop.getRegionIterArgs().size() == 1);
  auto iterArg = doLoop.getRegionIterArgs()[0];

  doLoop.walk([&](fir::StoreOp storeOp){
    if (storeOp.getValue() == iterArg){
      buffer.StoreInst = StoreOpType::FIR_STORE;
      buffer.Mem = storeOp.getMemref();

      opBuilder.setInsertionPoint(storeOp);
      auto convertOp = fir::ConvertOp::create(opBuilder, storeOp.getLoc(), iterArg.getType(), loopIV, {});
      fir::StoreOp::create(opBuilder, storeOp.getLoc(), convertOp.getResult(), storeOp.getMemref());  
      toDeleteOps.push_back(storeOp);
    }
    return;
  });

  doLoop.walk([&](memref::StoreOp storeOp){
    if (storeOp.getValue() == iterArg){
      buffer.StoreInst = StoreOpType::MEMREF_STORE;
      buffer.Mem = storeOp.getMemref();

      opBuilder.setInsertionPoint(storeOp);
      auto convertOp = fir::ConvertOp::create(opBuilder, storeOp.getLoc(), iterArg.getType(), loopIV, {});
      memref::StoreOp::create(opBuilder, storeOp.getLoc(), convertOp.getResult(), storeOp.getMemref(), storeOp.getIndices());
      toDeleteOps.push_back(storeOp);
    }
    return;
  });

  for (auto* toDeleteOp: toDeleteOps){
    toDeleteOp->erase();
  }

  if (!iterArg.use_empty()) {
    opBuilder.setInsertionPointToStart(doLoop.getBody());
    auto convertOp = fir::ConvertOp::create(
        opBuilder, doLoop.getLoc(), iterArg.getType(), loopIV, {});
    iterArg.replaceAllUsesWith(convertOp.getResult());
  }
}

static void replaceLoopSignature(OpBuilder& opBuilder, fir::DoLoopOp doLoop){
  opBuilder.setInsertionPoint(doLoop);
  mlir::NamedAttrList filteredAttrs(doLoop->getAttrs());
  filteredAttrs.erase("unordered");
  filteredAttrs.erase("finalCountValue");
  filteredAttrs.erase(doLoop.getOperandSegmentSizeAttr());
  auto newDoLoop = fir::DoLoopOp::create(
    opBuilder, 
    doLoop.getLoc(), 
    doLoop.getLowerBound(), 
    doLoop.getUpperBound(),
    doLoop.getStep(),
    doLoop.getUnordered().has_value()? doLoop.getUnordered().value(): false,
    /*finalCountValue*/ doLoop.getFinalValue().has_value(),
    /*ArgIters*/ {},
    /*reduceOperands*/ {},
    /*reduceAttrs=*/ {},
    filteredAttrs
  );
  doLoop.getInductionVar().replaceAllUsesWith(newDoLoop.getInductionVar());
  auto newBlock = newDoLoop.getBody(); 
  auto existingTerminator = newBlock->getTerminator();
  newBlock->getOperations().splice(
    Block::iterator(existingTerminator),
    doLoop.getBody()->getOperations(),
    doLoop.getBody()->getOperations().begin(),
    Block::iterator(doLoop.getBody()->getTerminator())
  );

  auto oldTerminator = cast<fir::ResultOp>(doLoop.getBody()->getTerminator());
  assert(oldTerminator.getNumOperands() == 1);
  assert(doLoop.getNumResults() == 1);
  if (!doLoop.getResult(0).use_empty()) {
    assert(buffer.StoreInst.has_value() &&
         "Loop result is used, but no backing store was found");
    assert(buffer.Mem &&
         "Loop result is used, but no backing memory was found"); 
    Value newResult;
    switch (*buffer.StoreInst) {
      case StoreOpType::FIR_STORE:
        opBuilder.setInsertionPoint(existingTerminator);
        fir::StoreOp::create(opBuilder, oldTerminator.getLoc(), oldTerminator.getOperand(0), buffer.Mem);
        opBuilder.setInsertionPointAfter(newDoLoop);
        newResult = fir::LoadOp::create(opBuilder, newDoLoop.getLoc(), buffer.Mem).getResult();
        break;
      case StoreOpType::MEMREF_STORE:
        opBuilder.setInsertionPoint(existingTerminator);
        memref::StoreOp::create(opBuilder, oldTerminator.getLoc(), oldTerminator.getOperand(0), buffer.Mem, {});
        opBuilder.setInsertionPointAfter(newDoLoop);
        newResult = memref::LoadOp::create(opBuilder, newDoLoop.getLoc(), buffer.Mem, {}).getResult();
        break;
    }
    doLoop.getResult(0).replaceAllUsesWith(newResult);
  }
  oldTerminator.erase();
  assert(doLoop.use_empty());
  doLoop.erase();
}

// Makes a loop with a constant negative step count up from 0, because flang's
// AffinePromotion computes wrong indices for negative steps. Example:
//  fir.do_loop %j = %c479 to %c0 step %c-1 { use(%j) }
// becomes
//  fir.do_loop %k = %c0 to %c479 step %c1 { %j = 479 - %k * 1; use(%j) }
static void normalizeNegativeStep(OpBuilder& opBuilder, fir::DoLoopOp doLoop) {
  auto step = getConstantIntValue(doLoop.getStep());
  if (!step || *step >= 0 || doLoop.getNumResults() > 0) {
    return;
  }

  auto loc = doLoop.getLoc();
  Value lb = doLoop.getLowerBound();
  opBuilder.setInsertionPoint(doLoop);
  Value zero = arith::ConstantIndexOp::create(opBuilder, loc, 0);
  Value one = arith::ConstantIndexOp::create(opBuilder, loc, 1);
  Value stride = arith::ConstantIndexOp::create(opBuilder, loc, -*step);
  // The upper bound is inclusive: last k = (lb - ub) floordiv stride, which is
  // negative when the loop does not run.
  Value range = arith::SubIOp::create(opBuilder, loc, lb, doLoop.getUpperBound());
  Value last = arith::FloorDivSIOp::create(opBuilder, loc, range, stride);
  doLoop.setLowerBound(zero);
  doLoop.setUpperBound(last);
  doLoop.setStep(one);

  opBuilder.setInsertionPointToStart(doLoop.getBody());
  Value k = doLoop.getInductionVar();
  auto offset = arith::MulIOp::create(opBuilder, loc, k, stride);
  Value iv = arith::SubIOp::create(opBuilder, loc, lb, offset);
  k.replaceAllUsesExcept(iv, offset);
}

// Splits an integer into a value and a constant: %16 - 1 -> {%16, -1}.
static std::pair<Value, int64_t> splitConstantOffset(Value value) {
  int64_t offset = 0;
  while (Operation *op = value.getDefiningOp()) {
    if (auto convertOp = dyn_cast<fir::ConvertOp>(op)) {
      if (!convertOp.getValue().getType().isIntOrIndex()) {
        break;
      }
      value = convertOp.getValue();
      continue;
    }
    if (!isa<arith::AddIOp, arith::SubIOp>(op)) {
      break;
    }
    auto constant = getConstantIntValue(op->getOperand(1));
    if (!constant) {
      break;
    }
    offset += isa<arith::AddIOp>(op) ? *constant : -*constant;
    value = op->getOperand(0);
  }
  return {value, offset};
}

// Makes a loop count from 0 if its bounds depend on an outer loop but its
// number of iterations does not. Example: `do k = i - 1, i + 1`
//  fir.do_loop %k = %i-1 to %i+1 step %c1 { use(%k) }
// becomes
//  fir.do_loop %n = %c0 to %c2 step %c1 { %k = %i-1 + %n; use(%k) }
static void normalizeShiftedBounds(OpBuilder &opBuilder, fir::DoLoopOp doLoop) {
  Value lb = doLoop.getLowerBound();
  auto [lbBase, lbOffset] = splitConstantOffset(lb);
  auto [ubBase, ubOffset] = splitConstantOffset(doLoop.getUpperBound());
  if (getConstantIntValue(lb) || lbBase != ubBase ||
      doLoop.getNumResults() > 0) {
    return;
  }

  auto loc = doLoop.getLoc();
  opBuilder.setInsertionPoint(doLoop);
  doLoop.setLowerBound(arith::ConstantIndexOp::create(opBuilder, loc, 0));
  doLoop.setUpperBound(
      arith::ConstantIndexOp::create(opBuilder, loc, ubOffset - lbOffset));
  opBuilder.setInsertionPointToStart(doLoop.getBody());
  Value n = doLoop.getInductionVar();
  auto k = arith::AddIOp::create(opBuilder, loc, lb, n);
  n.replaceAllUsesExcept(k, k);
}

struct CleanFIRLoopPass
    : public xla_jit::impl::CleanFIRLoopPassBase<CleanFIRLoopPass> {
  void runOnOperation() override {
    auto funcOp = getOperation();
    OpBuilder opBuilder(funcOp.getContext());
    
    llvm::SmallVector<fir::DoLoopOp> doLoops;
    funcOp.walk([&](fir::DoLoopOp doLoop){doLoops.push_back(doLoop);});    
    for (auto doLoop: doLoops) {
      if (doLoop.getNumRegionIterArgs() > 0) {
        assert(doLoop.getNumRegionIterArgs() == 1 && "Currently only deal with one iterarg");
        buffer = {};
        replaceIterArgs(opBuilder, doLoop);
        replaceLoopSignature(opBuilder, doLoop);
      }
    } 
    funcOp.walk([&](fir::DoLoopOp doLoop){normalizeNegativeStep(opBuilder, doLoop);});
    funcOp.walk([&](fir::DoLoopOp doLoop){normalizeShiftedBounds(opBuilder, doLoop);});
    // funcOp.dump();
  };
};
} // namespace
