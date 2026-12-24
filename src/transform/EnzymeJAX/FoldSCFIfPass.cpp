//===- FoldSCFIf.cc - Fold scf.if into select --------------C++-===//

// #include "mlir/Conversion/Polymer/Transforms/FoldSCFIf.h"

#include "flang/Optimizer/Dialect/FIROps.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/AffineStructures.h"
#include "mlir/Dialect/Affine/Analysis/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/IR/AffineValueMap.h"
// #include "mlir/Dialect/Affine/Passes.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/IR/Module.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"

using namespace mlir;

namespace xla_jit {
#define GEN_PASS_DEF_FOLDSCFIFPASS
#include "transform/Passes.h.inc"
} // namespace xla_jit

#define DEBUG_TYPE "fold-scf-if"

// Two fir.convert of the same array are the same memory.
static Value getBase(Value memref) {
  while (auto convertOp = memref.getDefiningOp<fir::ConvertOp>()) {
    memref = convertOp.getValue();
  }
  return memref;
}

// True if op, or an op nested in it, uses the memory of `base`.
static bool accesses(Operation &op, Value base) {
  return op
      .walk([&](Operation *inner) {
        return llvm::any_of(inner->getOperands(),
                            [&](Value v) { return getBase(v) == base; })
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      })
      .wasInterrupted();
}

// True if every store of the block can move behind the if.
static bool canLiftStores(Block *block) {
  for (Operation &op : block->getOperations()) {
    // The indices should be defined above the current block.
    ValueRange indices;
    if (auto storeOp = dyn_cast<mlir::affine::AffineStoreOp>(op)) {
      indices = storeOp.getMapOperands();
    } else if (auto storeOp = dyn_cast<memref::StoreOp>(op)) {
      indices = storeOp.getIndices();
    } else {
      continue;
    }
    if (llvm::any_of(indices, [&](mlir::Value operand) {
          return operand.getParentBlock() == block;
        })) {
      return false;
    }
    // Nothing in the block may use the memory after the store, e.g.
    //   r = 0; do k = 1, 3; r = r + x(k); end do
    Value base = getBase(op.getOperand(1));
    for (Operation *next = op.getNextNode(); next; next = next->getNextNode()) {
      if (accesses(*next, base)) {
        return false;
      }
    }
  }
  return true;
}

// True if the block can run when the condition is false.
static bool onlyReads(Block *block) {
  return !block
              ->walk([](Operation *op) {
                if (op->hasTrait<OpTrait::HasRecursiveMemoryEffects>()) {
                  return WalkResult::advance();
                }
                auto effects = dyn_cast<MemoryEffectOpInterface>(op);
                if (!effects || (!effects.hasNoEffect() &&
                                 !effects.onlyHasEffect<MemoryEffects::Read>())) {
                  return WalkResult::interrupt();
                }
                return WalkResult::advance();
              })
              .wasInterrupted();
}

/// ---------------------- LiftStoreOps ------------------------------

namespace {
struct MemRefStoreInfo {
  unsigned index;
  mlir::Type type;
  Operation *source;
  SmallVector<mlir::Value> operands;
};
} // namespace

// Add the stores of the block to storeInfo. Fails if the memory already has an
// entry with other indices.
static LogicalResult
getMemRefStoreInfo(Block *block,
                   llvm::MapVector<mlir::Value, MemRefStoreInfo> &storeInfo) {
  for (Operation &op : block->getOperations())
    if (isa<memref::StoreOp, mlir::affine::AffineStoreOp>(op)) {
      Value base = getBase(op.getOperand(1));
      auto it = storeInfo.find(base);
      if (it != storeInfo.end()) {
        // Same kind of store, same operands but for the value, same affine map.
        Operation *other = it->second.source;
        if (op.getName() != other->getName() ||
            op.getAttrDictionary() != other->getAttrDictionary() ||
            op.getOperands().drop_front(2) !=
                other->getOperands().drop_front(2)) {
          return failure();
        }
        continue;
      }
      MemRefStoreInfo info;
      info.index = storeInfo.size();
      info.type = op.getOperand(0).getType();
      info.source = &op;

      if (auto storeOp = dyn_cast<memref::StoreOp>(op))
        info.operands = storeOp.getIndices();
      else if (auto storeOp = dyn_cast<mlir::affine::AffineStoreOp>(op))
        info.operands = storeOp.getMapOperands();

      storeInfo[base] = info;
    }
  return success();
}

static LogicalResult liftStoreOps(scf::IfOp ifOp, func::FuncOp f,
                                  OpBuilder &b) {

  Location loc = ifOp.getLoc();
  llvm::MapVector<Value, MemRefStoreInfo> storeInfo;
  if (failed(getMemRefStoreInfo(ifOp.thenBlock(), storeInfo))) {
    return failure();
  }
  if (ifOp.elseBlock() &&
      failed(getMemRefStoreInfo(ifOp.elseBlock(), storeInfo))) {
    return failure();
  }

  SmallVector<Type> storeTypes(storeInfo.size());
  for (auto &info : storeInfo)
    storeTypes[info.second.index] = info.second.type;

  // No need to process further.
  if (storeInfo.empty())
    return failure();

  OpBuilder::InsertionGuard g(b);
  b.setInsertionPointAfter(ifOp);

  SmallVector<Type> resultTypes(ifOp.getResultTypes());
  resultTypes.append(storeTypes);

  scf::IfOp newIfOp = b.create<scf::IfOp>(loc, resultTypes, ifOp.getCondition(),
                                          /*withElseRegion=*/true);

  unsigned numExistingResults = ifOp.getNumResults();
  // source is null for an if without else (e.g. Fortran `IF (c) x = y`).
  auto cloneBlock = [&](Block *target, Block *source) {
    IRMapping vmap;
    SmallVector<mlir::Value> results(numExistingResults + storeInfo.size());

    OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(target);

    if (source) {
      for (Operation &op : source->getOperations()) {
        if (isa<memref::StoreOp, mlir::affine::AffineStoreOp>(op)) {
          results[storeInfo[getBase(op.getOperand(1))].index +
                  numExistingResults] = vmap.lookupOrDefault(op.getOperand(0));
        } else if (!isa<scf::YieldOp>(op)) {
          b.clone(op, vmap);
        }
      }
      for (auto operand :
           llvm::enumerate(source->getTerminator()->getOperands()))
        results[operand.index()] = vmap.lookupOrDefault(operand.value());
    }

    // Memory that only the other block stores to keeps its value: yield a load
    // of it. The indices are defined above the if (see canLiftStores).
    for (auto &[base, info] : storeInfo) {
      Value &result = results[info.index + numExistingResults];
      if (result) {
        continue;
      }
      Value memref = info.source->getOperand(1);
      if (auto storeOp = dyn_cast<mlir::affine::AffineStoreOp>(info.source)) {
        result = b.create<mlir::affine::AffineLoadOp>(
            loc, memref, storeOp.getAffineMap(), info.operands);
      } else {
        result = b.create<memref::LoadOp>(loc, memref, info.operands);
      }
    }

    b.create<scf::YieldOp>(loc, results);
  };

  cloneBlock(newIfOp.thenBlock(), ifOp.thenBlock());
  cloneBlock(newIfOp.elseBlock(), ifOp.elseBlock());
  // The results of the old if come first in the new one.
  for (unsigned i = 0; i < numExistingResults; ++i) {
    ifOp.getResult(i).replaceAllUsesWith(newIfOp.getResult(i));
  }

  b.setInsertionPointAfter(newIfOp);

  for (auto &p : storeInfo) {
    const MemRefStoreInfo &info = p.second;
    Value memref = info.source->getOperand(1);

    if (auto storeOp = dyn_cast<mlir::affine::AffineStoreOp>(info.source))
      b.create<mlir::affine::AffineStoreOp>(
          loc, newIfOp.getResult(ifOp.getNumResults() + info.index), memref,
          storeOp.getAffineMap(), info.operands);
    else if (auto storeOp = dyn_cast<memref::StoreOp>(info.source))
      b.create<memref::StoreOp>(
          loc, newIfOp.getResult(ifOp.getNumResults() + info.index), memref,
          info.operands);
  }

  ifOp.erase();

  return success();
}

static bool processLiftStoreOps(func::FuncOp f, OpBuilder &b) {
  bool changed = false;

  f.walk([&](scf::IfOp ifOp) {
    if (!canLiftStores(ifOp.thenBlock()) ||
        (ifOp.elseBlock() && !canLiftStores(ifOp.elseBlock())))
      return;
    if (failed(liftStoreOps(ifOp, f, b)))
      return;

    changed = true;
  });

  return changed;
}

/// ---------------------- FoldSCFIf ----------------------------------

static bool foldSCFIf(scf::IfOp ifOp, func::FuncOp f, OpBuilder &b) {
  Location loc = ifOp.getLoc();

  LLVM_DEBUG(llvm::dbgs() << "Working on ifOp: " << ifOp << "\n\n");

  // Both blocks will run, whatever the condition is.
  if (!onlyReads(ifOp.thenBlock()) ||
      (ifOp.elseBlock() && !onlyReads(ifOp.elseBlock())))
    return false;

  OpBuilder::InsertionGuard g(b);
  b.setInsertionPointAfter(ifOp);

  SmallVector<Value> thenResults, elseResults;

  auto cloneAfter = [&](Block *block, SmallVectorImpl<Value> &results) {
    IRMapping vmap;
    for (Operation &op : block->getOperations()) {
      if (auto yieldOp = dyn_cast<scf::YieldOp>(op))
        for (Value result : yieldOp.getOperands())
          results.push_back(vmap.contains(result) ? vmap.lookup(result)
                                                  : result);
      else
        b.clone(op, vmap);
    }
  };

  cloneAfter(ifOp.thenBlock(), thenResults);

  // Only an if op can have results when an else block is present.
  if (ifOp.elseBlock()) {
    cloneAfter(ifOp.elseBlock(), elseResults);

    for (auto ifResult : llvm::enumerate(ifOp.getResults())) {
      Value newResult = b.create<arith::SelectOp>(
          loc, ifOp.getCondition(), thenResults[ifResult.index()],
          elseResults[ifResult.index()]);
      ifResult.value().replaceAllUsesWith(newResult);
    }
  }

  ifOp.erase();
  return true;
}

/// Return true if anything changed.
static bool process(func::FuncOp f, OpBuilder &b) {
  bool changed = false;

  f.walk([&](scf::IfOp ifOp) {
    /// TODO: add verification.
    if (changed)
      return;

    changed = foldSCFIf(ifOp, f, b);
    ;
  });

  return changed;
}

struct FoldSCFIfPass
    : public xla_jit::impl::FoldSCFIfPassBase<FoldSCFIfPass> {
  void runOnOperation() override {
    auto funcOp = getOperation();
    auto ctx = getOperation()->getContext();
    IRRewriter rewriter(funcOp.getContext());
    processLiftStoreOps(funcOp, rewriter);
    // process() folds one scf.if.
    while (process(funcOp, rewriter)) {
    }
    return;
  }
};
