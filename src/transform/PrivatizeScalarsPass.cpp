#include "Passes.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace xla_jit {
#define GEN_PASS_DEF_PRIVATIZESCALARSPASS
#include "transform/Passes.h.inc"
} // namespace xla_jit

// A scalar that is private in an omp.parallel region has one copy per thread:
//   !$omp parallel
//   !$omp do
//   do j = 1, m
//     do i = 1, n       ! i is private, as the variable of a sequential loop
// flang has flattened omp.parallel, so this copy is now an alloca in front of
// the scf.parallel, and looks like a variable that all iterations share:
//   %10 = fir.alloca i32
//   scf.parallel (%j) = ... {
//     fir.do_loop %i = ... { fir.store %i to %10; ... fir.load %10 ... }
//   }
// Give every iteration its own copy. This is legal if an iteration never reads
// the variable before it writes it. The value after the loop does not matter:
// it is the one of any thread.
namespace {

// The loads and stores of `alloca` in `loop`. Fails if there is another use.
static LogicalResult collectAccesses(fir::AllocaOp alloca,
                                     scf::ParallelOp loop,
                                     llvm::SmallVectorImpl<fir::LoadOp> &loads,
                                     llvm::SmallVectorImpl<fir::StoreOp> &stores) {
  llvm::SmallVector<Value> addresses = {alloca.getResult()};
  while (!addresses.empty()) {
    Value address = addresses.pop_back_val();
    for (Operation *user : address.getUsers()) {
      if (auto declareOp = dyn_cast<fir::DeclareOp>(user)) {
        addresses.push_back(declareOp.getResult());
        continue;
      }
      if (!loop->isProperAncestor(user)) {
        continue;
      }
      auto storeOp = dyn_cast<fir::StoreOp>(user);
      if (auto loadOp = dyn_cast<fir::LoadOp>(user)) {
        loads.push_back(loadOp);
      } else if (storeOp && storeOp.getMemref() == address) {
        stores.push_back(storeOp);
      } else {
        return failure();
      }
    }
  }
  return success();
}

struct PrivatizeScalarsPass
    : public xla_jit::impl::PrivatizeScalarsPassBase<PrivatizeScalarsPass> {
  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    llvm::SmallVector<fir::AllocaOp> allocas;
    funcOp.walk([&](fir::AllocaOp alloca) {
      if (alloca.getInType().isIntOrIndexOrFloat()) {
        allocas.push_back(alloca);
      }
    });
    DominanceInfo dominance(funcOp);
    funcOp.walk([&](scf::ParallelOp loop) {
      for (fir::AllocaOp alloca : allocas) {
        llvm::SmallVector<fir::LoadOp> loads;
        llvm::SmallVector<fir::StoreOp> stores;
        if (loop->isAncestor(alloca) ||
            failed(collectAccesses(alloca, loop, loads, stores)) ||
            stores.empty()) {
          continue;
        }
        bool readsOldValue = llvm::any_of(loads, [&](fir::LoadOp loadOp) {
          return llvm::none_of(stores, [&](fir::StoreOp storeOp) {
            return dominance.properlyDominates(storeOp, loadOp);
          });
        });
        if (readsOldValue) {
          continue;
        }
        OpBuilder builder = OpBuilder::atBlockBegin(loop.getBody());
        auto copy = fir::AllocaOp::create(builder, alloca.getLoc(),
                                          alloca.getInType());
        for (fir::LoadOp loadOp : loads) {
          loadOp.getMemrefMutable().assign(copy.getResult());
        }
        for (fir::StoreOp storeOp : stores) {
          storeOp.getMemrefMutable().assign(copy.getResult());
        }
      }
    });
  }
};
} // namespace
