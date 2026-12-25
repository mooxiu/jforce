#include "Passes.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "support/jit-attributes.h"

using namespace mlir;

namespace xla_jit {
#define GEN_PASS_DEF_DESCRIPTORARGSPASS
#include "transform/Passes.h.inc"
} // namespace xla_jit

// Allocatable, pointer and assumed-shape arrays are passed by descriptor. The
// runtime passes the data instead and tells the bounds in jit.array_bounds
// (lower bound and extent of each dim). This pass makes them explicit-shape
// arrays, so that no later pass sees a descriptor. e.g. for a(0:5,-1:3)
//   %arg1: !fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf64>>>>
//     {jit.array_bounds = array<i64: 0, 6, -1, 5>}
//   %6:2 = hlfir.declare %arg1 {allocatable}
//   %18 = fir.load %6#0
//   %21 = hlfir.designate %18 (%i, %j)
// becomes
//   %arg1: !fir.ref<!fir.array<6x5xf64>>
//   %5 = fir.shape_shift %c0, %c6, %c-1, %c5
//   %6:2 = hlfir.declare %arg1(%5)
//   %21 = hlfir.designate %6#0 (%i, %j)
namespace {

struct ArrayVar {
  hlfir::DeclareOp declareOp;
  llvm::SmallVector<Value> lowerBounds;
  llvm::SmallVector<Value> extents;
};

// Use the array instead of the descriptor value `box`.
static LogicalResult replaceBox(Value box, ArrayVar &var) {
  for (OpOperand &use : llvm::make_early_inc_range(box.getUses())) {
    if (auto dimsOp = dyn_cast<fir::BoxDimsOp>(use.getOwner())) {
      // size(a, 2), ubound(a, 2)
      APInt dim;
      if (!matchPattern(dimsOp.getDim(), m_ConstantInt(&dim)) ||
          !dimsOp.getByteStride().use_empty()) {
        return dimsOp.emitError("unsupported use of an array descriptor");
      }
      dimsOp.getLowerBound().replaceAllUsesWith(
          var.lowerBounds[dim.getZExtValue()]);
      dimsOp.getExtent().replaceAllUsesWith(var.extents[dim.getZExtValue()]);
      dimsOp.erase();
      continue;
    }
    if (auto addrOp = dyn_cast<fir::BoxAddrOp>(use.getOwner())) {
      OpBuilder builder(addrOp);
      addrOp.replaceAllUsesWith(
          fir::ConvertOp::create(builder, addrOp.getLoc(), addrOp.getType(),
                                 var.declareOp.getResult(1))
              .getResult());
      addrOp.erase();
      continue;
    }
    use.set(var.declareOp.getResult(0));
  }
  return success();
}

static LogicalResult replaceDescriptor(BlockArgument arg,
                                       llvm::ArrayRef<int64_t> bounds) {
  // An assumed-shape array is a box, an allocatable or pointer a reference to
  // a box.
  const bool isAssumedShape = isa<fir::BaseBoxType>(arg.getType());
  auto arrayTy =
      dyn_cast<fir::SequenceType>(fir::unwrapUntilSeqType(arg.getType()));
  if (!arrayTy || arrayTy.getDimension() * 2 != bounds.size()) {
    return emitError(arg.getLoc(), "expected the descriptor of an array: ")
           << arg.getType();
  }
  fir::SequenceType::Shape shape;
  for (unsigned dim = 0; dim < arrayTy.getDimension(); dim++) {
    shape.push_back(bounds[2 * dim + 1]);
  }
  arg.setType(fir::ReferenceType::get(
      fir::SequenceType::get(shape, arrayTy.getEleTy())));

  for (Operation *user : llvm::make_early_inc_range(arg.getUsers())) {
    auto oldDeclare = dyn_cast<hlfir::DeclareOp>(user);
    if (!oldDeclare) {
      return user->emitError("unsupported use of an array descriptor");
    }
    OpBuilder builder(oldDeclare);
    Location loc = oldDeclare.getLoc();
    ArrayVar var;
    llvm::SmallVector<Value> shapeShift;
    for (unsigned dim = 0; dim < arrayTy.getDimension(); dim++) {
      // The lower bounds of an assumed-shape array are not the ones of the
      // descriptor: 1, or what the declaration says, e.g. x(:,2:)
      Value lowerBound;
      if (isAssumedShape && oldDeclare.getShape()) {
        auto shiftOp = oldDeclare.getShape().getDefiningOp<fir::ShiftOp>();
        if (!shiftOp) {
          return oldDeclare.emitError("expected a fir.shift");
        }
        lowerBound = shiftOp.getOrigins()[dim];
      } else {
        lowerBound = arith::ConstantIndexOp::create(
            builder, loc, isAssumedShape ? 1 : bounds[2 * dim]);
      }
      var.lowerBounds.push_back(lowerBound);
      var.extents.push_back(
          arith::ConstantIndexOp::create(builder, loc, bounds[2 * dim + 1]));
      shapeShift.append({var.lowerBounds.back(), var.extents.back()});
    }
    Value shapeOp;
    if (llvm::all_of(var.lowerBounds,
                     [](Value lb) { return matchPattern(lb, m_One()); })) {
      shapeOp = fir::ShapeOp::create(builder, loc, var.extents);
    } else {
      shapeOp = fir::ShapeShiftOp::create(
          builder, loc,
          fir::ShapeShiftType::get(builder.getContext(),
                                   arrayTy.getDimension()),
          shapeShift);
    }
    var.declareOp = hlfir::DeclareOp::create(builder, loc, arg,
                                             oldDeclare.getUniqName(), shapeOp);

    for (Value result : oldDeclare->getResults()) {
      if (isAssumedShape) {
        if (failed(replaceBox(result, var))) {
          return failure();
        }
        continue;
      }
      for (Operation *slotUser :
           llvm::make_early_inc_range(result.getUsers())) {
        auto loadOp = dyn_cast<fir::LoadOp>(slotUser);
        if (!loadOp) {
          // e.g. allocate(a) or p => q in the kernel
          return slotUser->emitError("unsupported use of an array descriptor");
        }
        if (failed(replaceBox(loadOp.getResult(), var))) {
          return failure();
        }
        loadOp.erase();
      }
    }
    oldDeclare.erase();
  }
  return success();
}

struct DescriptorArgsPass
    : public xla_jit::impl::DescriptorArgsPassBase<DescriptorArgsPass> {
  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    for (BlockArgument arg : funcOp.getArguments()) {
      auto bounds = funcOp.getArgAttrOfType<DenseI64ArrayAttr>(
          arg.getArgNumber(), JIT_ARRAY_BOUNDS_ATTR_NAME);
      if (!bounds) {
        continue;
      }
      if (failed(replaceDescriptor(arg, bounds.asArrayRef()))) {
        return signalPassFailure();
      }
      funcOp.removeArgAttr(arg.getArgNumber(), JIT_ARRAY_BOUNDS_ATTR_NAME);
    }
    funcOp.setFunctionType(
        FunctionType::get(funcOp.getContext(), funcOp.front().getArgumentTypes(),
                          funcOp.getResultTypes()));
  }
};
} // namespace
