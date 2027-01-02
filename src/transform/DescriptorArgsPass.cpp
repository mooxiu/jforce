#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "support/jit-attributes.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Casting.h"
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

using namespace mlir;

namespace xla_jit {
#define GEN_PASS_DEF_DESCRIPTORARGSPASS
#include "transform/Passes.h.inc"
} // namespace xla_jit

namespace {

struct DescriptorArgsPass
    : public xla_jit::impl::DescriptorArgsPassBase<DescriptorArgsPass> {

  // Before:
  // ```
  // %12 = fir.shape_shift %c0, %c6, %c-1, %c5
  // %13:2 = hlfir.declare %arg2(%12)
  // %36:3 = fir.box_dims %13#0, %c1
  // %37 = fir.convert %36#1
  // ```
  //
  // After: (directly use the constant as we already know)
  // ```
  // %12 = fir.shape_shift %c0, %c6, %c-1, %c5
  // %13:2 = hlfir.declare %arg2(%12)
  // %36 = fir.convert %c5
  // ```
  LogicalResult replaceBox(Value box, Value array,
                           llvm::ArrayRef<Value> shapeShifts) {
    for (Operation *user : llvm::make_early_inc_range(box.getUsers())) {
      auto dimsOp = llvm::dyn_cast<fir::BoxDimsOp>(user);
      if (!dimsOp) {
        continue;
      }
      std::optional<int64_t> dim = getConstantIntValue(dimsOp.getDim());
      if (!dim || !dimsOp.getByteStride().use_empty()) {
        return dimsOp.emitError("unsupported usage of an array descriptor");
      }
      dimsOp.getLowerBound().replaceAllUsesWith(shapeShifts[2 * dim.value()]);
      dimsOp.getExtent().replaceAllUsesWith(shapeShifts[2 * dim.value() + 1]);
      assert(dimsOp.getByteStride().getUsers().empty());
      dimsOp.erase();
    }
    box.replaceAllUsesWith(array);
    return success();
  }

  // Before: (situation 1: descriptor is allocatable)
  // ```
  // func.func @kernel(%a: !fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf64>>>>
  //                     {jit.array_bounds = array<i64: 0, 6, -1, 5>}, ...)
  //   %0:2 = hlfir.declare %a {allocatable}
  //   %1 = fir.load %0#0
  //   %2 = hlfir.designate %1 (%i, %j)
  // ```
  //
  // Before: (situation 2: descirptor is not allocated)
  // ```
  // %arg2: !fir.box<!fir.array<?x?xf64>> {jit.array_bounds = array<i64: 1, 6,
  // 2, 5>} %14 = fir.shift %c1, %c2 %15:2 = hlfir.declare %arg2(%14) %47 =
  // hlfir.designate %15#0 (%i, %j)
  // ```
  //
  //
  // After:
  // ```
  // func.func @kernel(%a: !fir.ref<!fir.array<6x5xf64>>, ...)
  //   %s = fir.shape_shift %c0, %c6, %c-1, %c5
  //   %d:2 = hlfir.declare %a(%s)
  //   %2 = hlfir.designate %d#0 (%i, %j)
  // ```
  LogicalResult replaceDescriptor(OpBuilder &opBuilder, BlockArgument arg,
                                  llvm::ArrayRef<int64_t> bounds) {
    auto arrayTy = llvm::dyn_cast<fir::SequenceType>(
        fir::unwrapUntilSeqType(arg.getType()));
    // the data of the bounds is like:
    // {dim_0-lb, dim_0-size, dim_1-lb, dim_1-size, ...}
    fir::SequenceType::Shape shape;
    for (size_t i = 1; i < bounds.size(); i += 2) {
      shape.push_back(bounds[i]);
    }
    const bool isAssumedShape = llvm::isa<fir::BaseBoxType>(arg.getType());
    arg.setType(fir::ReferenceType::get(
        fir::SequenceType::get(shape, arrayTy.getEleTy())));

    for (Operation *user : llvm::make_early_inc_range(arg.getUsers())) {
      auto oldDeclareOp = llvm::dyn_cast<hlfir::DeclareOp>(user);
      if (!oldDeclareOp) {
        return user->emitError("unsupported usage of an array descriptor");
      }
      opBuilder.setInsertionPoint(oldDeclareOp);

      auto loc = oldDeclareOp.getLoc();
      llvm::SmallVector<Value> shapeShifts;
      llvm::for_each(bounds, [&](auto bound) {
        shapeShifts.push_back(
            arith::ConstantIndexOp::create(opBuilder, loc, bound));
      });
      auto ssOp = fir::ShapeShiftOp::create(
          opBuilder, loc,
          fir::ShapeShiftType::get(opBuilder.getContext(), shape.size()),
          shapeShifts);
      auto newDeclareOp = hlfir::DeclareOp::create(
          opBuilder, loc, arg, oldDeclareOp.getUniqName(), ssOp);

      for (Value res : oldDeclareOp.getResults()) {
        if (isAssumedShape) {
          // res is the box itself, there is no fir.load
          if (failed(replaceBox(res, newDeclareOp.getResult(0), shapeShifts))) {
            return failure();
          }

          // The descriptor of an optional x(:) can have other lower bounds.
          if (isAssumedShape &&
              llvm::cast<fir::FortranVariableOpInterface>(*oldDeclareOp)
                  .isOptional()) {
            return oldDeclareOp.emitError("unsupported optional array");
          }
          continue;
        }

        for (Operation *resUser : llvm::make_early_inc_range(res.getUsers())) {
          auto loadOp = llvm::dyn_cast<fir::LoadOp>(resUser);
          if (!loadOp) {
            return resUser->emitError(
                "unsupported usage of an array descriptor");
          }
          // result of loadOp is a box
          assert(llvm::isa<fir::BoxType>(loadOp.getResult().getType()));
          if (failed(replaceBox(loadOp.getResult(), newDeclareOp.getResult(0),
                                shapeShifts))) {
            return failure();
          }
          loadOp.erase();
        }
      }
      oldDeclareOp.erase();
    }
    return success();
  }

  void runOnOperation() override {
    auto funcOp = getOperation();
    OpBuilder opBuilder(funcOp.getContext());

    for (BlockArgument arg : funcOp.getArguments()) {
      unsigned argIdx = arg.getArgNumber();
      auto descAttr = funcOp.getArgAttrOfType<DenseI64ArrayAttr>(
          argIdx, JIT_DESCRIPTOR_NAME);
      if (!descAttr) {
        continue;
      }
      if (failed(replaceDescriptor(opBuilder, arg, descAttr.asArrayRef()))) {
        return signalPassFailure();
      }
      funcOp.removeArgAttr(argIdx, JIT_DESCRIPTOR_NAME);
    }

    // arg types are updated, need to update the type of the whole funcOp
    funcOp.setFunctionType(FunctionType::get(funcOp.getContext(),
                                             funcOp.front().getArgumentTypes(),
                                             funcOp.getResultTypes()));
  };
};
} // namespace
