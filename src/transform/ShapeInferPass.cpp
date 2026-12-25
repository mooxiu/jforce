#include "../support/profiler.h"
#include "../support/utilities.h"
#include "Passes.h"
#include "Utils.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"
#include "support/jit-attributes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <memory>

using namespace mlir;

namespace xla_jit {
#define GEN_PASS_DEF_SHAPEINFERPASS
#include "transform/Passes.h.inc"
} // namespace xla_jit

namespace {

static std::optional<int64_t> getConstInt(Value val) {
  if (auto convertOp = val.getDefiningOp<fir::ConvertOp>()) {
    val = convertOp.getValue();
  }
  APInt intVal;
  if (matchPattern(val, m_ConstantInt(&intVal))) {
    return intVal.getSExtValue();
  }
  return std::nullopt;
}

// Values of a constant array constructor. flang lowers [420, 93] to a
// temporary filled element by element:
//   %8 = fir.allocmem !fir.array<2xi32>
//   %10:2 = hlfir.declare %8(%9)
//   hlfir.assign %c420 to (hlfir.designate %10#0 (%c1))
//   hlfir.assign %c93 to (hlfir.designate %10#0 (%c2))
//   %17 = hlfir.as_expr %10#0 move %true
// Returns {420, 93} for %17.
static llvm::SmallVector<int64_t> getConstArrayCtor(Value arrayCtor) {
  auto exprTy = llvm::cast<hlfir::ExprType>(arrayCtor.getType());
  assert(exprTy.getRank() == 1 && !isDynamicShape(exprTy) &&
         "Array constructor should be a static 1-D array");
  llvm::SmallVector<int64_t> values(exprTy.getShape()[0], ShapedType::kDynamic);

  auto asExprOp = arrayCtor.getDefiningOp<hlfir::AsExprOp>();
  assert(asExprOp && "Expect an array constructor");
  auto declareOp = asExprOp.getVar().getDefiningOp<hlfir::DeclareOp>();
  assert(declareOp && "Expect an array constructor");
  for (Value var : declareOp->getResults()) {
    for (Operation *user : var.getUsers()) {
      auto designateOp = llvm::dyn_cast<hlfir::DesignateOp>(user);
      if (!designateOp) {
        continue;
      }
      assert(designateOp.getIndices().size() == 1);
      std::optional<int64_t> idx = getConstInt(designateOp.getIndices()[0]);
      assert(idx && "Array constructor index should be constant");
      for (Operation *elemUser : designateOp->getUsers()) {
        if (auto assignOp = llvm::dyn_cast<hlfir::AssignOp>(elemUser)) {
          std::optional<int64_t> val = getConstInt(assignOp.getRhs());
          assert(val && "Array constructor value should be constant");
          values[*idx - 1] = *val;
        }
      }
    }
  }
  assert(llvm::none_of(values,
                       [](int64_t v) { return v == ShapedType::kDynamic; }) &&
         "Every element of the array constructor should be assigned");
  return values;
}

struct ShapeInferPass
    : public xla_jit::impl::ShapeInferPassBase<ShapeInferPass> {
  llvm::DenseMap<Value, llvm::SmallVector<int64_t>> sliceShiftMap;

  // Not a roboust transformation but works for now.
  void shapeInferenceInternal(OpBuilder opBuilder, func::FuncOp funcOp) {
    // mapping from value to shape (a vector of each dimension)
    llvm::DenseMap<Value, llvm::SmallVector<int64_t>> shapeMap;
    // tracking shape constant
    llvm::DenseMap<Value, int64_t> constTrackingMap;

    funcOp.walk([&](Operation *op) {
      llvm::TypeSwitch<Operation *>(op)
          .Case<arith::ConstantOp>([&](arith::ConstantOp cop) {
            auto intAttr = llvm::dyn_cast<mlir::IntegerAttr>(cop.getValue());
            if (intAttr) {
              constTrackingMap.insert(
                  std::pair<Value, int64_t>(cop.getResult(), intAttr.getInt()));
            }
          })
          .Case<fir::ShapeOp>([&](fir::ShapeOp sop) {
            // %0 = fir.shape %c1000, %c1000 : (index, index) -> !fir.shape<2>
            llvm::SmallVector<int64_t> sizes; // {1000, 1000} in this example
            sizes.reserve(sop.getNumOperands());
            for (int i = 0; i < sop.getNumOperands(); i++) {
              auto opr = sop.getOperand(i);
              assert(constTrackingMap.contains(opr) &&
                     "Operand static value should be known!");
              sizes.push_back(constTrackingMap.at(opr));
            }
            shapeMap.insert(
                std::pair(sop.getResult(), sizes)); // %0 -> {1000, 1000}
          })
          .Case<fir::ShapeShiftOp>([&](fir::ShapeShiftOp ssOp) {
            // In Fortran, the idx can start from any number, often we have
            // shapeShiftOp %10 = fir.shape_shift %c-1, %c964, %c-1, %c965 :
            // (index, index, index, index) -> !fir.shapeshift<2> The shape is
            // rank=2:
            // - first rank: lower bound: %c-1, len: %c964
            // - second rank: lower bound: %c-1, len: %c965
            //
            // TODO: the lower bound should also be stored for later usage: for
            // example, when translating from `hlfir::desinateOp` to
            // `stablehlo::slicingOp`
            llvm::SmallVector<int64_t> shapeSizes;
            llvm::SmallVector<int64_t> shapeShifts;
            assert(ssOp.getNumOperands() % 2 == 0 &&
                   "ShapeShift should have even number of operands!");
            shapeSizes.reserve(ssOp.getNumOperands() / 2);

            for (int i = 0; i < ssOp.getNumOperands(); i++) {
              auto opr = ssOp.getOperand(i);
              assert(constTrackingMap.contains(opr) &&
                     "Operand static value of shapeShift should be known!");
              if (i % 2 == 0) {
                auto idxLowerBound = constTrackingMap.at(opr);
                shapeShifts.push_back(idxLowerBound);
              } else {
                auto dimSize = constTrackingMap.at(opr);
                shapeSizes.push_back(dimSize);
              }
            }
            shapeMap.insert(std::pair(ssOp.getResult(),
                                      shapeSizes)); // %10 -> {%c964, %c965}
            sliceShiftMap.insert(std::pair(ssOp.getResult(),
                                           shapeShifts)); // %10 -> {%c-1, %c-1}
          })
          .Case<hlfir::DeclareOp>([&](hlfir::DeclareOp dop) {
            // Example: %1:2 = hlfir.declare %arg0(%0) {uniq_name =
            // "_QFFcoexecute_aEz"} : (!fir.ref<!fir.array<?x?xf64>>,
            // !fir.shape<2>) -> (!fir.box<!fir.array<?x?xf64>>,
            // !fir.ref<!fir.array<?x?xf64>>)
            //
            // Expect:
            // %1:2 = hlfir.declare
            // %arg0(%0) {uniq_name = "_QFFcoexecute_aEz"} :
            // (!fir.ref<!fir.array<1000x1000xf64>>, !fir.shape<2>) ->
            // (!fir.box<!fir.array<1000x1000xf64>>,
            // !fir.ref<!fir.array<1000x1000xf64>>)
            if (isDynamicShape(dop.getResult(0).getType())) {
              assert(shapeMap.contains(dop.getShape()) &&
                     "The shape of the declareOp has not been added!!!!");
              auto staticShape = shapeMap.at(dop.getShape());

              // propagate the shape of the results
              for (int i = 0; i < dop.getNumResults(); i++) {
                shapeMap.insert(std::pair(dop.getResult(i), staticShape));
              }
              shapeMap.insert(std::pair(dop.getMemref(), staticShape));

              // Insert the new declareOp
              opBuilder.setInsertionPoint(dop);
              Type refType =
                  convertToStaticShape(dop.getResult(1).getType(), staticShape);
              Type varType = hlfir::DeclareOp::getHLFIRVariableType(
                  refType,
                  llvm::isa<fir::ShapeShiftType>(dop.getShape().getType()));
              auto ndop = hlfir::DeclareOp::create(
                  opBuilder, dop.getLoc(), varType, refType, dop.getMemref(),
                  dop.getShape(), dop.getTypeparams(), dop.getDummyScope(),
                  dop.getStorage(), dop.getStorageOffsetAttr(),
                  dop.getUniqNameAttr(), dop.getFortranAttrsAttr(),
                  dop.getDataAttrAttr(), dop.getSkipReboxAttr(), nullptr);
              dop.replaceAllUsesWith(ndop.getResults());
              dop.erase();
            }
          })
          .Case<fir::AllocaOp>([&](fir::AllocaOp allocaOp) {
            if (isDynamicShape(allocaOp.getResult().getType())) {
              llvm::SmallVector<int64_t> staticShape;
              auto shapeOperands = allocaOp.getShape();
              staticShape.reserve(shapeOperands.size());

              for (auto opr : shapeOperands) {
                assert(constTrackingMap.contains(opr) &&
                       "Operand static value for allocaOp should be known!");
                staticShape.push_back(constTrackingMap.at(opr));
              }

              shapeMap.insert(std::pair(allocaOp.getResult(), staticShape));

              Type newInType =
                  convertToStaticShape(allocaOp.getInType(), staticShape);

              opBuilder.setInsertionPoint(allocaOp);
              auto staticAllocaOp = fir::AllocaOp::create(
                  opBuilder, allocaOp.getLoc(), newInType,
                  allocaOp.getUniqName().value_or(""),
                  allocaOp.getBindcName().value_or(""), allocaOp.getPinned(),
                  allocaOp.getTypeparams(), ValueRange{});

              allocaOp.replaceAllUsesWith(staticAllocaOp.getResult());
              allocaOp.erase();
            }
          })
          .Case<hlfir::DesignateOp>([&](hlfir::DesignateOp dop) {
            // %5 = hlfir.designate %3#0 (%c1:%c5:%c1)  shape %4 :
            // (!fir.box<!fir.array<?xf64>>, index, index, index, !fir.shape<1>)
            // -> !fir.box<!fir.array<?xf64>> In the above example, it creates a
            // part-ref of %3#0, with starting index %c1, end index %c5 and
            // stride %c1 in such case, the shape will be different But it can
            // also be something a simple form, referring just a single value of
            // it: example: %451 = "hlfir.designate"(%447#0, %arg9)
            if (isDynamicShape(dop.getResult().getType())) {
              auto shapeVal = dop.getShape();
              auto it = shapeMap.find(shapeVal);
              assert(it != shapeMap.end());
              auto shapeInfo = it->getSecond();
              opBuilder.setInsertionPoint(dop);
              auto neoDop = hlfir::DesignateOp::create(
                  opBuilder, dop.getLoc(),
                  convertToStaticShape(dop.getResult().getType(), shapeInfo),
                  dop.getMemref(), dop.getComponentAttr(),
                  dop.getComponentShape(), dop.getIndices(),
                  dop.getIsTripletAttr(), dop.getSubstring(),
                  dop.getComplexPartAttr(), dop.getShape(), dop.getTypeparams(),
                  dop.getFortranAttrsAttr());
              dop.replaceAllUsesWith(neoDop.getResult());
              dop.erase();
            }
          })
          .Case<hlfir::ElementalOp>([&](hlfir::ElementalOp eop) {
            // Example: %6 = hlfir.elemental %0 unordered : (!fir.shape<2>) ->
            // !hlfir.expr<?x?xf64> { static ElementalOp
            // create(::mlir::OpBuilder &builder, ::mlir::Location location,
            // mlir::Type result_type, mlir::Value shape, mlir::Value mold = {},
            // mlir::ValueRange typeparams = {}, bool isUnordered = false);
            if (isDynamicShape(eop.getResult().getType()) &&
                !isDynamicShape(eop.getShape().getType())) {
              assert(shapeMap.contains(eop.getShape()) &&
                     "The shape of the elementalOp should be known");
              auto oldResType = eop.getResult().getType();
              auto newResType =
                  convertToStaticShape(oldResType, shapeMap.at(eop.getShape()));
              opBuilder.setInsertionPoint(eop);
              auto neop = hlfir::ElementalOp::create(
                  opBuilder, funcOp.getLoc(), newResType, eop.getShape(),
                  eop.getMold(), eop.getTypeparams(), eop.isOrdered());
              shapeMap.insert(
                  std::pair(neop.getResult(), shapeMap.at(eop.getShape())));
              neop.getRegion().takeBody(eop.getRegion());
              eop.replaceAllUsesWith(neop.getResult());
              eop.erase();
            }
          })
          .Case<hlfir::MatmulOp>([&](hlfir::MatmulOp matmulOp) {
            auto res = matmulOp.getResult();
            if (!isDynamicShape(res.getType())) {
              return;
            }
            assert(!isDynamicShape(matmulOp.getLhs().getType()));
            assert(!isDynamicShape(matmulOp.getRhs().getType()));
            auto lhsTy = matmulOp.getLhs().getType();
            auto lhsTyInfo = inspectTypeInfo(lhsTy);
            auto rhsTy = matmulOp.getRhs().getType();
            auto rhsTyInfo = inspectTypeInfo(rhsTy);
            assert(lhsTyInfo.rank == 2 && rhsTyInfo.rank == 2);
            llvm::SmallVector<int64_t> resShape{lhsTyInfo.shape[0],
                                                rhsTyInfo.shape[1]};
            auto updatedResTy = convertToStaticShape(res.getType(), resShape);
            opBuilder.setInsertionPoint(matmulOp);
            hlfir::MatmulOp neoMMOp = hlfir::MatmulOp::create(
                opBuilder, funcOp.getLoc(), updatedResTy, matmulOp.getLhs(),
                matmulOp.getRhs(), matmulOp.getFastMathFlagsAttr());
            shapeMap[neoMMOp] = resShape;
            matmulOp.replaceAllUsesWith(neoMMOp.getResult());
            matmulOp.erase();
          })
          .Case<hlfir::MatmulTransposeOp>([&](hlfir::MatmulTransposeOp mmtOp) {
            // MATMUL(TRANSPOSE(A), B): A(K,M), B(K,N) -> (M,N)
            auto res = mmtOp.getResult();
            if (!isDynamicShape(res.getType())) {
              return;
            }
            auto lhsTyInfo = inspectTypeInfo(mmtOp.getLhs().getType());
            auto rhsTyInfo = inspectTypeInfo(mmtOp.getRhs().getType());
            assert(!lhsTyInfo.isDynamic && !rhsTyInfo.isDynamic);
            assert(lhsTyInfo.rank == 2 && rhsTyInfo.rank == 2);
            llvm::SmallVector<int64_t> resShape{lhsTyInfo.shape[1],
                                                rhsTyInfo.shape[1]};
            opBuilder.setInsertionPoint(mmtOp);
            auto neoOp = hlfir::MatmulTransposeOp::create(
                opBuilder, mmtOp.getLoc(),
                convertToStaticShape(res.getType(), resShape), mmtOp.getLhs(),
                mmtOp.getRhs(), mmtOp.getFastmathAttr());
            shapeMap[neoOp] = resShape;
            mmtOp.replaceAllUsesWith(neoOp.getResult());
            mmtOp.erase();
          })
          .Case<hlfir::TransposeOp>([&](hlfir::TransposeOp transposeOp) {
            // TRANSPOSE(A): A(M,N) -> (N,M)
            auto res = transposeOp.getResult();
            if (!isDynamicShape(res.getType())) {
              return;
            }
            auto inputTyInfo =
                inspectTypeInfo(transposeOp.getArray().getType());
            assert(!inputTyInfo.isDynamic && inputTyInfo.rank == 2);
            llvm::SmallVector<int64_t> resShape{inputTyInfo.shape[1],
                                                inputTyInfo.shape[0]};
            opBuilder.setInsertionPoint(transposeOp);
            auto neoOp = hlfir::TransposeOp::create(
                opBuilder, transposeOp.getLoc(),
                convertToStaticShape(res.getType(), resShape),
                transposeOp.getArray());
            shapeMap[neoOp] = resShape;
            transposeOp.replaceAllUsesWith(neoOp.getResult());
            transposeOp.erase();
          })
          .Case<hlfir::ReshapeOp>([&](hlfir::ReshapeOp reshapeOp) {
            // %18 = hlfir.reshape %bi %17 -> !hlfir.expr<?x?xf64>, where %17
            // is the array constructor [420, 93].
            auto res = reshapeOp.getResult();
            if (!isDynamicShape(res.getType())) {
              return;
            }
            auto resShape = getConstArrayCtor(reshapeOp.getShape());
            opBuilder.setInsertionPoint(reshapeOp);
            auto neoOp = hlfir::ReshapeOp::create(
                opBuilder, reshapeOp.getLoc(),
                convertToStaticShape(res.getType(), resShape),
                reshapeOp.getArray(), reshapeOp.getShape(), reshapeOp.getPad(),
                reshapeOp.getOrder());
            shapeMap[neoOp] = resShape;
            reshapeOp.replaceAllUsesWith(neoOp.getResult());
            reshapeOp.erase();
          })
          .Case<hlfir::ShapeOfOp>([&](hlfir::ShapeOfOp shapeOp) {
            auto exprTy =
                llvm::cast<hlfir::ExprType>(shapeOp.getExpr().getType());
            if (!isDynamicShape(exprTy)) {
              shapeMap[shapeOp.getResult()] = llvm::SmallVector<int64_t>(
                  exprTy.getShape().begin(), exprTy.getShape().end());
            }
          })
          .Case<hlfir::SumOp>([&](hlfir::SumOp sumOp) {
            // %17 = "hlfir.sum"(%16, %2) <{fastmath =
            // #arith.fastmath<contract>, operandSegmentSizes = array<i32: 1, 1,
            // 0>}> :
            // (!hlfir.expr<100x128xf64>, i32) -> !hlfir.expr<?xf64>
            if (isDynamicShape(sumOp.getResult().getType())) {
              auto arrayVal = sumOp.getArray();
              assert(shapeMap.contains(arrayVal));
              if (!shapeMap.contains(arrayVal)) {
                return;
              }
              auto inputShape = shapeMap.at(arrayVal);
              llvm::SmallVector<int64_t> outputShape;

              if (sumOp.getDim()) {
                auto dimVal = sumOp.getDim();
                int64_t dimIdx = -1;

                if (constTrackingMap.contains(dimVal)) {
                  dimIdx = constTrackingMap.at(dimVal);
                } else if (auto constOp =
                               llvm::dyn_cast_or_null<arith::ConstantOp>(
                                   dimVal.getDefiningOp())) {
                  if (auto intAttr = llvm::dyn_cast<mlir::IntegerAttr>(
                          constOp.getValue())) {
                    dimIdx = intAttr.getInt();
                  }
                }

                if (dimIdx != -1) {
                  int64_t zeroBasedDim = dimIdx - 1;
                  for (size_t i = 0; i < inputShape.size(); ++i) {
                    if (i != zeroBasedDim) {
                      outputShape.push_back(inputShape[i]);
                    }
                  }
                } else {
                  return;
                }
              } else {
                // DO NOTHING
              }
              shapeMap.insert(std::pair(sumOp.getResult(), outputShape));
              Type newResType = convertToStaticShape(
                  sumOp.getResult().getType(), outputShape);
              opBuilder.setInsertionPoint(sumOp);
              auto newSumOp = hlfir::SumOp::create(
                  opBuilder, funcOp->getLoc(), newResType, sumOp.getArray(),
                  sumOp.getDim(), sumOp.getMask(), sumOp.getFastmathAttr());
              sumOp.replaceAllUsesWith(newSumOp.getResult());
              sumOp.erase();
            }
          })
          .Case<func::FuncOp>([&](func::FuncOp fop) {
            auto funcType = funcOp.getFunctionType();
            auto inputTypes = llvm::to_vector(funcType.getInputs());
            auto oldRes = funcType.getResults();

            Block &entryBlock = fop.front();
            for (int i = 0; i < entryBlock.getNumArguments(); i++) {
              auto arg = entryBlock.getArgument(i);
              if (isDynamicShape(arg.getType())) {
                assert(shapeMap.contains(arg) && "Arg Shape should be known!");
                auto staticShape = shapeMap.at(arg);
                arg.setType(convertToStaticShape(arg.getType(), staticShape));
                inputTypes[i] =
                    convertToStaticShape(inputTypes[i], staticShape);
              }
            }
            auto newFuncType =
                FunctionType::get(funcOp.getContext(), inputTypes, oldRes);
            funcOp.setType(newFuncType);
          })
          .Default([](auto) {});
    });
    return;
  }

  void setSliceShiftAsAttr(OpBuilder opBuilder, func::FuncOp funcOp) {
    funcOp->walk([&](fir::ShapeShiftOp ssOp) {
      auto it = sliceShiftMap.find(ssOp.getResult());
      assert(
          it != sliceShiftMap.end() &&
          "All slice shift Op Value is supposed to stored in sliceShiftMap!\n");
      ArrayRef<int64_t> shifts(it->getSecond());
      ssOp->setAttr(JIT_SLICE_SHIFT_ATTR_NAME,
                    opBuilder.getDenseI64ArrayAttr(shifts));
      return;
    });
  }

  // The passes after this one expect static shapes.
  LogicalResult checkStaticShapes(func::FuncOp funcOp) {
    WalkResult result = funcOp.walk([](Operation *op) {
      for (Type type : op->getResultTypes()) {
        if (isDynamicShape(type)) {
          op->emitError("shape is still dynamic after shape inference");
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    });
    return failure(result.wasInterrupted());
  }

  void runOnOperation() override {
    PROFILE_SCOPE("shape infer", Phase::LOWERING_SHAPE_INFER);
    sliceShiftMap.clear();
    func::FuncOp funcOp = getOperation();
    MLIRContext *ctx = funcOp.getContext();
    OpBuilder opBuilder(ctx);

    shapeInferenceInternal(opBuilder, funcOp);
    setSliceShiftAsAttr(opBuilder, funcOp);
    if (failed(checkStaticShapes(funcOp))) {
      signalPassFailure();
    }
  }
};
} // namespace
