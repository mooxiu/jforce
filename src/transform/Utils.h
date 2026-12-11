#ifndef UTILS_H 
#define UTILS_H 

#include "flang/Optimizer/Analysis/AliasAnalysis.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/ArrayRef.h"
#include <cstdlib>
#include "flang/Optimizer/Analysis/AliasAnalysis.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/ArrayRef.h"
#include <cstdlib>

/// INFO: Jforce helper functions and types
using namespace mlir;

enum ArgType {
  SHAPE_OR_BOUND, 
  OTHER
};

struct TypeInfo {
  llvm::ArrayRef<int64_t> shape;
  int64_t rank;
  bool isDynamic;
  mlir::Type elementTy;
};

TypeInfo inspectTypeInfo(mlir::Type ty);

bool mayAccessMemory(Value val, Operation* op, fir::AliasAnalysis& aa);

bool mayWriteToMemory(Value val, Operation* op, fir::AliasAnalysis& aa);

bool mayReadFromMemory(Value val, Operation* op, fir::AliasAnalysis& aa);

#endif
