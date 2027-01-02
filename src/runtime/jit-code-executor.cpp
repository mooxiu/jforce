#include "../support/profiler.h"
#include "../support/utilities.h"
#include "jit-manager.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>

using namespace mlir;

// Arguments of the compiled kernel: every argument but the trimmed ones, in
// order. e.g. with trimmedArgs {1}, it passes TgtArgs[0] and TgtArgs[2], with
// kernelFuncTypes[0] and kernelFuncTypes[1].
llvm::SmallVector<TensorDesc>
assembleXLAFuncArgs(ArrayRef<Type> kernelFuncTypes,
                    const llvm::BitVector &trimmedArgs, int64_t argCount,
                    int64_t *ArgTypes, void **TgtArgs) {
  llvm::SmallVector<TensorDesc> XLAFuncArgs;

  for (int i = 0; i < argCount; i++) {
    if (trimmedArgs.test(i)) {
      continue;
    }
    auto thisTy = kernelFuncTypes[XLAFuncArgs.size()];
    assert(llvm::isa<RankedTensorType>(thisTy) && "Suppose all args are ");
    auto rtType = llvm::dyn_cast<RankedTensorType>(thisTy);

    XLAFuncArgs.push_back(TensorDesc{
        .data = TgtArgs[i],
        .shape = rtType.getShape(),
        .rank = (int32_t)rtType.getRank(),
        .dtype = getDTypeFromRankedTensorType(rtType),
        .isLiteral = isLiteralTy(ArgTypes[i]),
    });
  }
  assert(XLAFuncArgs.size() == kernelFuncTypes.size());
  return XLAFuncArgs;
}

static void checkDeletgatedLaunchInputs(void *JitCode, int64_t NumArgs,
                                        void **TgtArgs, ptrdiff_t *TgtOffsets,
                                        int64_t NumHostArgs, void **ArgBasePtrs,
                                        void **ArgPtrs, int64_t *ArgSizes,
                                        int64_t *ArgTypes, void **ArgNames) {
  char *JitCodeC = reinterpret_cast<char *>(JitCode);
  llvm::dbgs() << "Got a jit call with " << NumArgs << " args into:\n"
               << JitCodeC << "\n";
#define p(A) std::cerr << " " << #A << ": " << A[I] << "\n"
#define h(A)                                                                   \
  std::cerr << " " << #A << std::hex << ": 0x" << A[I] << std::dec << "\n"
  for (unsigned I = 0; I < NumArgs; I++) {
    std::cerr << "Device Arg #" << I << ":\n";
    p(TgtArgs);
    p(TgtOffsets);
  }
  for (unsigned I = 0; I < NumHostArgs; I++) {
    std::cerr << "Host Arg #" << I << ":\n";
    p(ArgBasePtrs);
    p(ArgPtrs);
    p(ArgSizes);
    h(ArgTypes);
    h(ArgNames);
  }
#undef p
#undef h
  assert(NumArgs == NumHostArgs);
}

// ------------------------------ Init ------------------------------
//

extern "C" {
// tgtPtr, hostPtr in this context are the same.
// For JForce, it interacts with a forged pointer of OpenMP offloading runtime plugin,
// hostPtr, tgtPtr, forgedTgtPtr are used interchangeably for now.
__attribute__((visibility("default"))) bool InvalidateBuffer(void *tgtPtr, int64_t size) {
  PROFILE_SCOPE("invalidate " + std::to_string(size), Phase::DATA_INVALIDATE);
  return JitManager::getInstance().invalidateCachedDeviceBuffers(tgtPtr, size);
}

__attribute__((visibility("default"))) void RetrieveData(void *hostPtr,
                                                         size_t size) {
  PROFILE_SCOPE("retrieve " + std::to_string(size), Phase::DATA_RETRIEVE);
  DEBUG_PRINT(
      llvm::formatv("retrieve data for pointer address: {0}, of size: {1}",
                    reinterpret_cast<std::uintptr_t>(hostPtr), size));
  JitManager::getInstance().moveDataToHostBuffer(hostPtr, size);
}

__attribute__((visibility("default"))) void DestroyPjrtBuffer(void *cpu_ptr) {
  PROFILE_SCOPE("destroy", Phase::BUFFER_DESTROY);
  // libomptarget also frees its buffers in exit(), when JitManager is already
  // destroyed, or not finished if its constructor called std::exit.
  if (!JitManager::isAlive()) {
    return;
  }
  JitManager::getInstance().destroyHostBoundBuffers(cpu_ptr);
}

/**
 * JitCode: A function contains the omp::TargetOp with a omp::workdistributeOp
 * inside.
 *
 */
int64_t __botw_jit_code(void *JitCode, int64_t NumArgs, void **TgtArgs,
                        ptrdiff_t *TgtOffsets, void *DeviceArgs,
                        int64_t NumHostArgs, void **ArgBasePtrs, void **ArgPtrs,
                        int64_t *ArgSizes, int64_t *ArgTypes, void **ArgNames) {
  PROFILE_SCOPE("total nargs=" + std::to_string(NumArgs), Phase::TOTAL);

#ifdef ENABLE_XLA_DEBUG
  // Uncomment if necessary
  // checkDeletgatedLaunchInputs(JitCode, NumArgs, TgtArgs, TgtOffsets,
  //                             NumHostArgs, ArgBasePtrs, ArgPtrs, ArgSizes,
  //                             ArgTypes, ArgNames);
#endif

  // There is an extra pointer added in 2026 Apr. version of LLVM project and it
  // is irrelevant to our project.
  NumHostArgs -= 1;

  // Compatible with cases where arrays are used with descriptor.
  //
  // In the past, we only support (wehre the size is in declaration, descriptor is not needed):
  // ```
  // real(8), allocatable :: x(:)
  // call run(x, n)
  // ...
  // subroutine run(x, n)
  //   real(8) :: x(n)
  // !$omp target teams distribute parallel do
  // ```
  //
  // Now support where the size of x is only in descriptor:
  // ```
  // real(8), allocatable :: x(:)
  // !$omp target teams distribute parallel do
  // do i = 1, n
  //   x(i) = 2*x(i)
  // ```
  llvm::SmallVector<void *> paramPtrs;
  llvm::SmallVector<int64_t> paramSizes, paramTypes;
  for (int64_t i = 0; i < NumHostArgs; i++) {
    if (isTargetParamTy(ArgTypes[i])) {
      paramPtrs.push_back(ArgPtrs[i]);
      paramSizes.push_back(ArgSizes[i]);
      paramTypes.push_back(ArgTypes[i]);
    }
  }
  NumArgs = paramTypes.size();

  // -----------------------------------------------
  auto &jm = JitManager::getInstance();
  L2JitMetas *l2Cache = nullptr;
  {
    PROFILE_SCOPE("lookup", Phase::KERNEL_LOOKUP);
    // If found in cache, get the cached executable and sharding plan.
    // If not found in cache, then lowering the code and compile.
    l2Cache =
        jm.getOrCompileKernel(JitCode, NumArgs, TgtArgs, paramSizes.data(),
                              paramPtrs.data(), paramTypes.data());
  }
  assert(l2Cache);
  jm.recordLaunch(l2Cache, NumArgs, paramPtrs.data(), paramTypes.data());
  auto newArgs =
      assembleXLAFuncArgs(l2Cache->kernelFuncTypes, l2Cache->trimmedArgs,
                          NumArgs, paramTypes.data(), TgtArgs);
  auto launchArgs =
      (struct KernelArgs){.inputArgCount = unsigned(newArgs.size()),
                          .inputArgs = newArgs.data(),
                          .outputArgCount = unsigned(newArgs.size()),
                          .outputArgs = newArgs.data()};
  JitManager::getInstance().launch(l2Cache, &launchArgs);
  return 0;
}
}
