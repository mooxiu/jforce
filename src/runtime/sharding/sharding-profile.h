#ifndef SHARDING_PROFILE_H
#define SHARDING_PROFILE_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/DenseMap.h"
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

using namespace mlir;

/// Current profiling phase suppose the kernels and its orders are fixed, no
/// dynamic branch. Profiling phase will record kernels and its launching order.
///
/// Example Flow file:
/// ```
/// {
///   "kernels":
///     [
///       {
///         "key": [123, 6144, 8],
///         "stablehlo": "<serialized stablehlo function>"
///       },
///       {
///         "key": [423, 6144, 589824, 8]
///         "stablehlo": "<serialized stablehlo function>"
///       }
///     ],
///   "launches":
///     [
///       {
///         "kernel": [123, 6144, 8],
///         "arrays": [0, 1, -1]
///       },
///       {
///         "kernel": [123, 6144, 8],
///         "arrays": [0, 1, -1]
///       }
///     ]
/// }
/// ```
/// In the above example, the key is "<jitcode hashcode>, [tensor size]*"

/// A kernel is a shape-specialized kernel, one L2 cache entry. Its flow key is
/// the L2 cache key with the JitCode address replaced by the hash of the
/// JitCode text, so it is the same in every run:
///   [code hash, ArgSizes[0], (value of arg 0 if a shape arg), ArgSizes[1], ...]
using FlowKey = std::vector<uint64_t>;

struct KernelLaunch {
  FlowKey kernel;
  // Array id of each kernel argument; -1 for a by-value scalar.
  std::vector<int64_t> arrayIds;
};

struct KernelFlow {
  // Flow key -> StableHLO of the kernel before sharding, as text.
  std::map<FlowKey, std::string> kernels;
  // Every launch, in order.
  std::vector<KernelLaunch> launches;
};

// Records the kernel flow of a profiling run and flush writing it to a file
// when it is destroyed.
class FlowRecorder {
public:
  explicit FlowRecorder(std::string flowFilePath);
  ~FlowRecorder();
  FlowRecorder(const FlowRecorder &) = delete;
  FlowRecorder &operator=(const FlowRecorder &) = delete;

  void addKernel(const FlowKey &kernelKey, func::FuncOp kernel);
  void addLaunch(const FlowKey &kernelKey, int64_t NumArgs, void **ArgPtrs,
                 int64_t *ArgTypes);

private:
  std::string flowFilePath;
  KernelFlow flow;
  // Host address -> array id; an address not seen before gets the next id.
  llvm::DenseMap<void *, int64_t> arrayIdsByHostPtr;
};

// Read a flow file written by FlowRecorder.
KernelFlow loadKernelFlow(const std::string &flowFilePath);

#endif
