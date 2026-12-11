#ifndef JITMANAGER_H
#define JITMANAGER_H

#include "../../third_party/headers/pjrt_c_api.h"
#include "../support/utilities.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "runtime/sharding/sharding-profile.h"
#include "runtime/sharding/sharding-tuner.h"
#include "sharding/sharding-types.h"
#include "sharding/sharder.h"

struct L1JitMetas {
  // Argument index -> whether it is a by-value shape argument, i.e. has both
  // jit.shape_arg and jit.literal_val. Its value is folded into the kernel,
  // so the value goes into the L2 key and the argument is trimmed from the
  // compiled kernel, e.g. n in `do i = 1, n`.
  llvm::DenseMap<uint32_t, bool> shapeArgInfoMap;
};

struct L2JitMetas {
  PJRT_LoadedExecutable *exe;
  // Types of the arguments of the compiled kernel, i.e. without the trimmed
  // shape arguments.
  std::vector<mlir::Type> kernelFuncTypes;
  std::string kernelFuncStr;

  // Of the arguments of the compiled kernel.
  // inputs: how arguments are uploaded; outputs: how results come back.
  KernelIOShardings ioShardings;

  // The L1 metas of the same JitCode: which arguments are trimmed. Stays
  // valid, the L1 map never moves or erases its entries.
  const L1JitMetas *l1;

  // Finger print of the original JITCode, without size specialization.
  // Why: same code with different runtime size can be autotuned.
  size_t kernelFingerprint;

  // This kernel in the kernel flow (see FlowKey), computed once here so that
  // every launch can record it.
  FlowKey flowKey;

  L2JitMetas() = delete;
  L2JitMetas(PJRT_LoadedExecutable *exe,
             std::vector<mlir::Type> kernelFuncTypes, std::string kernelFuncStr,
             KernelIOShardings ioShardings, const L1JitMetas *l1,
             size_t kernelFingerprint, FlowKey flowKey)
      : exe(exe), kernelFuncTypes(std::move(kernelFuncTypes)),
        kernelFuncStr(std::move(kernelFuncStr)),
        ioShardings(std::move(ioShardings)), l1(l1),
        kernelFingerprint(kernelFingerprint), flowKey(std::move(flowKey)) {};
};

class CacheManager {
private:
  mlir::MLIRContext &context_;
  std::shared_mutex l1JitMetaRWMtx;
  // std::unordered_map, not llvm::DenseMap: an L1JitMetas keeps its address
  // when the map grows, so L2JitMetas::l1 stays valid.
  std::unordered_map<uintptr_t, L1JitMetas> l1JitMetasMap;
  std::shared_mutex l2JitMetaRWMtx;
  llvm::DenseMap<llvm::SmallVector<uint64_t, 128>, L2JitMetas> l2JitMetasMap;
  std::shared_mutex moduleOpRWMtx;
  llvm::DenseMap<uintptr_t, mlir::OwningOpRef<mlir::ModuleOp>> moduleOpMap;

public:
  CacheManager(mlir::MLIRContext &context) : context_(context) {};
  // Return the parsed moduleOp from JitCode, from second time will return the
  // cached.
  mlir::ModuleOp getModuleOp(void *JitCode);
  L1JitMetas *tryGetL1JitMetas(void *JitCode);
  const L1JitMetas *
  saveL1JitMetas(void *JitCode, llvm::DenseMap<uint32_t, bool> shapeArgInfoMap);
  llvm::SmallVector<uint64_t, 128>
  getL2JitMetasKey(int64_t NumArgs, void **TgtArgs, int64_t *ArgSizes,
                   void *JitCode,
                   const llvm::DenseMap<uint32_t, bool> &shapeArgInfoMap);
  L2JitMetas *tryGetL2JitMetas(llvm::SmallVector<uint64_t, 128> &key);
  L2JitMetas *insertL2CacheAndReturn(
      const llvm::SmallVector<uint64_t, 128> &key, L2JitMetas &&l2Cache,
      std::function<void(PJRT_LoadedExecutable *)> destroyExecCallback);
};

// The shard one device holds: [start, end) on each dim of the full tensor.
using ShardSlices = llvm::SmallVector<std::pair<size_t, size_t>>;

// DeviceBufferSlot means a shard that owned by a device.
struct DeviceBufferSlot {
  PJRT_Buffer *bufferPtr;
  // Where this shard sits in the full (row-major) tensor, used by readback.
  ShardSlices slices;
  // The full shape of the complete tensor shape.
  // For a tensor, it might be sharded into several different devices, this fullShape for all device buffer slot should be the same.
  llvm::SmallVector<int64_t> fullShape;
  // size in byte of those stored in this buffer.
  // e.g., f64 -> 8
  size_t elementSize = 0;
};

class DeviceBuffersCache {
private:
  std::shared_mutex mtx;
  std::unordered_map<void *, std::vector<DeviceBufferSlot>> deviceBuffersMap;

public:
  std::optional<std::vector<DeviceBufferSlot>> getBuffers(void *dataSrc);
  std::optional<DeviceBufferSlot> getBuffer(void *dataSrc, int devIdx);
  DeviceBufferSlot tryInsertOrUpdate(const PJRT_Api *api, void *dataSrc,
                                     int devIdx, int devCount,
                                     DeviceBufferSlot slot);
  void deleteEntry(void *dataSrc, const PJRT_Api *api_);
};

class DeviceManager {
  friend class JitManager;

private:
  const PJRT_Api *api_;
  PJRT_Client *client_;
  TargetDeviceType targetDeviceTy_;
  llvm::SmallVector<PJRT_Device *> pjrtDevices_ = {};
  DeviceBuffersCache deviceBuffersCache;

  // forged tgtPtr in host side -> vec{dev0Buffer, dev1Buffer, ....}
  // std::unordered_map<void *, std::vector<PJRT_Buffer *>> deviceBuffersMap;
  PJRT_Buffer *createBufferFromForgedTgtPointers(
      int deviceIdx, void *dataSrc, DType elementDType,
      llvm::ArrayRef<int64_t> subtensorDims,
      llvm::ArrayRef<int64_t> byteStrides, uint32_t offsetInByte,
      llvm::ArrayRef<int64_t> fullShape, const ShardSlices &slices);

public:
  DeviceManager(const PJRT_Api *api, PJRT_Client *client,
                TargetDeviceType targetDeviceTy);
  bool invalidateDeviceBuffers(void *forgedTgtPtr, size_t size);
  void destroyHostBoundBuffers(void *hostPtr);
  bool destroyPJRTBuffer(const PJRT_Api *api, PJRT_Buffer *dataPtr);
  PJRT_Buffer *moveDataSegsToDevice(
      const int devIdx, void *dataSrc,
      const llvm::ArrayRef<int64_t> &tensorShape,
      const llvm::ArrayRef<std::pair<size_t, size_t>> &tensorSlices,
      DType elementDType);
  void moveDataToHostBuffer(void *hostPtr, size_t size);
  void moveOutBuffersToDeviceBufferMap(int devIdx, void *argPtr, int argIdx,
                                       PJRT_Buffer **const *outsBuffersList,
                                       llvm::ArrayRef<int64_t> fullShape,
                                       const ShardSlices &slices,
                                       size_t elementSize);
  PJRT_Buffer *createLiteralBuffer(int devIdx, const TensorDesc &inputArg);
};

class JitManager {
private:
  mlir::MLIRContext context;
  const PJRT_Api *pjrtApi;
  PJRT_Client *pjrtClient;
  TargetDeviceType targetDeviceTy;
  JitManager();
  CacheManager cacheManager;
  DeviceManager deviceManager;
  Sharder sharder;

  // Sharding phases, chosen by environment variables (see JitManager()).
  // Profiling phase: records the kernel flow of this run.
  std::optional<FlowRecorder> flowRecorder;
  // Tuned phase: the plan for the flow of an earlier run.
  std::optional<ProgramPlan> programPlan;

  KernelPlan getKernelPlan(const FlowKey &flowKey,
                           mlir::func::FuncOp kernelFunc);

  L2JitMetas *createL2JitMetas(const llvm::SmallVector<uint64_t, 128> &key,
                               mlir::func::FuncOp kernelFunc,
                               const L1JitMetas *l1, size_t kernelFingerprint);
  mlir::OwningOpRef<mlir::ModuleOp>
  preprocessModuleOp(void *JitCode, int64_t NumArgs, void **TgtArgs,
                     void **ArgPtrs, int64_t *ArgSizes, int64_t *ArgTypes);
  void destroyLoadedExecutable(PJRT_LoadedExecutable *exe);
  // Add the device mesh to the module.
  mlir::ModuleOp annotateDeviceMeshInfo(mlir::ModuleOp moduleOp);
  PJRT_LoadedExecutable *compilePJRTExecutable(const std::string &func_code);
  void prepareInputBuffers(const TensorDesc *args, const unsigned int count,
                           std::vector<std::vector<PJRT_Buffer *>> &inBuffers,
                           const TensorShardings &sd);
  void executeOnMultiDevices(PJRT_LoadedExecutable *exe,
                             PJRT_Buffer ***argLists,
                             PJRT_Buffer **const *outLists,
                             const int in_args_count);
  // outputShardings[i]: how output i is split, to record each device's shard.
  void manageOutBuffers(int inArgsCount, PJRT_Buffer **const *outsBuffersList,
                        TensorDesc *inputArgs, TensorDesc *outputArgs,
                        const TensorShardings &outputShardings);

public:
  // Making JitManager a singleton
  JitManager(const JitManager &) = delete;
  JitManager &operator=(const JitManager &) = delete;
  // Return the singleton instance reference of `JitManager`.
  static JitManager &getInstance();
  static std::string getErrMsg(const PJRT_Api *api, PJRT_Error *err);

  L2JitMetas *getOrCompileKernel(void *JitCode, int64_t NumArgs, void **TgtArgs,
                                 int64_t *ArgSizes, void **ArgPtrs,
                                 int64_t *ArgTypes);

  // Profiling phase: add this launch to the flow. Does nothing otherwise.
  void recordLaunch(const L2JitMetas *l2Cache, int64_t NumArgs,
                    void **ArgPtrs, int64_t *ArgTypes);

  mlir::func::FuncOp lowerToStableHLO(mlir::ModuleOp moduleOp);
  bool invalidateCachedDeviceBuffers(void *forgedTgtPtr, size_t size);
  void moveDataToHostBuffer(void *hostPtr, size_t size);

  void destroyHostBoundBuffers(void *hostPtr);

  [[deprecated("should use JitManager::launch")]] void
  launchKernel(PJRT_LoadedExecutable *exec, KernelArgs *kernelArgs,
               const std::string &kernelFuncStr);

  void launch(const L2JitMetas *l2Cache, KernelArgs *kernelArgs);
};
#endif
