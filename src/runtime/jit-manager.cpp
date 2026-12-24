#include "jit-manager.h"
#include "../support/profiler.h"
#include "../support/utilities.h"
#include "flang/Optimizer/Dialect/FIRDialect.h"
#include "flang/Optimizer/HLFIR/HLFIRDialect.h"
#include "flang/ISO_Fortran_binding.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/WalkResult.h"
#include "pipelines.h"
#include "pjrt-options.h"
#include "runtime/sharding/calibration-reader.h"
#include "runtime/sharding/sharding-codec.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "support/jit-attributes.h"
#include "xla/pjrt/proto/compile_options.pb.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/FormatVariadic.h"
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#ifdef ENABLE_XLA_DEBUG
#define PRINT_PASS()                                                           \
  llvm::errs() << "Pass pipeline: ";                                           \
  pm.printAsTextualPipeline(llvm::errs());                                     \
  llvm::errs() << "\n";                                                        \
  ctx.disableMultithreading();                                                 \
  pm.enableIRPrinting()
#else
#define PRINT_PASS()
#endif

static std::string getPluginPath() {
  const char *path = std::getenv("PJRT_PLUGIN_PATH");

  if (!path || *path == '\0') {
    llvm::report_fatal_error("PJRT_PLUGIN_PATH is not set or is empty.");
  }

  return path;
}

static const PJRT_Api *loadPjrtAPi() {
  setXlaEnvironment();
  auto handle_ =
      dlopen(getPluginPath().c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
  if (!handle_) {
    std::cerr << "error loading plugin: " << dlerror() << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // follow the example of `man dlopen`
  auto get_api_fn = (PJRT_Api * (*)()) dlsym(handle_, "GetPjrtApi");
  if (!get_api_fn) {
    std::cerr << "error finding GetPjrtApi: " << dlerror() << std::endl;
    std::exit(EXIT_FAILURE);
  }
  PJRT_Api *api = get_api_fn();
  PJRT_Plugin_Initialize_Args initArgs = {
      .struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE};
  auto initErr = api->PJRT_Plugin_Initialize(&initArgs);
  assert(!initErr && "Error when plugin initializing!");
  // Theoretically need to close handle_ when exiting, but it will automatically
  // be destroyed when exiting the program so intentionally leave it.
  return api;
}

static PJRT_Client *getPJRTClient(const PJRT_Api *api) {
  PJRT_Client_Create_Args args = {};
  args.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  auto error = api->PJRT_Client_Create(&args);
  if (error) {
    std::cerr << "Fail to create client: " << JitManager::getErrMsg(api, error)
              << "\n";
    std::exit(EXIT_FAILURE);
  }
  return args.client;
}

static TargetDeviceType getTargetDeviceFromEnv() {
  const char *value = std::getenv("JFORCE_TARGET_DEVICE");
  if (!value || *value == '\0') {
    llvm::report_fatal_error("JFORCE_TARGET_DEVICE is not set; "
                             "expected CPU, CUDA, ROCM, or TPU.");
  }
  std::string name(value);
  std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) {
    return static_cast<char>(std::toupper(c));
  });
  if (name == "CPU")
    return TargetDeviceType::CPU;
  if (name == "CUDA")
    return TargetDeviceType::CUDA;
  if (name == "ROCM")
    return TargetDeviceType::ROCM;
  if (name == "TPU")
    return TargetDeviceType::TPU;
  llvm::errs() << "Unsupported device!\n";
  exit(EXIT_FAILURE);
  return TargetDeviceType::INVALID;
}

// The numbers of the devices in the order PJRT lists them:
// CUDA_VISIBLE_DEVICES=1,2 is {1, 2}; without it all are visible, {0, 1, ...}.
static std::vector<int> getVisibleDevices(size_t deviceCount) {
  std::vector<int> visible;
  const char *value = std::getenv("CUDA_VISIBLE_DEVICES");
  if (!value) {
    for (size_t i = 0; i < deviceCount; i++) {
      visible.push_back(i);
    }
    return visible;
  }
  for (llvm::StringRef name : llvm::split(value, ",")) {
    int device;
    if (name.getAsInteger(10, device)) {
      llvm::errs() << "CUDA_VISIBLE_DEVICES must list device numbers\n";
      std::exit(EXIT_FAILURE);
    }
    visible.push_back(device);
  }
  return visible;
}

JitManager::JitManager()
    : pjrtApi(loadPjrtAPi()), pjrtClient(getPJRTClient(pjrtApi)),
      targetDeviceTy(getTargetDeviceFromEnv()),
      deviceManager(pjrtApi, pjrtClient, targetDeviceTy),
      sharder(std::make_unique<Sharder>(deviceManager.pjrtDevices_.size())) {
  // Initialize context
  mlir::DialectRegistry registry;
  registry
      .insert<mlir::func::FuncDialect, mlir::arith::ArithDialect,
              mlir::math::MathDialect, fir::FIROpsDialect, hlfir::hlfirDialect,
              mlir::omp::OpenMPDialect, mlir::scf::SCFDialect,
              mlir::affine::AffineDialect, mlir::memref::MemRefDialect,
              mlir::bufferization::BufferizationDialect,
              mlir::stablehlo::StablehloDialect, mlir::sdy::SdyDialect>();
  mlir::registerAllExtensions(registry);
  mlir::LLVM::registerInlinerInterface(registry);
  this->context.appendDialectRegistry(registry);
  SET_XLA_FLAG();

  // Sharding phases:
  // - JFORCE_FLOW_OUT=<file>: profiling phase. Run every kernel replicated and
  //   record the kernel flow into <file> at exit.
  // - JFORCE_FLOW_IN=<file>: tuned phase. Tune the flow in <file> once, here,
  //   and run every kernel with its plan, on the devices that tuneFlow chooses.
  //   JFORCE_CALIBRATION=<file> gives the speed of the machine
  //   (tools/calibrate).
  // - neither: run every kernel replicated.
  const char *flowOut = std::getenv("JFORCE_FLOW_OUT");
  const char *flowIn = std::getenv("JFORCE_FLOW_IN");
  if (flowOut && flowIn) {
    llvm::errs() << "Set only one of JFORCE_FLOW_OUT and JFORCE_FLOW_IN\n";
    std::exit(EXIT_FAILURE);
  }
  if (flowOut) {
    flowRecorder.emplace(flowOut);
  }
  if (flowIn) {
    const char *calibrationPath = std::getenv("JFORCE_CALIBRATION");
    if (!calibrationPath) {
      llvm::errs() << "JFORCE_FLOW_IN needs JFORCE_CALIBRATION\n";
      std::exit(EXIT_FAILURE);
    }
    tuneFlow(flowIn, calibrationPath);
  }
}

void JitManager::tuneFlow(const std::string &flowPath,
                          const std::string &calibrationPath) {
  const KernelFlow flow = loadKernelFlow(flowPath);
  const std::vector<int> visible =
      getVisibleDevices(deviceManager.pjrtDevices_.size());
  const int64_t memoryLimit = deviceManager.getMemoryLimit();
  // Evaluation configurations (JFORCE_SHARDING=naive, shardy or ilp) run on all
  // visible devices.
  const bool useAllDevices = std::getenv("JFORCE_SHARDING") != nullptr;

  double bestTime = std::numeric_limits<double>::infinity();
  std::vector<int> bestDevices;
  llvm::SmallVector<PJRT_Device *> bestPjrtDevices;
  for (const Calibration &calibration : loadCalibrations(calibrationPath)) {
    if (useAllDevices && calibration.devices != visible) {
      continue;
    }
    llvm::SmallVector<PJRT_Device *> pjrtDevices;
    for (int device : calibration.devices) {
      auto it = llvm::find(visible, device);
      if (it != visible.end()) {
        pjrtDevices.push_back(deviceManager.pjrtDevices_[it - visible.begin()]);
      }
    }
    if (pjrtDevices.size() != calibration.devices.size()) {
      continue;
    }

    auto candidate = std::make_unique<Sharder>(pjrtDevices.size());
    std::optional<TunedProgram> tuned = tuneProgram(
        flow, context, candidate->meshAxes, calibration, memoryLimit);
    if (!tuned || tuned->time >= bestTime) {
      continue;
    }
    bestTime = tuned->time;
    bestDevices = calibration.devices;
    bestPjrtDevices = std::move(pjrtDevices);
    sharder = std::move(candidate);
    programPlan = std::move(tuned->plan);
  }
  if (!programPlan) {
    llvm::errs() << "No device set of " << calibrationPath
                 << " can run the program\n";
    std::exit(EXIT_FAILURE);
  }
  deviceManager.pjrtDevices_ = std::move(bestPjrtDevices);

  llvm::errs() << "[sharding] run on devices ";
  llvm::interleave(bestDevices, llvm::errs(), "+");
  llvm::errs() << "\n";
  for (const auto &[kernelId, plan] : *programPlan) {
    llvm::errs() << "[sharding] kernel [";
    llvm::interleaveComma(kernelId, llvm::errs());
    llvm::errs() << "] args: " << toStr(plan.args) << "\n";
  }
}

JitManager &JitManager::getInstance() {
  static JitManager jitManager;
  return jitManager;
}

std::string JitManager::getErrMsg(const PJRT_Api *api, PJRT_Error *err) {
  PJRT_Error_GetCode_Args code_args = {};
  code_args.struct_size = PJRT_Error_GetCode_Args_STRUCT_SIZE;
  code_args.error = err;

  api->PJRT_Error_GetCode(&code_args);

  PJRT_Error_Message_Args msg_args = {};
  msg_args.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
  msg_args.error = err;
  api->PJRT_Error_Message(&msg_args);
  std::string s(msg_args.message);

  PJRT_Error_Destroy_Args destroy_args = {};
  destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
  destroy_args.error = err;

  api->PJRT_Error_Destroy(&destroy_args);
  return s;
}

void JitManager::destroyLoadedExecutable(PJRT_LoadedExecutable *exe) {
  PJRT_LoadedExecutable_Destroy_Args ledargs = {
      .struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE,
      .executable = exe,
  };
  auto destroyErr = this->pjrtApi->PJRT_LoadedExecutable_Destroy(&ledargs);
  assert(!destroyErr);
  return;
}

PJRT_LoadedExecutable *
JitManager::compilePJRTExecutable(const std::string &func_code) {
  PJRT_Program program = (struct PJRT_Program){
      .struct_size = PJRT_Program_STRUCT_SIZE,
      .code = (char *)func_code.c_str(),
      .code_size = (size_t)func_code.size(),
      .format = "mlir",
      .format_size = (size_t)4 // Size of 'mlir' 4 chars
  };

  auto getCompileOptionsProto = [&]() -> std::string {
    std::vector<int> deviceIds;
    for (PJRT_Device *device : deviceManager.pjrtDevices_) {
      deviceIds.push_back(deviceManager.getDeviceId(device));
    }
    xla::CompileOptionsProto opts = getCompileOptions(deviceIds);

    DEBUG_PRINT("Before compile check: " << opts.DebugString());

    std::string buf;
    // SerializeToString(): This is protobuf's method inherited by
    // `CompileOptionProto`.
    if (!opts.SerializeToString(&buf)) {
      llvm::errs() << "Fail to serialize CompileOptionsProto\n";
      return "";
    }
    return buf;
  };

  // PJRT_Client_Compile will return a LoadedExecutable which can directly be
  // executed.
  auto buf = getCompileOptionsProto();
  PJRT_Client_Compile_Args compile_args = (struct PJRT_Client_Compile_Args){
      .struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE,
      .client = this->pjrtClient,
      .program = &program,
      .compile_options = (char *)buf.c_str(),
      .compile_options_size = (size_t)buf.size()};

  DEBUG_PRINT("This is the function we're going to compile: " + func_code);

  auto error = this->pjrtApi->PJRT_Client_Compile(&compile_args);
  if (error) {
    llvm::errs() << "Fail to compile XLA Executable: "
                 << getErrMsg(this->pjrtApi, error) << "\n";
    std::exit(EXIT_FAILURE);
  }

#ifdef ENABLE_XLA_DEBUG
  // Debugging the compiled executable
  PJRT_LoadedExecutable_GetExecutable_Args legeArgs = {
      .struct_size = PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE,
      .loaded_executable = compile_args.executable};
  auto legeErr = this->pjrtApi->PJRT_LoadedExecutable_GetExecutable(&legeArgs);
  assert(!legeErr && legeArgs.executable);

  PJRT_Executable_NumPartitions_Args npArgs = {
      .struct_size = PJRT_Executable_NumPartitions_Args_STRUCT_SIZE,
      .executable = legeArgs.executable};
  auto npErr = this->pjrtApi->PJRT_Executable_NumPartitions(&npArgs);
  assert(!npErr);
  DEBUG_PRINT(llvm::formatv("After compilation check: Num Partitions: {0}",
                            npArgs.num_partitions));

  PJRT_Executable_NumReplicas_Args nrArgs = {
      .struct_size = PJRT_Executable_NumReplicas_Args_STRUCT_SIZE,
      .executable = legeArgs.executable};
  auto nrErr = this->pjrtApi->PJRT_Executable_NumReplicas(&nrArgs);
  assert(!nrErr);
  DEBUG_PRINT(llvm::formatv("After compilation check: Num Replicas: {0}",
                            nrArgs.num_replicas));
#endif

  return compile_args.executable;
}

mlir::func::FuncOp JitManager::lowerToStableHLO(mlir::ModuleOp moduleOp) {
  // Lower JItCode to StableHLO
  mlir::PassManager pm(&this->context);
  // INFO: uncomment print pass when we need to debug the IR transformation
  auto &ctx = this->context;
  PRINT_PASS();
  pm.enableCrashReproducerGeneration("./crash_repro.mlir");

  bool hasWorkdistribute = false;
  moduleOp.walk([&](omp::WorkdistributeOp) {
    hasWorkdistribute = true;
    return mlir::WalkResult::interrupt();
  });
  createLowerToStableHLOPassPipeline(pm, hasWorkdistribute);
  if (mlir::failed(pm.run(moduleOp))) {
    llvm::errs() << "MLIR Pass Pipeline failed!\n";
    std::exit(EXIT_FAILURE);
  }
  auto kernelFunc = moduleOp.lookupSymbol<func::FuncOp>("main");
  assert(kernelFunc && "Kernel Func should be renamed as main!\n");
  return kernelFunc;
};

// A clone of source with the launch's by-value arguments annotated.
// Return OwningOpRef instead of a raw mlir::ModuleOp to keep the onwership
mlir::OwningOpRef<mlir::ModuleOp>
JitManager::preprocessModuleOp(mlir::ModuleOp source, int64_t NumArgs,
                               void **TgtArgs, void **ArgPtrs,
                               int64_t *ArgSizes, int64_t *ArgTypes,
                               llvm::ArrayRef<ArrayBounds> arrayBounds) {
  struct jitArg {
    void *hostPtr;
    void *tgtPtr;
    int64_t size;
    bool isLiteral;
  };

  auto packJitArg = [&]() {
    llvm::SmallVector<jitArg> args;
    args.resize(NumArgs);

    for (int i = 0; i < NumArgs; i++) {
      args[i] = jitArg{
          .hostPtr = ArgPtrs[i],
          .tgtPtr = TgtArgs[i],
          .size = ArgSizes[i],
          .isLiteral = isLiteralTy(ArgTypes[i]),
      };
    };
    return args;
  };

  auto insertJitInfo = [&](mlir::OpBuilder &builder, func::FuncOp kernelFunc,
                           llvm::SmallVector<jitArg> args) {
    auto ctx = builder.getContext();
    auto attrName = builder.getStringAttr(JIT_LITERAL_VAL_ATTR_NAME);
    for (int i = 0; i < args.size(); i++) {
      if (args[i].isLiteral) {
        std::uintptr_t literalAddr =
            reinterpret_cast<std::uintptr_t>(args[i].hostPtr);
        auto attr = IntegerAttr::get(IntegerType::get(ctx, sizeof(void *) * 8),
                                     literalAddr);
        kernelFunc.setArgAttr(i, attrName, attr);
      }
    }
    return;
  };

  mlir::OpBuilder builder(&this->context);
  // Use OweningOpRef so RAII can help to destroy the tree
  mlir::OwningOpRef<mlir::ModuleOp> moduleOpRef = source.clone();
  auto kernel = moduleOpRef->lookupSymbol<func::FuncOp>("kernel");
  assert(kernel && "FuncOp with name kernel should exist!");
  assert(kernel.getNumArguments() == NumArgs);
  auto jitArgs = packJitArg();
  insertJitInfo(builder, kernel, jitArgs);
  for (int i = 0; i < NumArgs; i++) {
    if (!arrayBounds[i].empty()) {
      kernel.setArgAttr(i, JIT_ARRAY_BOUNDS_ATTR_NAME,
                        builder.getDenseI64ArrayAttr(arrayBounds[i]));
    }
  }
  return moduleOpRef;
}

mlir::ModuleOp JitManager::annotateDeviceMeshInfo(mlir::ModuleOp moduleOp) {
  OpBuilder opBuilder(&context);
  context.getOrLoadDialect<mlir::sdy::SdyDialect>();

  mlir::OpBuilder::InsertionGuard lock(opBuilder);
  opBuilder.setInsertionPointToStart(moduleOp.getBody(0));

  // Mesh Constraints
  llvm::SmallVector<sdy::MeshAxisAttr> axes;
  axes.resize(sharder->meshAxes.size());
  for (int i = 0; i < sharder->meshAxes.size(); i++) {
    MeshAxis axis = sharder->meshAxes[i];
    axes[i] = sdy::MeshAxisAttr::get(&context, axis.name, axis.size);
  }
  mlir::sdy::MeshOp::create(opBuilder, moduleOp.getLoc(), sharder->meshName,
                            mlir::sdy::MeshAttr::get(&context, axes));
  return moduleOp;
}

// The plan a kernel is compiled with, by phase (see JitManager()).
KernelPlan JitManager::getKernelPlan(const KernelId &kernelId,
                                     func::FuncOp kernelFunc) {
  if (!programPlan) {
    return getDefaultReplicatedPlan(kernelFunc);
  }
  auto it = programPlan->find(kernelId);
  if (it == programPlan->end()) {
    llvm::errs() << "[sharding] kernel [";
    llvm::interleaveComma(kernelId, llvm::errs());
    llvm::errs() << "] is not in the kernel flow, it runs replicated\n";
    return getDefaultReplicatedPlan(kernelFunc);
  }
  return it->second;
}

/// 1. Figure out which arguments need to be trimmed (including shape arguments
/// and dead args annotated in MarkDeadArgPass)
/// 2. Trim the arguments
/// 3. Return the trimmed arg bitvector.
static llvm::BitVector
trimArgs(func::FuncOp kernelFunc,
         const llvm::DenseMap<uint32_t, bool> &shapeArgInfoMap,
         KernelIOShardings &ioShardings) {
  unsigned numArgs = kernelFunc.getNumArguments();
  auto ret =
      llvm::cast<func::ReturnOp>(kernelFunc.getBody().front().getTerminator());
  llvm::BitVector trimmed(numArgs);
  KernelIOShardings keptShardings;
  for (unsigned i = 0; i < numArgs; i++) {
    BlockArgument arg = kernelFunc.getArgument(i);
    bool isShape = shapeArgInfoMap.at(i);
    if (isShape || kernelFunc.getArgAttr(i, JIT_DEAD_ARG_ATTR_NAME)) {
      trimmed.set(i);
      continue;
    }
    keptShardings.inputs.push_back(ioShardings.inputs[i]);
    keptShardings.outputs.push_back(ioShardings.outputs[i]);
  }
  ioShardings = std::move(keptShardings);
  if (trimmed.none()) {
    return trimmed;
  }

  ret->eraseOperands(trimmed);
  if (failed(kernelFunc.eraseArguments(trimmed)) ||
      failed(kernelFunc.eraseResults(trimmed))) {
    kernelFunc.emitError("cannot erase the trimmed arguments");
    std::exit(EXIT_FAILURE);
  }
  // AliasingPass donated argument i to result i: renumber by the new index.
  OpBuilder builder(kernelFunc.getContext());
  for (unsigned i = 0; i < kernelFunc.getNumArguments(); i++) {
    if (kernelFunc.getArgAttr(i, ALIASING_ATTRIBUTE)) {
      kernelFunc.setArgAttr(i, ALIASING_ATTRIBUTE,
                            builder.getI64IntegerAttr(i));
    }
  }
  return trimmed;
}

L2JitMetas *
JitManager::createL2JitMetas(const llvm::SmallVector<uint64_t, 128> &key,
                             mlir::func::FuncOp kernelFunc,
                             const L1JitMetas *l1) {
  // The L2 key with the JitCode address (key[0]), which changes between runs,
  // replaced by the hash of the JitCode text.
  KernelId kernelId(key.begin(), key.end());
  kernelId[0] = l1->kernelFingerprint;

  // Recorded before annotatePlan: the flow keeps the StableHLO before sharding.
  if (flowRecorder) {
    flowRecorder->addKernel(kernelId, kernelFunc);
  }
  KernelPlan plan = getKernelPlan(kernelId, kernelFunc);

  auto moduleOp = kernelFunc->getParentOfType<mlir::ModuleOp>();
  moduleOp = annotateDeviceMeshInfo(moduleOp);
  KernelIOShardings ioShardings =
      annotatePlan(kernelFunc, plan, sharder->meshName);
  // After the flow and the plan, which index the arguments before trimming.
  llvm::BitVector trimmedArgs =
      trimArgs(kernelFunc, l1->shapeArgInfoMap, ioShardings);
  auto kernelFuncStr = getMLIROperationAsString(moduleOp);
  auto exec = this->compilePJRTExecutable(kernelFuncStr);

  auto funcTypes = kernelFunc.getFunctionType().getInputs();
  std::vector<mlir::Type> argTypesVec(funcTypes.begin(), funcTypes.end());
  L2JitMetas l2Cache(exec, std::move(argTypesVec), std::move(kernelFuncStr),
                     std::move(ioShardings), std::move(trimmedArgs),
                     std::move(kernelId));
  return cacheManager.insertL2CacheAndReturn(
      key, std::move(l2Cache),
      [this](PJRT_LoadedExecutable *e) { this->destroyLoadedExecutable(e); });
};

void JitManager::recordLaunch(const L2JitMetas *l2Cache, int64_t NumArgs,
                              void **ArgPtrs, int64_t *ArgTypes) {
  if (flowRecorder) {
    flowRecorder->addLaunch(l2Cache->kernelId, NumArgs, ArgPtrs, ArgTypes);
  }
}

// Parse the JitCode, and find the arguments that are array descriptors.
L1JitMetas JitManager::parseKernel(void *JitCode) {
  char *JitCodeC = reinterpret_cast<char *>(JitCode);
  mlir::ParserConfig parserConfig(&this->context);
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(JitCodeC, parserConfig);
  if (!module) {
    llvm::errs() << "Module not extracted!\n";
    std::exit(EXIT_FAILURE);
  }

  // flang also adds an argument for the data of every descriptor, but
  // libomptarget does not pass it and the kernel does not use it:
  //   %arg1: !fir.ref<!fir.box<!fir.heap<!fir.array<?xf64>>>>,
  //   %arg2: !fir.llvm_ptr<!fir.ref<!fir.array<?xf64>>>
  auto kernelFunc = module->lookupSymbol<func::FuncOp>("kernel");
  assert(kernelFunc && "FuncOp with name kernel should exist!");
  llvm::BitVector notPassed(kernelFunc.getNumArguments());
  for (BlockArgument arg : kernelFunc.getArguments()) {
    if (llvm::isa<fir::LLVMPointerType>(arg.getType()) && arg.use_empty()) {
      notPassed.set(arg.getArgNumber());
    }
  }
  if (failed(kernelFunc.eraseArguments(notPassed))) {
    std::exit(EXIT_FAILURE);
  }

  llvm::BitVector descriptorArgs(kernelFunc.getNumArguments());
  for (BlockArgument arg : kernelFunc.getArguments()) {
    if (fir::isBoxAddressOrValue(arg.getType())) {
      descriptorArgs.set(arg.getArgNumber());
    }
  }
  return L1JitMetas{.module = std::move(module),
                    .kernelFingerprint = std::hash<std::string>{}(JitCodeC),
                    .shapeArgInfoMap = llvm::DenseMap<uint32_t, bool>(),
                    .descriptorArgs = std::move(descriptorArgs)};
}

// Replace every descriptor with the array it describes, so that everything
// after this sees the same as for an explicit-shape array: the address of its
// data on the device and on the host, and its size.
static llvm::SmallVector<ArrayBounds>
resolveDescriptors(const llvm::BitVector &descriptorArgs, void **TgtArgs,
                   void **ArgPtrs, int64_t *ArgSizes) {
  llvm::SmallVector<ArrayBounds> arrayBounds(descriptorArgs.size());
  for (unsigned i : descriptorArgs.set_bits()) {
    // libomptarget has set the address in the copy for the device.
    const auto *descriptor = static_cast<const CFI_cdesc_t *>(TgtArgs[i]);
    const auto *hostDescriptor = static_cast<const CFI_cdesc_t *>(ArgPtrs[i]);
    int64_t bytes = descriptor->elem_len;
    for (int dim = 0; dim < descriptor->rank; dim++) {
      const CFI_dim_t &bound = descriptor->dim[dim];
      if (bound.extent > 1 && bound.sm != bytes) {
        llvm::errs() << "Argument " << i << " is an array section that is not "
                     << "contiguous, this is not supported.\n";
        std::exit(EXIT_FAILURE);
      }
      arrayBounds[i].append({bound.lower_bound, bound.extent});
      bytes *= bound.extent;
    }
    TgtArgs[i] = descriptor->base_addr;
    ArgPtrs[i] = hostDescriptor->base_addr;
    ArgSizes[i] = bytes;
  }
  return arrayBounds;
}

L2JitMetas *JitManager::getOrCompileKernel(void *JitCode, int64_t NumArgs,
                                           void **TgtArgs, int64_t *ArgSizes,
                                           void **ArgPtrs, int64_t *ArgTypes) {
  auto getShapeArgInfoMap =
      [&](func::FuncOp funcOp) -> llvm::DenseMap<uint32_t, bool> {
    llvm::DenseMap<uint32_t, bool> shapeArgInfoMap;
    for (uint32_t i = 0; i < funcOp.getNumArguments(); i++) {
      if (funcOp.getArgAttrOfType<UnitAttr>(i, JIT_SHAPE_ARG_ATTR_NAME) &&
          funcOp.getArgAttrOfType<IntegerAttr>(i, JIT_LITERAL_VAL_ATTR_NAME)) {
        shapeArgInfoMap[i] = true;
      } else {
        shapeArgInfoMap[i] = false;
      }
    }
    return shapeArgInfoMap;
  };

  const L1JitMetas *l1Cache = cacheManager.tryGetL1JitMetas(JitCode);
  if (l1Cache) {
    auto arrayBounds = resolveDescriptors(l1Cache->descriptorArgs, TgtArgs,
                                          ArgPtrs, ArgSizes);
    auto l2CacheKey =
        cacheManager.getL2JitMetasKey(NumArgs, TgtArgs, ArgSizes, JitCode,
                                      l1Cache->shapeArgInfoMap, arrayBounds);
    auto *l2Cache = cacheManager.tryGetL2JitMetas(l2CacheKey);
    if (l2Cache) {
      // L1Cache hit, L2Cache hit
      return l2Cache;
    } else {
      // L1Cache hit, L2Cache does not hit
      //
      auto moduleRef =
          preprocessModuleOp(l1Cache->module.get(), NumArgs, TgtArgs, ArgPtrs,
                             ArgSizes, ArgTypes, arrayBounds);
      auto kernelFunc = lowerToStableHLO(moduleRef.get());
      return createL2JitMetas(l2CacheKey, kernelFunc, l1Cache);
    }
  } else {
    // Neither L1Cache nor L2Cache hit: parse the JitCode, and save it with
    // what the first lowering tells about the arguments.
    L1JitMetas kernel = parseKernel(JitCode);
    auto arrayBounds =
        resolveDescriptors(kernel.descriptorArgs, TgtArgs, ArgPtrs, ArgSizes);
    auto moduleRef =
        preprocessModuleOp(kernel.module.get(), NumArgs, TgtArgs, ArgPtrs,
                           ArgSizes, ArgTypes, arrayBounds);
    auto kernelFunc = lowerToStableHLO(moduleRef.get());

    kernel.shapeArgInfoMap = getShapeArgInfoMap(kernelFunc);
    auto l2Key =
        cacheManager.getL2JitMetasKey(NumArgs, TgtArgs, ArgSizes, JitCode,
                                      kernel.shapeArgInfoMap, arrayBounds);
    const L1JitMetas *l1 =
        cacheManager.saveL1JitMetas(JitCode, std::move(kernel));
    return createL2JitMetas(l2Key, kernelFunc, l1);
  }
}

void JitManager::moveDataToHostBuffer(void *hostPtr, size_t size) {
  deviceManager.moveDataToHostBuffer(hostPtr, size);
}

void JitManager::destroyHostBoundBuffers(void *hostPtr) {
  deviceManager.destroyHostBoundBuffers(hostPtr);
}

bool JitManager::invalidateCachedDeviceBuffers(void *forgedTgtPtr,
                                               size_t size) {
  return deviceManager.invalidateDeviceBuffers(forgedTgtPtr, size);
}

// Coordinates of a device in the mesh; devices are numbered row-major (the
// last mesh axis varies fastest), as in Shardy's default device order.
// e.g. mesh {2, 3}: device 4 -> (1, 1).
static llvm::SmallVector<size_t>
getDevPosInMesh(size_t devIdx, llvm::ArrayRef<uint32_t> deviceMesh) {
  llvm::SmallVector<size_t> devPos(deviceMesh.size());
  for (int i = static_cast<int>(deviceMesh.size()) - 1; i >= 0; i--) {
    devPos[i] = devIdx % deviceMesh[i];
    devIdx /= deviceMesh[i];
  }
  return devPos;
}

// The shard a device at devPos holds: [start, end) on each dim. The axes of a
// dim sharding go from major to minor, so the shard index along that dim is
// mixed-radix over them, indexed by each axis's position in the mesh.
// e.g. mesh {a: 2, b: 3}, dim sharding {b, a}: shard = pos[b] * 2 + pos[a].
static ShardSlices getShardSlices(llvm::ArrayRef<int64_t> shape,
                                  const TensorSharding &sharding,
                                  llvm::ArrayRef<size_t> devPos) {
  assert(sharding.size() == shape.size() && "sharding rank mismatch");
  ShardSlices slices(shape.size());
  for (size_t dim = 0; dim < shape.size(); dim++) {
    size_t shardIdx = 0;
    size_t numShards = 1;
    for (const MeshAxis &axis : sharding[dim]) {
      shardIdx = shardIdx * axis.size + devPos[axis.ordinal];
      numShards *= axis.size;
    }
    size_t step = shape[dim] / numShards;
    slices[dim] = {shardIdx * step, (shardIdx + 1) * step};
  }
  return slices;
}

void JitManager::prepareInputBuffers(
    const TensorDesc *args, const unsigned int count,
    std::vector<std::vector<PJRT_Buffer *>> &inBuffers,
    const TensorShardings &sd) {
  // TODO: be compatible with existing plugins.
  // currently only consider TPU runtime plugin

  // The device buffer cache is keyed by address only. If the cached tensor has
  // another shape or sharding than this launch needs, write it back to the
  // host copy (it may be newer than the host copy) and drop it, so the loop
  // below uploads it again. e.g. QVV(NVIR,iQVV,NVIR) is at the same address
  // for every call, cached as [380,1,380] and now needed as [380,2,380].
  // Done before the loop so that no device holds a buffer that gets dropped.
  for (unsigned argIdx = 0; argIdx < count; argIdx++) {
    const TensorDesc &arg = args[argIdx];
    if (arg.isLiteral) {
      continue;
    }
    // The kernel may write to arg, so no other cached tensor may share its
    // memory, e.g. k1(a(1,3)) after k2(a). Two args of this launch can only
    // share memory that is not written to (a rule of Fortran).
    size_t argBytes = getDTypeSizeInByte(arg.dtype);
    for (int64_t dimSize : arg.shape) {
      argBytes *= dimSize;
    }
    for (auto [dataSrc, cachedSize] :
         deviceManager.deviceBuffersCache.findOverlapping(arg.data, argBytes)) {
      if (dataSrc != arg.data) {
        deviceManager.writeBack(dataSrc);
        deviceManager.deviceBuffersCache.deleteEntry(dataSrc,
                                                     deviceManager.api_);
      }
    }
    auto cached = deviceManager.deviceBuffersCache.getBuffers(arg.data);
    if (!cached.has_value()) {
      continue;
    }
    bool same = true;
    for (size_t devIdx = 0; devIdx < cached->size(); devIdx++) {
      const DeviceBufferSlot &slot = (*cached)[devIdx];
      if (slot.bufferPtr == nullptr) {
        continue;
      }
      auto devPos = getDevPosInMesh(devIdx, sharder->deviceMesh);
      if (llvm::ArrayRef<int64_t>(slot.fullShape) !=
              llvm::ArrayRef<int64_t>(arg.shape) ||
          slot.slices != getShardSlices(arg.shape, sd[argIdx], devPos)) {
        same = false;
      }
    }
    if (same) {
      continue;
    }
    // if the shard slice we want is not the one in the device buffer cache, we
    // need to write the dirty back to the host and invalidate the buffer!
    // TODO: we can actually check if the device buffer is dirty, else we can
    // directly invalidate it. ignore if we have better way to do this.
    deviceManager.writeBack(arg.data);
    deviceManager.deviceBuffersCache.deleteEntry(arg.data,
                                                 deviceManager.api_);
  }

  // TODO: this should be parallelized
  for (size_t devIdx = 0; devIdx < sharder->deviceCount; devIdx++) {
    auto devPos = getDevPosInMesh(devIdx, sharder->deviceMesh);
    for (unsigned argIdx = 0; argIdx < count; argIdx++) {
      const TensorDesc &arg = args[argIdx];
      // Only by-value arguments carry their value in `data`. A mapped scalar
      // (e.g. map(tofrom: E2)) is also rank 0, but `data` points to it.
      if (arg.isLiteral) {
        inBuffers[devIdx][argIdx] =
            deviceManager.createLiteralBuffer(devIdx, arg);
        continue;
      }
      ShardSlices slices = getShardSlices(arg.shape, sd[argIdx], devPos);
      inBuffers[devIdx][argIdx] = deviceManager.moveDataSegsToDevice(
          devIdx, arg.data, arg.shape, slices, arg.dtype);
    }
  }
}

void JitManager::executeOnMultiDevices(PJRT_LoadedExecutable *exe,
                                       PJRT_Buffer ***argLists,
                                       PJRT_Buffer **const *outLists,
                                       const int in_args_count) {
  PJRT_ExecuteOptions execute_options = {
      .struct_size = PJRT_ExecuteOptions_STRUCT_SIZE,
  };
  const int deviceCount = this->deviceManager.pjrtDevices_.size();
  llvm::SmallVector<PJRT_Event *> deviceCompleteEvents(deviceCount);

  PJRT_LoadedExecutable_Execute_Args leeas = {
      .struct_size =
          PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE, // function and args
      .executable = exe,
      .options = &execute_options,
      .argument_lists = argLists, // [deviceCount][argCount],
      .num_devices = (size_t)deviceCount,
      .num_args = (size_t)in_args_count,
      .output_lists = outLists,
      .device_complete_events = deviceCompleteEvents.data(),
      .execute_device = nullptr,
  };

  auto executeErr = pjrtApi->PJRT_LoadedExecutable_Execute(&leeas);
  if (executeErr) {
    std::cerr << "[Error] Execute LoadedExecutable: "
              << JitManager::getErrMsg(pjrtApi, executeErr) << "\n";
    std::exit(EXIT_FAILURE);
  }

  for (int i = 0; i < deviceCount; i++) {
    if (leeas.device_complete_events != nullptr &&
        leeas.device_complete_events[i] != nullptr) {
      PJRT_Event_Await_Args waitArgs = {
          .struct_size = PJRT_Event_Await_Args_STRUCT_SIZE,
          .event = leeas.device_complete_events[i]};
      pjrtApi->PJRT_Event_Await(&waitArgs);
      PJRT_Event_Destroy_Args eda = {.struct_size =
                                         PJRT_Event_Destroy_Args_STRUCT_SIZE,
                                     .event = leeas.device_complete_events[i]};
      pjrtApi->PJRT_Event_Destroy(&eda);
    }
  }
}

// TODO: this only works when using the TPU plugin, where all the memory
void JitManager::manageOutBuffers(int inArgsCount,
                                  PJRT_Buffer **const *outsBuffersList,
                                  TensorDesc *inputArgs, TensorDesc *outputArgs,
                                  const TensorShardings &outputShardings) {

  for (int devIdx = 0; devIdx < this->deviceManager.pjrtDevices_.size();
       devIdx++) {
    auto devPos = getDevPosInMesh(devIdx, sharder->deviceMesh);
    for (int argIdx = 0; argIdx < inArgsCount; argIdx++) {
      auto inputArg = inputArgs[argIdx];
      if (inputArg.isLiteral) {
        deviceManager.destroyPJRTBuffer(this->pjrtApi,
                                        outsBuffersList[devIdx][argIdx]);
        continue;
      }
      // Result i is written back to argument i, so it has argument i's shape.
      ShardSlices slices =
          getShardSlices(inputArg.shape, outputShardings[argIdx], devPos);
      deviceManager.moveOutBuffersToDeviceBufferMap(
          devIdx, inputArg.data, argIdx, outsBuffersList, inputArg.shape,
          slices, getDTypeSizeInByte(inputArg.dtype));
    }
  }
}

void JitManager::launch(const L2JitMetas *l2Cache, KernelArgs *kernelArgs) {
  DEBUG_PRINT("Enter launchKernelOnMultiDevices");
  // TODO: improve this when it becomes slow
  // InputBufs[deviceId][argIdx]
  std::vector<std::vector<PJRT_Buffer *>> inputBufs(
      deviceManager.pjrtDevices_.size(),
      std::vector<PJRT_Buffer *>(kernelArgs->inputArgCount));

  // Move data from input data `offloading -> inputArgs` to `inputBufs`.
  // InputBufs are buffers in each devices.
  DEBUG_PRINT("Before manage input buffers");
  {
    PROFILE_SCOPE("prepare", Phase::EXECUTION_BUFFER_PREPARE);
    prepareInputBuffers(kernelArgs->inputArgs, kernelArgs->inputArgCount,
                        inputBufs, l2Cache->ioShardings.inputs);
  }
  DEBUG_PRINT("Finish manage input buffers");

  PJRT_Buffer ***inputBufsList;
  std::vector<PJRT_Buffer **> rawInputBufs(inputBufs.size());
  for (int i = 0; i < inputBufs.size(); i++) {
    rawInputBufs[i] = inputBufs[i].data();
  }
  inputBufsList = rawInputBufs.data();

  std::vector<std::vector<PJRT_Buffer *>> outputArgsBufs(
      deviceManager.pjrtDevices_.size(),
      std::vector<PJRT_Buffer *>(kernelArgs->outputArgCount));

  // outputBufsList stores the data handler for each output on each device.
  // [device][argIdx]
  PJRT_Buffer **const *outputBufsList;
  std::vector<PJRT_Buffer **> rawOutputBufs(outputArgsBufs.size());
  for (int i = 0; i < outputArgsBufs.size(); i++) {
    rawOutputBufs[i] = outputArgsBufs[i].data();
  }
  outputBufsList = rawOutputBufs.data();

  DEBUG_PRINT("Before executing");
  {
    PROFILE_SCOPE("execute", Phase::EXECUTION_RUN);
    executeOnMultiDevices(l2Cache->exe, inputBufsList, outputBufsList,
                          kernelArgs->inputArgCount);
  }
  DEBUG_PRINT("Finish executing");

  // move data back to the host
  {
    PROFILE_SCOPE("manageOut", Phase::EXECUTION_BUFFER_CLEARUP);
    manageOutBuffers(kernelArgs->inputArgCount, outputBufsList,
                     kernelArgs->inputArgs, kernelArgs->outputArgs,
                     l2Cache->ioShardings.outputs);
  }
  DEBUG_PRINT("Finish manage out buffers");
  return;
}
