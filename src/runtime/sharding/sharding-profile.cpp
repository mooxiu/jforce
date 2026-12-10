#include "sharding-profile.h"
#include "mlir/IR/OperationSupport.h"
#include "support/utilities.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdlib>
#include <fstream>
#include <nlohmann/json.hpp>
#include <utility>

// StableHLO of a kernel as text, in generic form without locations, so that
// the tuner can parse it back.
static std::string serializeFunction(func::FuncOp kernel) {
  std::string text;
  llvm::raw_string_ostream os(text);
  OpPrintingFlags flags;
  flags.useLocalScope();
  flags.enableDebugInfo(false);
  flags.printGenericOpForm();
  kernel.print(os, flags);
  return text;
}

FlowRecorder::FlowRecorder(std::string flowFilePath)
    : flowFilePath(std::move(flowFilePath)) {}

FlowRecorder::~FlowRecorder() {
  nlohmann::json kernels = nlohmann::json::array();
  for (const auto &[kernelKey, stablehlo] : flow.kernels) {
    kernels.push_back({{"key", kernelKey}, {"stablehlo", stablehlo}});
  }
  nlohmann::json launches = nlohmann::json::array();
  for (const KernelLaunch &launch : flow.launches) {
    launches.push_back(
        {{"kernel", launch.kernel}, {"arrays", launch.arrayIds}});
  }
  nlohmann::json data = {{"kernels", std::move(kernels)},
                         {"launches", std::move(launches)}};

  std::ofstream out(flowFilePath, std::ios::trunc);
  if (!out) {
    llvm::errs() << "Cannot write the kernel flow to " << flowFilePath << "\n";
    return;
  }
  out << data.dump(2);
}

void FlowRecorder::addKernel(const FlowKey &kernelKey, func::FuncOp kernel) {
  flow.kernels[kernelKey] = serializeFunction(kernel);
}

void FlowRecorder::addLaunch(const FlowKey &kernelKey, int64_t NumArgs,
                             void **ArgPtrs, int64_t *ArgTypes) {
  KernelLaunch launch{kernelKey, {}};
  for (int64_t i = 0; i < NumArgs; i++) {
    if (isLiteralTy(ArgTypes[i])) {
      launch.arrayIds.push_back(-1);
      continue;
    }
    int64_t nextId = arrayIdsByHostPtr.size();
    launch.arrayIds.push_back(
        arrayIdsByHostPtr.try_emplace(ArgPtrs[i], nextId).first->second);
  }
  flow.launches.push_back(std::move(launch));
}

KernelFlow loadKernelFlow(const std::string &flowFilePath) {
  std::ifstream in(flowFilePath);
  if (!in) {
    llvm::errs() << "Cannot read the kernel flow from " << flowFilePath << "\n";
    std::exit(EXIT_FAILURE);
  }
  nlohmann::json data = nlohmann::json::parse(in);

  KernelFlow flow;
  for (const nlohmann::json &kernel : data.at("kernels")) {
    flow.kernels[kernel.at("key").get<FlowKey>()] =
        kernel.at("stablehlo").get<std::string>();
  }
  for (const nlohmann::json &launch : data.at("launches")) {
    flow.launches.push_back(
        KernelLaunch{launch.at("kernel").get<FlowKey>(),
                     launch.at("arrays").get<std::vector<int64_t>>()});
  }
  return flow;
}
