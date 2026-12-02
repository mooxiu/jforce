#include "sharder.h"
#include "support/utilities.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cstdlib>
#include <sstream>

// TODO: currently we only do 1D sharding, the deviceCount is automatically be
// comes the mesh
Sharder::Sharder(uint32_t deviceCount) {
  DEBUG_PRINT(
      llvm::formatv("Initializing Sharder. We got {0} devices.", deviceCount));
  this->deviceCount = deviceCount;
  this->deviceMesh = {deviceCount};

  std::stringstream name;
  name << "dummyMesh";
  this->meshName = name.str();

  llvm::SmallVector<MeshAxis> meshAxes;
  meshAxes.reserve(deviceCount);
  for (int i = 0; i < deviceMesh.size(); i++) {
    meshAxes.emplace_back(llvm::formatv("axis-{0}", i), i, deviceMesh[i]);
  }
  this->meshAxes = std::move(meshAxes);

  if (std::any_of(deviceMesh.begin(), deviceMesh.end(),
                  [](uint32_t i) { return i == 0; })) {
    llvm::errs() << "Invalid mesh, should not have 0\n";
    std::exit(EXIT_FAILURE);
  }
}
