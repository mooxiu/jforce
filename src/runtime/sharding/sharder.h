#ifndef SHARDER_H
#define SHARDER_H

#include <cstdint>
#include <string>
#include "llvm/ADT/SmallVector.h"
#include "sharding-types.h"

class Sharder {
  friend class JitManager;

public:
  explicit Sharder(uint32_t deviceCount);
  Sharder(const Sharder &) = delete;
  Sharder &operator=(const Sharder &) = delete;

private:
  uint32_t deviceCount;
  std::string meshName;
  llvm::SmallVector<uint32_t> deviceMesh;
  llvm::SmallVector<MeshAxis> meshAxes;
};

#endif
