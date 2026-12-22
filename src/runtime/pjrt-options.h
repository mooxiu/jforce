#ifndef PJRT_OPTIONS_H
#define PJRT_OPTIONS_H

#include "xla/pjrt/proto/compile_options.pb.h"

#include <vector>

// What jforce gives XLA besides the program. tools/calibrate uses the same, so
// that the speeds it measures are the ones jforce gets.

// Set the NCCL and XLA environment variables. Call before loading the PJRT
// plugin.
void setXlaEnvironment();

// The compile options of an SPMD program whose partition i runs on the device
// with id deviceIds[i].
xla::CompileOptionsProto getCompileOptions(const std::vector<int> &deviceIds);

#endif
