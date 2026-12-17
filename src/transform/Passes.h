#ifndef PASSES_H
#define PASSES_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace xla_jit {
// createXxxPass(), registerXxxPass() and registerAllJitPasses(), generated from
// Passes.td.
#define GEN_PASS_DECL
#define GEN_PASS_REGISTRATION
#include "transform/Passes.h.inc"

// td cannot express [[deprecated]], so these are declared again.
[[deprecated("Avoid use this")]]
std::unique_ptr<mlir::Pass> createTrimArgsPass();
[[deprecated("Should use MemOpsFoldingPass instead")]]
std::unique_ptr<mlir::Pass> createOptimizeMemOpsPass();
[[deprecated("Should use FoldSCFIfPass of EnzymeJAX")]]
std::unique_ptr<mlir::Pass> createIfConversionPass();
} // namespace xla_jit

#endif
