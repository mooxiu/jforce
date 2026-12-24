// Definitions of all jforce passes. mlir-tblgen generates Passes.h.inc from
// this file: createXxxPass(), registerXxxPass(), registerAllJitPasses() and
// the base classes xla_jit::impl::XxxPassBase.

#ifndef JFORCE_TRANSFORM_PASSES_TD
#define JFORCE_TRANSFORM_PASSES_TD

include "mlir/Pass/PassBase.td"

//===----------------------------------------------------------------------===//
// HLFIR / FIR
//===----------------------------------------------------------------------===//

def CleanTempsPass : Pass<"jforce-clean-temps", "::mlir::func::FuncOp"> {
  let summary = "Fold redeclared variables and unused temporaries in HLFIR";
}

def AnnotatePass : Pass<"jforce-annotate", "::mlir::func::FuncOp"> {
  let summary = "Mark the arguments that determine array shapes";
}

def DescriptorArgsPass: Pass<"jforce-descriptor-args", "::mlir::func::FuncOp"> {
  let summary = "Parse descriptor info and rewrite with static shape info";
}

def PropagateConstantsPass
    : Pass<"jforce-propagate-constants", "::mlir::func::FuncOp"> {
  let summary = "Replace loads of shape arguments with their literal values";
}

def ShapeInferPass : Pass<"jforce-shape-infer", "::mlir::func::FuncOp"> {
  let summary = "Infer static shapes for dynamically shaped arrays";
}

def FoldRepeatConversionsPass
    : Pass<"jforce-fold-conversion", "::mlir::func::FuncOp"> {
  let summary = "Fold a fir.convert that is converted back after fir.declare";
}

def CleanFIRLoopPass : Pass<"jforce-clean-fir-loop", "::mlir::func::FuncOp"> {
  let summary = "Remove iter_args and negative steps from fir.do_loop";
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::memref::MemRefDialect"
  ];
}

def MemOpsFoldingPass : Pass<"jforce-mem-ops-folding", "::mlir::func::FuncOp"> {
  let summary = "Fold redundant loads and stores of the same address";
  let dependentDialects = ["::mlir::memref::MemRefDialect"];
}

def OptimizeMemOpsPass
    : Pass<"jforce-optimize-mem-ops", "::mlir::func::FuncOp"> {
  let summary = "Hoist loads and stores out of loops "
                "(deprecated: use jforce-mem-ops-folding)";
  let dependentDialects = ["::mlir::memref::MemRefDialect"];
}

def CleanFIROpsPass : Pass<"jforce-clean-fir-op", "::mlir::func::FuncOp"> {
  let summary = "Replace fir.convert and fir.no_reassoc with arith operations";
  let dependentDialects = ["::mlir::memref::MemRefDialect"];
}

def IfConversionPass : Pass<"jforce-if-conversion", "::mlir::func::FuncOp"> {
  let summary = "Hoist loads and sink stores of if operations "
                "(deprecated: use enzyme-fold-scf-if)";
  let dependentDialects = [
    "::hlfir::hlfirDialect",
    "::fir::FIROpsDialect"
  ];
}

//===----------------------------------------------------------------------===//
// SCF / Affine
//===----------------------------------------------------------------------===//

def FoldSCFIfPass : Pass<"enzyme-fold-scf-if", "::mlir::func::FuncOp"> {
  let summary = "Fold scf.if into arith.select";
}

def PolygeistMem2RegPass : Pass<"enzyme-mem2reg", "::mlir::func::FuncOp"> {
  let summary = "Forward memref stores to loads and remove unused memrefs";
}

def LoopSinkingPass : Pass<"jforce-loop-sink", "::mlir::func::FuncOp"> {
  let summary = "Sink operations into the inner loop to form perfect nests";
  let dependentDialects = [
    "::mlir::affine::AffineDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::func::FuncDialect",
    "::mlir::arith::ArithDialect"
  ];
}

def RecognizeMinMaxPass
    : Pass<"jforce-recognize-minmax", "::mlir::func::FuncOp"> {
  let summary = "Turn arith.cmpf + arith.select in loops into min / max";
  let dependentDialects = [
    "::mlir::affine::AffineDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::func::FuncDialect",
    "::mlir::arith::ArithDialect"
  ];
}

def OutlineAffinePass : Pass<"jforce-outline-affine", "::mlir::ModuleOp"> {
  let summary = "Outline loop nests into separate functions";
  let dependentDialects = [
    "::mlir::affine::AffineDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::func::FuncDialect",
    "::mlir::arith::ArithDialect",
    "::mlir::scf::SCFDialect"
  ];
}

def AffineCFGPass : Pass<"enzyme-affinecfg", "::mlir::ModuleOp"> {
  let summary = "Raise to affine operations and parallelize affine loops";
  let dependentDialects = ["::mlir::affine::AffineDialect"];
}

//===----------------------------------------------------------------------===//
// Raising to StableHLO
//===----------------------------------------------------------------------===//

def AffineToStableHLORaisingPass
    : Pass<"enzyme-affine-to-stablehlo", "::mlir::ModuleOp"> {
  let summary = "Raise functions of affine loops to StableHLO";
  let dependentDialects = [
    "::mlir::stablehlo::StablehloDialect",
    "::mlir::memref::MemRefDialect"
  ];
  let options = [
    Option<"err_if_not_fully_raised", "err_if_not_fully_raised", "bool",
           /*default=*/"true",
           "Whether to throw a pass error if not fully raised">,
    Option<"enable_lockstep_for", "enable_lockstep_for", "bool",
           /*default=*/"true",
           "Whether to enable the lockstep for raising">,
    Option<"dump_failed_lockstep", "dump_failed_lockstep", "bool",
           /*default=*/"false",
           "Whether to dump failed lockstep">,
    Option<"strip_llvm_debuginfo", "strip_llvm_debuginfo", "bool",
           /*default=*/"false",
           "Whether to strip llvm debug info">,
    Option<"prefer_while_raising", "prefer_while_raising", "bool",
           /*default=*/"true",
           "Whether to prefer raising to while instead of unrolling">
  ];
}

def ArithRaisingPass : Pass<"enzyme-arith-raise", "::mlir::func::FuncOp"> {
  let summary = "Raise arith and math operations on tensors to StableHLO";
  let dependentDialects = ["::mlir::stablehlo::StablehloDialect"];
}

// Implemented by SwitchOutlineFuncPass.cpp.
def RemergePass : Pass<"jforce-switch-outline-function", "::mlir::ModuleOp"> {
  let summary = "Call the raised StableHLO functions instead of the outlined "
                "ones";
  let dependentDialects = [
    "::mlir::bufferization::BufferizationDialect",
    "::mlir::memref::MemRefDialect"
  ];
}

def WorkdistributeToStableHLOPass
    : Pass<"jforce-translate", "::mlir::ModuleOp"> {
  let summary = "Translate workdistribute kernels to StableHLO "
                "(replaced by jforce-translatev2)";
  let dependentDialects = [
    "::mlir::stablehlo::StablehloDialect",
    "::mlir::bufferization::BufferizationDialect"
  ];
}

def TranslatePass : Pass<"jforce-translatev2", "::mlir::ModuleOp"> {
  let summary = "Translate kernel functions to StableHLO";
  let dependentDialects = ["::mlir::stablehlo::StablehloDialect"];
}

//===----------------------------------------------------------------------===//
// StableHLO
//===----------------------------------------------------------------------===//

def DotFormationPass : Pass<"jforce-dot-formation", "::mlir::func::FuncOp"> {
  let summary = "Turn reduce(add, multiply) contractions into dot_general";
}

def AliasingPass : Pass<"jforce-aliasing", "::mlir::func::FuncOp"> {
  let summary = "Donate the buffers of the array arguments";
}

def MarkDeadArgsPass : Pass<"jforce-mark-dead-args", "::mlir::func::FuncOp"> {
  let summary = "Mark the by-value arguments the kernel does not read";
}

def TrimArgsPass : Pass<"jforce-trim-args", "::mlir::func::FuncOp"> {
  let summary = "Remove the arguments the kernel does not read (deprecated)";
}

def StencilOptimizationPass : Pass<"jforce-stencil-optimization", "::mlir::func::FuncOp"> {
  let summary = "Optimize stencil logic to avoid all-gather";
  let options = [
    Option<"minWrittenFraction", "min-written-fraction", "double",
           /*default=*/"0.75",
           "Rewrite only updates that write at least this fraction of the "
           "array (0: any size)">
  ];
}

def OptimizeCommunicationPass : Pass<"jforce-optimize-communication", "::mlir::func::FuncOp"> {
  let summary = "Align stencil updates with the shards of the array, for split arrays";
  let options = [
    Option<"maxExtraPercent", "max-extra-percent", "int", /*default=*/"100",
           "Rewrite only updates whose array has at most this many percent "
           "more elements than they write">
  ];
}
#endif // JFORCE_TRANSFORM_PASSES_TD
