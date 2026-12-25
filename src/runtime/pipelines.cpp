#include "pipelines.h"
#include "flang/Optimizer/HLFIR/Passes.h"
#include "flang/Optimizer/Transforms/Passes.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Dialect/Affine/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/Transforms/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "../transform/Passes.h"
#include "stablehlo/transforms/optimization/Passes.h"

void createLowerToFixedShapedIRPipeline(PassManager& pm) {
  auto &nestedPMPhase1 = pm.nest<mlir::func::FuncOp>();
  // nestedPMPhase1.addPass(xla_jit::createCleanTempsPass());
  nestedPMPhase1.addPass(xla_jit::createDescriptorArgsPass());
  // x**2 -> x*x, StableHLO has no integer power of a float.
  math::MathExpandOpsPassOptions expandOptions;
  expandOptions.opMnemonics = {"fpowi"};
  nestedPMPhase1.addPass(math::createMathExpandOpsPass(expandOptions));
  nestedPMPhase1.addPass(createCanonicalizerPass());
  nestedPMPhase1.addPass(xla_jit::createAnnotatePass());
  nestedPMPhase1.addPass(xla_jit::createPropagateConstantsPass());
  nestedPMPhase1.addPass(createCanonicalizerPass());
  nestedPMPhase1.addPass(createSCCPPass());
  nestedPMPhase1.addPass(createCSEPass());
  nestedPMPhase1.addPass(createCanonicalizerPass());
  nestedPMPhase1.addPass(xla_jit::createShapeInferPass());
  nestedPMPhase1.addPass(createCanonicalizerPass());
} 

void createLowerToAffineIRPipeline(PassManager& pm) {
  pm.addPass(hlfir::createConvertHLFIRtoFIR());
  auto &nestedPMPhase2 = pm.nest<mlir::func::FuncOp>();
  // To FIR
  nestedPMPhase2.addPass(xla_jit::createPrivatizeScalarsPass());
  nestedPMPhase2.addPass(xla_jit::createFoldRepeatConversionsPass());
  nestedPMPhase2.addPass(createCanonicalizerPass());
  nestedPMPhase2.addPass(createLoopInvariantCodeMotionPass());
  nestedPMPhase2.addPass(createCSEPass());
  nestedPMPhase2.addPass(createCanonicalizerPass());
  nestedPMPhase2.addPass(xla_jit::createCleanFIRLoopPass());
  nestedPMPhase2.addPass(createCanonicalizerPass());
  nestedPMPhase2.addPass(xla_jit::createMemOpsFoldingPass());
  nestedPMPhase2.addPass(createCanonicalizerPass());

  // To General used IR
  nestedPMPhase2.addPass(fir::createFIRToMemRef());
  nestedPMPhase2.addPass(xla_jit::createCleanFIROpsPass());
  nestedPMPhase2.addPass(fir::createPromoteToAffinePass());
  nestedPMPhase2.addPass(affine::createAffineLoopNormalizePass());
  nestedPMPhase2.addPass(createCanonicalizerPass());
  nestedPMPhase2.addPass(fir::createFIRToSCFPass()); // for fir.if -> scf.if
  nestedPMPhase2.addPass(createCanonicalizerPass());

  // To Affine IR
  nestedPMPhase2.addPass(xla_jit::createFoldSCFIfPass());
  nestedPMPhase2.addPass(createCanonicalizerPass());
  nestedPMPhase2.addPass(xla_jit::createPolygeistMem2RegPass());
  nestedPMPhase2.addPass(createCanonicalizerPass());
  nestedPMPhase2.addPass(xla_jit::createLoopSinkingPass());
  // if (x(i) < m) m = x(i) loads x(i) twice, a minimum has one load.
  nestedPMPhase2.addPass(createCSEPass());
  nestedPMPhase2.addPass(xla_jit::createRecognizeMinMaxPass());
  // pm.addPass(xla_jit::createAffineCFGPass());
} 

void createTranslateToStableHLOPipeline(PassManager& pm) {
  // 4. Outline Affine loops, Tensorize, mergeback
  pm.addPass(xla_jit::createOutlineAffinePass());
  pm.addPass(xla_jit::createAffineCFGPass());
  // AffineCFG turns loop-carried memory into iter_args but leaves straight-line
  // store/load on the alloca in the block that defines it; Mem2Reg removes
  // those so raising sees no memref.alloca.
  pm.addNestedPass<mlir::func::FuncOp>(xla_jit::createPolygeistMem2RegPass());
  // A loop that was serial because of such an alloca can be parallel now.
  pm.addPass(xla_jit::createAffineCFGPass());
  pm.addPass(xla_jit::createAffineToStableHLORaisingPass());
  auto &nestedPMPhase3 = pm.nest<mlir::func::FuncOp>();
  nestedPMPhase3.addPass(xla_jit::createArithRaisingPass());
  pm.addPass(createCanonicalizerPass());
  // TODO: this name should be changed, because this pass only do switch, it does not really do remerge
  // Remerge is done by InlinePass.
  pm.addPass(xla_jit::createRemergePass());
  // pm.addPass(xla_jit::createWorkdistributeToStableHLOPass());
  // Accesses outside the loops: affine.store %x, %m[3, 2] keeps its indices in
  // an affine map, TranslatePass wants them as operands of a memref.store.
  pm.addPass(createLowerAffinePass());
  pm.addPass(xla_jit::createTranslatePass());
  pm.addPass(createInlinerPass());
}

void createLowerToStableHLOPassPipeline(PassManager& pm, bool hasWorkdistribute) {
  createLowerToFixedShapedIRPipeline(pm);
  if (!hasWorkdistribute) {
    createLowerToAffineIRPipeline(pm);
  }
  createTranslateToStableHLOPipeline(pm);

  auto &nestedPMPhase4 = pm.nest<mlir::func::FuncOp>();
  // Contractions raised from loops: reduce(mul(broadcast, broadcast)) ->
  // dot_general. Before the simplification, which removes the identity
  // broadcasts and transposes these patterns leave.
  nestedPMPhase4.addPass(xla_jit::createDotFormationPass());
  nestedPMPhase4.addPass(
      stablehlo::createStablehloAggressiveSimplificationPass());
  nestedPMPhase4.addPass(xla_jit::createAliasingPass());
  // Last: marks the by-value arguments the final kernel does not read.
  nestedPMPhase4.addPass(xla_jit::createMarkDeadArgsPass());
  // nestedPMPhase4.addPass(xla_jit::createTrimArgsPass());
}
