set(ISL_INCLUDE_DIR CACHE STRING "path to isl headers")
set(ISL_LIBRARY CACHE STRING "path to isl libraries")

if(NOT ISL_INCLUDE_DIR OR NOT ISL_LIBRARY)
  message(FATAL_ERROR "ISL library or headers not found. Please specify -DCMAKE_PREFIX_PATH.")
else()
  message(STATUS "Found ISL include: ${ISL_INCLUDE_DIR}")
  message(STATUS "Found ISL library: ${ISL_LIBRARY}")
endif()

set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name=AllJit
  EXTRA_INCLUDES ${MLIR_INCLUDE_DIRS}
)
add_public_tablegen_target(JitTransformsPassIncGen)

add_library(JitTransforms STATIC 
  MemOpsFoldingPass.cpp
  CleanTempsPass.cpp
  AnnotatePass.cpp
  DescriptorArgsPass.cpp
  AliasingPass.cpp
  MarkDeadArgsPass.cpp
  ShapeInferPass.cpp
  TrimArgsPass.cpp
  WorkdistributeToStableHLOPass.cpp
  TranslatePass.cpp # INFO: intend to replace WorkdistributeToStableHLOPass.cpp 
  CleanFIRLoopPass.cpp
  OptimizingMemOpsPass.cpp
  CleanFIROpsPass.cpp
  OutlineAffinePass.cpp
  PropagateConstantsPass.cpp
  LoopSinkingPass.cpp
  SwitchOutlineFuncPass.cpp
  IfConversionPass.cpp
  FoldRepeatConversionPass.cpp
  CmpToMINMAXPass.cpp
  Utils.cpp
  StencilOptimizationPass.cpp

  # INFO: some passes copied and adapted from Enzyme-JAX project
  EnzymeJAX/PolygeistMem2RegPass.cpp
  EnzymeJAX/AffineCFG.cpp
  EnzymeJAX/AffineToStableHLO.cpp
  EnzymeJAX/ArithRaising.cpp
  EnzymeJAX/DotFormation.cpp
  EnzymeJAX/OptimizeCommunication.cpp
  EnzymeJAX/FoldSCFIfPass.cpp
  EnzymeJAX/EnzymeUtils.cpp
  EnzymeJAX/Utils.cpp
)

add_dependencies(JitTransforms JitTransformsPassIncGen)

target_include_directories(JitTransforms
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_BINARY_DIR}/.. # Generated transform/Passes.h.inc
  PRIVATE
    ${ISL_INCLUDE_DIR}
)

target_link_libraries(JitTransforms
  PUBLIC
    JitSupport
    MLIRPass
    -Wl,--start-group ${stablehlo_all_libs}  -Wl,--end-group
  PRIVATE
    ${ISL_LIBRARY}
    FIRDialect
    HLFIRDialect
    MLIRShapeDialect
    MLIRQuantDialect
    MLIRMathDialect
    MLIRMathTransforms
    MLIRArithDialect
    MLIRGPUDialect
    MLIRIR
    MLIRMemRefDialect
    FIRTransforms
    HLFIRTransforms
    MLIRBufferizationDialect
)

# -DCMAKE_BUILD_TYPE=Debug
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  target_compile_definitions(JitTransforms PRIVATE ENABLE_XLA_DEBUG)
endif()
