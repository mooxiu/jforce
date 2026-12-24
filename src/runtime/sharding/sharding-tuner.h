#ifndef SHARDING_TUNER_H
#define SHARDING_TUNER_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "runtime/sharding/calibration-reader.h"
#include "runtime/sharding/sharding-types.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include <map>
#include <optional>
#include <utility>

using namespace mlir;

struct KernelFlow; // sharding-profile.h

// TEST ONLY: the runtime uses KernelPlan and ProgramPlan.
// The solution of the ILP for one kernel: the strategy chosen for each op.
using ShardingPlan = llvm::DenseMap<Operation *, OpStrategy>;

// Strategies of any dot_general (matmul, matrix-vector product, ...): every
// mesh axis splits one of its loops or is unused.
// Returned shardings reference meshAxes; its storage must outlive them.
llvm::SmallVector<OpStrategy>
getDotStrategies(mlir::RankedTensorType lhsType,
                 mlir::RankedTensorType rhsType,
                 mlir::stablehlo::DotDimensionNumbersAttr dims,
                 llvm::ArrayRef<MeshAxis> meshAxes);

// Same-shaped elementwise operands and result use the same sharding.
// Returned shardings reference meshAxes; its storage must outlive them.
llvm::SmallVector<OpStrategy>
getEleBinaryOpStrategies(mlir::RankedTensorType lhsType,
                         mlir::RankedTensorType rhsType,
                         llvm::ArrayRef<MeshAxis> meshAxes);

// TEST ONLY: the runtime does not prune strategies.
// Optional heuristic: nullptr means the operand has no selected producer.
// Keep the candidate whose result is the producer's sharding, or the join of
// both producers' shardings (see the sharding lattice in sharding-types.h).
bool keepEleBinaryOpStrategy(const OpStrategy &candidate,
                             const TensorSharding *lhsProducerSharding,
                             const TensorSharding *rhsProducerSharding);

/// Edge is defined between operations.
/// - srcOp: source operation.
/// - tgtOp: target opertaion.
/// - valuePairs: a pair of source operation's result idx to target operand's
/// idx.
///
/// Example:
///   %c = dot_general %a, %b // srcOp
///   %d = dot_general %c, %c // tgtOp
/// In this example, we are supposed to have 2 pairs {0, 0} and {0, 1}
struct Edge {
  Operation *srcOp;
  Operation *tgtOp;
  llvm::SmallVector<std::pair<int, int>> valuePairs;
};

struct Graph {
  llvm::DenseSet<Operation *> opSet;

  // Keyed by srcOp: all outgoing edges of that operation.
  llvm::DenseMap<Operation *, llvm::SmallVector<Edge>> edgeMap;

  void addOp(Operation *op);
  void addEdge(Operation *srcOp, Operation *tgtOp,
               std::pair<int, int> valuePair);

  // TEST ONLY: the runtime uses tuneProgram.
  // Solve the ILP over this graph alone, arguments replicated, and return the
  // chosen strategy of each op.
  // Returned shardings reference meshAxes; its storage must outlive them.
  ShardingPlan tuneForTesting(llvm::ArrayRef<MeshAxis> meshAxes,
                              const Calibration &calibration);
};

// One graph per kernel: every op before func.return and the edges between them.
// Kernel arguments are not in it: tuneProgram adds their nodes.
Graph buildGraph(func::FuncOp kernel);

// TEST ONLY: checks the result of tuneForTesting.
// Objective value of a plan, in us: sum of c_v over ops plus R_vu over edges.
// The plan must contain every op of the graph.
double getPlanCost(const Graph &graph, const ShardingPlan &plan,
                   const Calibration &calibration);

// The sharding of one kernel, the same for all its launches.
struct KernelPlan {
  // Strategy of each op of the kernel body, in order (func.return excluded).
  llvm::SmallVector<OpStrategy> ops;
  // Sharding of each kernel argument, for both input and output: the layout
  // of the arrays passed there, which every launch keeps.
  TensorShardings args;
};

// The sharding plan for the whole kernel flow (the whole program).
using ProgramPlan = std::map<KernelId, KernelPlan>;

struct TunedProgram {
  ProgramPlan plan;
  // Predicted time (us) of all launches; 0 for the naive and shardy baselines.
  double time;
};

// Generate a kernel sharding plan where every op, argument and output replicated.
KernelPlan getDefaultReplicatedPlan(func::FuncOp kernel);

// Solve one ILP over the whole flow. A kernel argument (kernel id, argument
// index) has one layout L, kept by all launches: it is read in with L and
// written back with L, and a kernel that needs another sharding reshards
// inside, where it is counted. Arguments that receive the same array, in any
// launch, share one L. Each kernel is weighted by how many times it runs.
// The plan has the least predicted time (computation plus communication, by
// `calibration`) among those whose arrays fit into `deviceMemory`, the bytes
// one device can hold; nullopt if no plan fits.
// Returned shardings reference meshAxes; its storage must outlive them.
std::optional<TunedProgram>
tuneProgram(const KernelFlow &flow, MLIRContext &ctx,
            llvm::ArrayRef<MeshAxis> meshAxes, const Calibration &calibration,
            double deviceMemory);

// Evaluation baseline (JFORCE_SHARDING=shardy), see sharding-tuner.cpp.
bool isShardyMode();

// Annotate the kernel with its plan: a sharding constraint on every op result,
// and the layout of every argument on the argument and its result. Shardy/XLA
// insert the reshards between them. Returns the argument shardings, the same
// for inputs and outputs.
KernelIOShardings annotatePlan(func::FuncOp kernel, const KernelPlan &plan,
                               llvm::StringRef meshName);

#endif
