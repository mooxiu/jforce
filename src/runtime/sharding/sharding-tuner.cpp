#include "sharding-tuner.h"
#include "Highs.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "runtime/sharding/calibration-reader.h"
#include "runtime/sharding/sharding-codec.h"
#include "runtime/sharding/sharding-profile.h"
#include "runtime/sharding/sharding-types.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <map>
#include <numeric>
#include <utility>
#include <vector>

// One loop of a dot_general written as a loop nest, and the dim it indexes in
// each tensor; -1 if the tensor does not have it.
// e.g. C[M,N] = A[M,K] x B[K,N]: M is {0, -1, 0}, N is {-1, 1, 1} and K is
// {1, 0, -1}.
struct DotLoop {
  int64_t lhsDim;
  int64_t rhsDim;
  int64_t resultDim;
};

// The loops of a dot_general: the batching, the other lhs, the other rhs (the
// result has its dims in this order) and then the contracting dims.
static llvm::SmallVector<DotLoop>
getDotLoops(int64_t lhsRank, int64_t rhsRank,
            stablehlo::DotDimensionNumbersAttr dims) {
  auto lhsBatch = dims.getLhsBatchingDimensions();
  auto rhsBatch = dims.getRhsBatchingDimensions();
  auto lhsContract = dims.getLhsContractingDimensions();
  auto rhsContract = dims.getRhsContractingDimensions();

  llvm::SmallVector<DotLoop> loops;
  int64_t resultDim = 0;
  for (auto [lhsDim, rhsDim] : llvm::zip_equal(lhsBatch, rhsBatch)) {
    loops.push_back({lhsDim, rhsDim, resultDim++});
  }
  for (int64_t dim = 0; dim < lhsRank; ++dim) {
    if (!llvm::is_contained(lhsBatch, dim) &&
        !llvm::is_contained(lhsContract, dim)) {
      loops.push_back({dim, -1, resultDim++});
    }
  }
  for (int64_t dim = 0; dim < rhsRank; ++dim) {
    if (!llvm::is_contained(rhsBatch, dim) &&
        !llvm::is_contained(rhsContract, dim)) {
      loops.push_back({-1, dim, resultDim++});
    }
  }
  for (auto [lhsDim, rhsDim] : llvm::zip_equal(lhsContract, rhsContract)) {
    loops.push_back({lhsDim, rhsDim, -1});
  }
  return loops;
}

// Strategies of a dot_general. Every mesh axis splits one of its loops or is
// unused, so that the devices along it repeat the same computation: with d
// loops and k mesh axes there are (d+1)^k strategies. Splitting a loop splits
// the dim it indexes in each tensor.
// e.g. a matmul has 3 loops (M, N, K) and a matrix-vector product 2 (M, K).
// Dimension sizes are assumed divisible by the axis sizes (padding later).
llvm::SmallVector<OpStrategy>
getDotStrategies(mlir::RankedTensorType lhsType, mlir::RankedTensorType rhsType,
                 stablehlo::DotDimensionNumbersAttr dims,
                 llvm::ArrayRef<MeshAxis> meshAxes) {
  auto loops = getDotLoops(lhsType.getRank(), rhsType.getRank(), dims);
  int64_t resultRank = llvm::count_if(
      loops, [](const DotLoop &loop) { return loop.resultDim >= 0; });

  // Start with one unsharded strategy, then assign every mesh axis.
  OpStrategy initial;
  initial.operands = {TensorSharding(lhsType.getRank()),
                      TensorSharding(rhsType.getRank())};
  initial.results = {TensorSharding(resultRank)};
  llvm::SmallVector<OpStrategy> strategies{initial};

  for (const MeshAxis &axis : meshAxes) {
    if (axis.size == 1) {
      continue;
    }
    llvm::SmallVector<OpStrategy> next;
    for (const OpStrategy &strategy : strategies) {
      // An unused axis repeats the computation.
      next.push_back(strategy);

      for (const DotLoop &loop : loops) {
        OpStrategy split = strategy;
        if (loop.lhsDim >= 0) {
          split.operands[0][loop.lhsDim].push_back(axis);
        }
        if (loop.rhsDim >= 0) {
          split.operands[1][loop.rhsDim].push_back(axis);
        }
        if (loop.resultDim >= 0) {
          split.results[0][loop.resultDim].push_back(axis);
        }
        next.push_back(std::move(split));
      }
    }
    strategies = std::move(next);
  }
  return strategies;
}

// Listing all shardings for a single tensor.
// Every sharding of one tensor: each mesh axis is either unused (replicated) or
// assigned to one dimension. Includes the fully replicated one; a scalar has
// only that one. Dimension sizes are assumed divisible by the axis sizes
// (padding later).
// Returned shardings reference meshAxes; its storage must outlive them.
static llvm::SmallVector<TensorSharding>
getShardings(mlir::RankedTensorType type, llvm::ArrayRef<MeshAxis> meshAxes) {
  // Start fully replicated.
  llvm::SmallVector<TensorSharding> shardings{TensorSharding(type.getRank())};

  for (const MeshAxis &axis : meshAxes) {
    if (axis.size == 1) {
      continue;
    }
    llvm::SmallVector<TensorSharding> next;
    for (const auto &sharding : shardings) {
      // An unused axis remains replicated.
      next.push_back(sharding);

      for (int64_t dim = 0; dim < type.getRank(); ++dim) {
        auto sharded = sharding;
        sharded[dim].push_back(axis);
        next.push_back(std::move(sharded));
      }
    }
    shardings = std::move(next);
  }

  return shardings;
}

llvm::SmallVector<OpStrategy>
getEleBinaryOpStrategies(mlir::RankedTensorType lhsType,
                         mlir::RankedTensorType rhsType,
                         llvm::ArrayRef<MeshAxis> meshAxes) {
  // This version handles elementwise operations with equal, static shapes.
  if (!lhsType || !rhsType || !lhsType.hasStaticShape() ||
      !rhsType.hasStaticShape() || lhsType.getShape() != rhsType.getShape()) {
    return {};
  }

  // Both operands and the result use the same sharding.
  llvm::SmallVector<OpStrategy> strategies;
  for (const TensorSharding &sharding : getShardings(lhsType, meshAxes)) {
    OpStrategy strategy;
    strategy.operands = {sharding, sharding};
    strategy.results = {sharding};
    strategies.push_back(std::move(strategy));
  }
  return strategies;
}

bool keepEleBinaryOpStrategy(const OpStrategy &candidate,
                             const TensorSharding *lhsProducerSharding,
                             const TensorSharding *rhsProducerSharding) {
  if (!lhsProducerSharding && !rhsProducerSharding) {
    return true;
  }
  if (candidate.results.size() != 1) {
    return false;
  }
  // One producer: inherit its sharding. Two producers: their join.
  TensorSharding target =
      lhsProducerSharding ? *lhsProducerSharding : *rhsProducerSharding;
  if (lhsProducerSharding && rhsProducerSharding) {
    if (lhsProducerSharding->size() != rhsProducerSharding->size()) {
      return false;
    }
    target = join(*lhsProducerSharding, *rhsProducerSharding);
  }
  return compare(candidate.results[0], target) == 0;
}

///
///
/// Graph
///
///

static double getBytes(Type type) {
  auto tensorType = llvm::cast<RankedTensorType>(type);
  return static_cast<double>(tensorType.getNumElements()) *
         tensorType.getElementTypeBitWidth() / 8.0;
}

// Number of parts a dim is split into.
static int64_t getNumShards(const DimSharding &dim) {
  int64_t shards = 1;
  for (const MeshAxis &axis : dim) {
    shards *= axis.size;
  }
  return shards;
}

// Bytes one device holds of a tensor of `type` with this sharding.
static double getShardBytes(Type type, const TensorSharding &sharding) {
  double bytes = getBytes(type);
  for (const DimSharding &dim : sharding) {
    bytes /= getNumShards(dim);
  }
  return bytes;
}

// Fallback for unsupported ops: every operand and result replicated.
static OpStrategy getReplicatedStrategy(Operation *op) {
  auto shardingOf = [](Type type) {
    auto tensorType = llvm::dyn_cast<RankedTensorType>(type);
    return TensorSharding(tensorType ? tensorType.getRank() : 0);
  };
  OpStrategy strategy;
  for (Type type : op->getOperandTypes()) {
    strategy.operands.push_back(shardingOf(type));
  }
  for (Type type : op->getResultTypes()) {
    strategy.results.push_back(shardingOf(type));
  }
  return strategy;
}

// TODO: currently only dot_general and element-wise operations have strategies
// other than replication! Should add more into this.
static llvm::SmallVector<OpStrategy>
getOpStrategies(Operation *op, llvm::ArrayRef<MeshAxis> meshAxes) {
  llvm::SmallVector<OpStrategy> strategies;
  if (auto dot = llvm::dyn_cast<stablehlo::DotGeneralOp>(op)) {
    strategies =
        getDotStrategies(dot.getLhs().getType(), dot.getRhs().getType(),
                         dot.getDotDimensionNumbers(), meshAxes);
  } else if (op->hasTrait<OpTrait::Elementwise>() &&
             op->getNumOperands() == 2) {
    strategies = getEleBinaryOpStrategies(
        llvm::dyn_cast<RankedTensorType>(op->getOperand(0).getType()),
        llvm::dyn_cast<RankedTensorType>(op->getOperand(1).getType()),
        meshAxes);
  }
  // Unsupported ops, or shapes the generators reject, stay replicated.
  if (strategies.empty()) {
    strategies.push_back(getReplicatedStrategy(op));
  }
  return strategies;
}

// Time (us) of the communication inside an op: a sharded K dimension leaves
// partial sums of C on each device, which need an all-reduce over those axes.
static double getCommCost(Operation *op, const OpStrategy &strategy,
                          const Calibration &calibration) {

  // TODO: this only considers the situation where one GPU can hold all the
  // data. For the situation where one GPU cannot hold all the data, consider
  // Cannon's algorithm.
  auto getDotGeneralCost = [&](Operation *op) -> double {
    if (strategy.operands.size() != 2) {
      return 0;
    }
    // Axes on the K dimensions of the left operand (the right one has the same)
    auto dims =
        llvm::cast<stablehlo::DotGeneralOp>(op).getDotDimensionNumbers();
    int64_t n = 1;
    for (int64_t lhsK : dims.getLhsContractingDimensions()) {
      n *= getNumShards(strategy.operands[0][lhsK]);
    }
    if (n == 1) {
      return 0;
    }
    // Consider a 2x2 device mesh, and a matrix multiplication C = A x B.
    //
    // Sharding:
    // - sharding A's dim-1 with axis-0. Each partition is M x (K/2)
    // - sharding B's dim-0 with axis-0. Each partition is (K/2) x N
    // Therefore, on each partition, it will get a M x N matrix of partial
    // sums, which the all-reduce adds up.
    return calibration.allReduce.getTime(
        getShardBytes(op->getResult(0).getType(), strategy.results[0]));
  };

  // With every operand and result replicated, each device computes the whole
  // op on full data: no communication inside the op. A reshard it needs (e.g.
  // gathering a sharded operand) is counted on its edges. This covers every op
  // getOpStrategies only gives the replicated strategy (reduce, gather, ...).
  auto isReplicated = [](const TensorShardings &shardings) {
    return llvm::all_of(shardings, [](const TensorSharding &sharding) {
      return llvm::all_of(sharding,
                          [](const DimSharding &dim) { return dim.empty(); });
    });
  };
  if (isReplicated(strategy.operands) && isReplicated(strategy.results)) {
    return 0;
  }

  if (llvm::isa<stablehlo::DotGeneralOp>(op)) {
    return getDotGeneralCost(op);
  }
  // Binary elementwise ops (the ones getOpStrategies shards): operands and
  // result share one sharding, so each device works on its own shard. Inputs
  // with other shardings are resharded first, which is counted on the edges.
  if (op->hasTrait<OpTrait::Elementwise>() && op->getNumOperands() == 2) {
    return 0;
  }
  // A sharded strategy for an op without a cost model: getOpStrategies and
  // this function are out of sync.
  llvm::errs() << "No communication cost model for a sharded strategy of: ";
  op->print(llvm::errs());
  std::exit(EXIT_FAILURE);
  return 0;
}

// Time (us) one device computes an op on its shards, by the roofline model:
// the larger of flops / peak flops and bytes / memory bandwidth. Every device
// computes a replicated op in full, so it costs more than a split one.
// - bytes: only the kernel arguments the op reads and the results the kernel
//   returns. XLA fuses the ops in between, so their values stay out of memory.
//   e.g. A = A + u1*v1 + u2*v2 has several ops as large as A, but reads A once
//   and writes it once.
// - flops: only of a dot_general, 2 * M * N * K for a matmul. Memory bounds
//   every other op.
static double getComputeCost(Operation *op, const OpStrategy &strategy,
                             const Calibration &calibration) {
  double bytes = 0;
  for (OpOperand &operand : op->getOpOperands()) {
    if (llvm::isa<BlockArgument>(operand.get())) {
      bytes += getShardBytes(operand.get().getType(),
                             strategy.operands[operand.getOperandNumber()]);
    }
  }
  for (OpResult result : op->getResults()) {
    if (llvm::any_of(result.getUsers(), llvm::IsaPred<func::ReturnOp>)) {
      bytes += getShardBytes(result.getType(),
                             strategy.results[result.getResultNumber()]);
    }
  }

  double memTransTime = bytes / calibration.memoryBandwidth;
  return TypeSwitch<Operation *, double>(op)
      .Case([&](stablehlo::DotGeneralOp dot) {
        RankedTensorType lhsType = dot.getLhs().getType();
        Type elementType = lhsType.getElementType();
        double elementBytes = elementType.getIntOrFloatBitWidth() / 8.0;
        double flops = 2 * getShardBytes(dot.getType(), strategy.results[0]) /
                       elementBytes;
        for (int64_t lhsK :
             dot.getDotDimensionNumbers().getLhsContractingDimensions()) {
          flops *= static_cast<double>(lhsType.getDimSize(lhsK)) /
                   getNumShards(strategy.operands[0][lhsK]);
        }
        assert(elementType.isF32() || elementType.isF64());
        double peak =
            elementType.isF32() ? calibration.f32Flops : calibration.f64Flops;
        return std::max(memTransTime, flops / peak);
      })
      .Default([&](Operation *op) { return memTransTime; });
}

// c_v: time (us) of an op with one strategy.
static double getOpCost(Operation *op, const OpStrategy &strategy,
                        const Calibration &calibration) {
  return getComputeCost(op, strategy, calibration) +
         getCommCost(op, strategy, calibration);
}

// True if `to` shards a dimension other than `dim` with `axis`.
static bool isOnOtherDim(const MeshAxis &axis, size_t dim,
                         const TensorSharding &to) {
  for (size_t d = 0; d < to.size(); ++d) {
    if (d == dim) {
      continue;
    }
    for (const auto &toAxis : to[d]) {
      if (toAxis.get().name == axis.name) {
        return true;
      }
    }
  }
  return false;
}

// Time (us) to convert one tensor of `type` from sharding `from` to sharding
// `to`. Each axis of `from` beyond joined = join(from, to) leaves its
// dimension:
// - moved: `to` uses it on another dimension, so an all-to-all over the moved
//   axes (m devices) reshards m local shards.
// - gathered: `to` does not use it, so an all-gather over the gathered axes
//   (g devices) puts g local shards together.
// The all-to-all goes first, while shards are small. Axes `to` adds are
// sliced locally, with no communication.
// e.g. a 12x12 f64 tensor on 3 devices, [{x}, {}] -> [{}, {x}]: x moves,
// m = 3, local shard 384 bytes: an all-to-all of 3 * 384 = 1152 bytes.
static double getReshardCost(const TensorSharding &from,
                             const TensorSharding &to, Type type,
                             const Calibration &calibration) {
  TensorSharding joined = join(from, to);
  int64_t moved = 1;    // devices in one all-to-all group
  int64_t gathered = 1; // devices in one all-gather group
  for (size_t dim = 0; dim < from.size(); ++dim) {
    for (size_t i = 0; i < from[dim].size(); ++i) {
      const MeshAxis &axis = from[dim][i].get();
      // joined[dim] is a prefix of from[dim]; those axes stay.
      if (i < joined[dim].size()) {
        continue;
      }
      if (isOnOtherDim(axis, dim, to)) {
        moved *= axis.size;
      } else {
        gathered *= axis.size;
      }
    }
  }
  double shardBytes = getShardBytes(type, from);
  double cost = 0;
  if (moved > 1) {
    cost += calibration.allToAll.getTime(moved * shardBytes);
  }
  if (gathered > 1) {
    cost += calibration.allGather.getTime(gathered * shardBytes);
  }
  return cost;
}

// R_vu[i][j]: reshard cost of every value the edge carries.
static double getEdgeReshardCost(const Edge &edge, const OpStrategy &src,
                                 const OpStrategy &tgt,
                                 const Calibration &calibration) {
  double cost = 0;
  for (auto [resultIdx, operandIdx] : edge.valuePairs) {
    cost +=
        getReshardCost(src.results[resultIdx], tgt.operands[operandIdx],
                       edge.srcOp->getResult(resultIdx).getType(), calibration);
  }
  return cost;
}

void Graph::addOp(Operation *op) { opSet.insert(op); }

void Graph::addEdge(Operation *srcOp, Operation *tgtOp,
                    std::pair<int, int> valuePair) {
  auto &edges = edgeMap[srcOp];
  for (Edge &edge : edges) {
    if (edge.tgtOp == tgtOp) {
      edge.valuePairs.push_back(valuePair);
      return;
    }
  }
  edges.push_back(Edge{srcOp, tgtOp, {valuePair}});
}

static void setHighsOptions(Highs &highs) {
  highs.setOptionValue("output_flag", false);
  // By default HiGHS stops within 0.01% of the optimum. With many launches
  // that is more than a whole collective.
  highs.setOptionValue("mip_rel_gap", 0.0);
}

// Add one node to the ILP: one binary column s_v,i per choice with cost
// costs[i], and the one-hot row sum_i s_v,i = 1. Returns the first column.
static HighsInt addIlpNode(Highs &highs, llvm::ArrayRef<double> costs) {
  HighsInt first = highs.getNumCol();
  for (double cost : costs) {
    HighsInt col = highs.getNumCol();
    highs.addCol(cost, 0, 1, 0, nullptr, nullptr);
    highs.changeColIntegrality(col, HighsVarType::kInteger);
  }
  std::vector<HighsInt> idx(costs.size());
  std::iota(idx.begin(), idx.end(), first);
  std::vector<double> ones(idx.size(), 1);
  highs.addRow(1, 1, idx.size(), idx.data(), ones.data());
  return first;
}

// Add the edge term sum_ij R_ij e_ij between node v (kv choices, columns from
// firstV) and node u (ku choices, columns from firstU), where R_ij = cost(i, j)
// is the reshard cost from choice i of v to choice j of u.
// e_ij is continuous in [0, 1]; the constraints force e_ij = s_v,i * s_u,j.
static void addIlpEdge(Highs &highs, HighsInt firstV, size_t kv,
                       HighsInt firstU, size_t ku,
                       llvm::function_ref<double(size_t, size_t)> cost) {
  // R is kv x ku, row-major.
  std::vector<double> R(kv * ku);
  for (size_t i = 0; i < kv; ++i) {
    for (size_t j = 0; j < ku; ++j) {
      R[i * ku + j] = cost(i, j);
    }
  }

  // No resharding cost for any pair: the edge adds nothing.
  if (llvm::all_of(R, [](double c) { return c == 0; })) {
    return;
  }

  HighsInt firstE = highs.getNumCol();
  for (double cost : R) {
    highs.addCol(cost, 0, 1, 0, nullptr, nullptr);
  }

  // sum_ij e_ij = 1
  std::vector<HighsInt> idx(R.size());
  std::iota(idx.begin(), idx.end(), firstE);
  std::vector<double> ones(idx.size(), 1);
  highs.addRow(1, 1, idx.size(), idx.data(), ones.data());

  // Row i: sum_j e_ij - s_v,i <= 0
  for (size_t i = 0; i < kv; ++i) {
    std::vector<HighsInt> rowIdx;
    std::vector<double> rowVal(ku + 1, 1);
    for (size_t j = 0; j < ku; ++j) {
      rowIdx.push_back(firstE + i * ku + j);
    }
    rowIdx.push_back(firstV + i);
    rowVal.back() = -1;
    highs.addRow(-kHighsInf, 0, rowIdx.size(), rowIdx.data(), rowVal.data());
  }
  // Column j: sum_i e_ij - s_u,j <= 0
  for (size_t j = 0; j < ku; ++j) {
    std::vector<HighsInt> colIdx;
    std::vector<double> colVal(kv + 1, 1);
    for (size_t i = 0; i < kv; ++i) {
      colIdx.push_back(firstE + i * ku + j);
    }
    colIdx.push_back(firstU + j);
    colVal.back() = -1;
    highs.addRow(-kHighsInf, 0, colIdx.size(), colIdx.data(), colVal.data());
  }
}

// Evaluation baseline (JFORCE_SHARDING=naive): no ILP.
static bool isNaiveMode() {
  const char *mode = std::getenv("JFORCE_SHARDING");
  return mode && llvm::StringRef(mode) == "naive";
}

// Evaluation baseline (JFORCE_SHARDING=shardy): kernel arguments get their
// naive layout, op results are left to Shardy's propagation in XLA.
static bool isShardyMode() {
  const char *mode = std::getenv("JFORCE_SHARDING");
  return mode && llvm::StringRef(mode) == "shardy";
}

// The naive sharding of every tensor, kernel arguments and op results alike:
// the mesh taken as one dimension, dim 0 split over all devices; replicated
// for a scalar or when the devices do not divide dim 0. Axes of size 1 split
// nothing and are left out, as getDotStrategies does.
static TensorSharding getNaiveLayout(RankedTensorType type,
                                     llvm::ArrayRef<MeshAxis> meshAxes) {
  TensorSharding layout(type.getRank());
  if (type.getRank() == 0) {
    return layout;
  }
  int64_t devices = 1;
  for (const MeshAxis &axis : meshAxes) {
    devices *= axis.size;
  }
  if (type.getDimSize(0) % devices != 0) {
    return layout;
  }
  for (const MeshAxis &axis : meshAxes) {
    if (axis.size > 1) {
      layout[0].push_back(axis);
    }
  }
  return layout;
}

// The naive choice for an op: the strategy whose first result has the naive
// layout, else replicated.
static OpStrategy getNaiveStrategy(Operation *op,
                                   llvm::ArrayRef<MeshAxis> meshAxes) {
  if (op->getNumResults() == 0) {
    return getReplicatedStrategy(op);
  }
  auto type = llvm::dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!type) {
    return getReplicatedStrategy(op);
  }
  TensorSharding naive = getNaiveLayout(type, meshAxes);
  for (const OpStrategy &strategy : getOpStrategies(op, meshAxes)) {
    if (compare(strategy.results[0], naive) == 0) {
      return strategy;
    }
  }
  return getReplicatedStrategy(op);
}

// Run ILP model to find the best sharding strategy for each operation.
// min sum_v c_v^T s_v + sum_(v,u) sum_ij R_vu,ij e_vu,ij
// - v ranges over ops. Kernel arguments are replicated, so slicing them for any
//   user is local and costs nothing: they have no nodes or edges.
// - s_v binary and one-hot.
// - e_vu continuous in [0, 1]; the constraints force e_vu = s_v s_u^T.
ShardingPlan Graph::tuneForTesting(llvm::ArrayRef<MeshAxis> meshAxes,
                                   const Calibration &calibration) {
  if (isNaiveMode()) {
    ShardingPlan chosen;
    for (Operation *op : opSet) {
      chosen[op] = getNaiveStrategy(op, meshAxes);
    }
    return chosen;
  }

  Highs highs;
  setHighsOptions(highs);

  // Op nodes: one column per strategy, cost c_v.
  llvm::DenseMap<Operation *, llvm::SmallVector<OpStrategy>> strategies;
  llvm::DenseMap<Operation *, HighsInt> firstCol;
  for (Operation *op : opSet) {
    strategies[op] = getOpStrategies(op, meshAxes);
    llvm::SmallVector<double> costs;
    for (const auto &strategy : strategies[op]) {
      costs.push_back(getOpCost(op, strategy, calibration));
    }
    firstCol[op] = addIlpNode(highs, costs);
  }

  // Op -> op edges.
  for (const auto &entry : edgeMap) {
    for (const Edge &edge : entry.second) {
      const auto &src = strategies[edge.srcOp];
      const auto &tgt = strategies[edge.tgtOp];
      addIlpEdge(highs, firstCol[edge.srcOp], src.size(), firstCol[edge.tgtOp],
                 tgt.size(), [&](size_t i, size_t j) {
                   return getEdgeReshardCost(edge, src[i], tgt[j], calibration);
                 });
    }
  }

  highs.run();
  if (highs.getModelStatus() != HighsModelStatus::kOptimal) {
    llvm::errs() << "Sharding ILP is not solved to optimality!\n";
    std::exit(EXIT_FAILURE);
  }

  const auto &value = highs.getSolution().col_value;
  ShardingPlan chosen;
  for (Operation *op : opSet) {
    for (size_t i = 0; i < strategies[op].size(); ++i) {
      if (value[firstCol[op] + i] > 0.5) {
        chosen[op] = strategies[op][i];
      }
    }
  }
  return chosen;
}

Graph buildGraph(func::FuncOp kernel) {
  // Ops in a block are already in topological order. Collect ops and edges.
  Graph graph;
  for (Operation &op : kernel.getBody().getOps()) {
    if (llvm::isa<func::ReturnOp>(op)) {
      break;
    }
    graph.addOp(&op);
    for (OpOperand &operand : op.getOpOperands()) {
      auto result = llvm::dyn_cast<OpResult>(operand.get());
      if (!result) { // block argument, no producer op
        continue;
      }
      graph.addEdge(result.getOwner(), &op,
                    {static_cast<int>(result.getResultNumber()),
                     static_cast<int>(operand.getOperandNumber())});
    }
  }
  return graph;
}

double getPlanCost(const Graph &graph, const ShardingPlan &plan,
                   const Calibration &calibration) {
  double cost = 0;
  for (Operation *op : graph.opSet) {
    cost += getOpCost(op, plan.at(op), calibration);
  }
  for (const auto &entry : graph.edgeMap) {
    for (const Edge &edge : entry.second) {
      cost += getEdgeReshardCost(edge, plan.at(edge.srcOp), plan.at(edge.tgtOp),
                                 calibration);
    }
  }
  return cost;
}

///
///
/// Tuning a whole kernel flow
///
///

KernelPlan getDefaultReplicatedPlan(func::FuncOp kernel) {
  KernelPlan plan;
  for (Operation &op : kernel.getBody().front().without_terminator()) {
    plan.ops.push_back(getReplicatedStrategy(&op));
  }
  for (Type type : kernel.getArgumentTypes()) {
    plan.args.push_back(
        TensorSharding(llvm::cast<RankedTensorType>(type).getRank()));
  }
  return plan;
}

// Breaks ties between plans that take the same time: the one that holds fewer
// bytes on a device wins. So small that it never outweighs a collective: 60 GB
// count as 60 us.
// e.g. a matrix of which every device uses only its own part costs no time
// whether it is replicated or split; with this it is split.
static constexpr double kTieBreakPerByte = 1e-9;

// Kernel arguments that must share one layout.
// A plan is per kernel, so a kernel argument (kernel id, argument index) has
// one layout for all its launches; an array on the device also has one. So
// the arguments an array is passed to, and the arrays passed to an argument,
// form one group with one layout.
// e.g. c = 0 (kernel h0), then c = c + a @ b (kernel h1): c is argument 0 of
// h0 and argument 2 of h1, so h0:0 and h1:2 are one group; a (h1:0) and
// b (h1:1) are a group each.
struct ArgGroups {
  // kernelID -> its argument arrays
  std::map<KernelId, std::vector<int64_t>> ofKernel;
  // Number of arrays in each group.
  std::vector<int64_t> arrayCounts;
};

static ArgGroups groupArgs(const KernelFlow &flow) {
  // Union-find over array ids: two arrays passed to the same argument join.
  std::vector<int64_t> parent;
  auto find = [&](int64_t a) {
    while (parent[a] != a) {
      a = parent[a];
    }
    return a;
  };
  // The first array passed to each argument.
  std::map<std::pair<KernelId, size_t>, int64_t> firstArray;
  for (const KernelLaunch &launch : flow.launches) {
    for (size_t argIdx = 0; argIdx < launch.arrayIds.size(); argIdx++) {
      int64_t arrayId = launch.arrayIds[argIdx];
      if (arrayId < 0) {
        continue;
      }
      while (static_cast<int64_t>(parent.size()) <= arrayId) {
        parent.push_back(parent.size());
      }
      auto [it, inserted] =
          firstArray.try_emplace({launch.kernel, argIdx}, arrayId);
      if (!inserted) {
        parent[find(arrayId)] = find(it->second);
      }
    }
  }

  // Number the groups in order of array id, so every run numbers them alike.
  ArgGroups groups;
  std::map<int64_t, int64_t> groupOfRoot;
  for (int64_t arrayId = 0; arrayId < static_cast<int64_t>(parent.size());
       arrayId++) {
    auto [it, inserted] =
        groupOfRoot.try_emplace(find(arrayId), groupOfRoot.size());
    if (inserted) {
      groups.arrayCounts.push_back(0);
    }
    groups.arrayCounts[it->second]++;
  }
  for (const KernelLaunch &launch : flow.launches) {
    std::vector<int64_t> &argGroups = groups.ofKernel[launch.kernel];
    argGroups.resize(launch.arrayIds.size(), -1);
  }
  for (const auto &[arg, arrayId] : firstArray) {
    groups.ofKernel[arg.first][arg.second] = groupOfRoot.at(find(arrayId));
  }
  return groups;
}

// Sharding of each argument of a kernel: the layout of its group, or
// replicated for a by-value scalar.
static TensorShardings getArgShardings(func::FuncOp kernel,
                                       llvm::ArrayRef<int64_t> argGroups,
                                       const TensorShardings &groupLayouts) {
  TensorShardings args;
  for (size_t argIdx = 0; argIdx < argGroups.size(); argIdx++) {
    if (argGroups[argIdx] < 0) {
      auto type =
          llvm::cast<RankedTensorType>(kernel.getArgument(argIdx).getType());
      args.push_back(TensorSharding(type.getRank()));
      continue;
    }
    args.push_back(groupLayouts[argGroups[argIdx]]);
  }
  return args;
}

// The ILP columns of one kernel: one node per op.
struct KernelNodes {
  llvm::DenseMap<Operation *, llvm::SmallVector<OpStrategy>> strategies;
  llvm::DenseMap<Operation *, HighsInt> firstCol;
};

// Add one kernel, launched `count` times, to the ILP: its op nodes, its
// op -> op edges, and the edges to the groups of its arguments:
// - input: group g -> each op using the argument, cost R(L_g, operand
//   sharding the op needs);
// - output: the op whose result is returned for the argument -> group g,
//   cost R(result sharding, L_g). An argument returned as is has no output
//   edge: it keeps L_g.
// Every cost is multiplied by `count`.
static KernelNodes addKernelToIlp(
    Highs &highs, func::FuncOp kernel, llvm::ArrayRef<int64_t> argGroups,
    int64_t count, llvm::ArrayRef<llvm::SmallVector<TensorSharding>> layouts,
    llvm::ArrayRef<HighsInt> groupCol, llvm::ArrayRef<MeshAxis> meshAxes,
    const Calibration &calibration) {
  KernelNodes nodes;
  Graph graph = buildGraph(kernel);
  // Ops are visited in program order, not in the order of graph.opSet, so
  // that the ILP and the tie it picks are the same in every run.
  Block &body = kernel.getBody().front();

  // Op nodes.
  for (Operation &opRef : body.without_terminator()) {
    Operation *op = &opRef;
    nodes.strategies[op] = getOpStrategies(op, meshAxes);
    llvm::SmallVector<double> costs;
    for (const OpStrategy &strategy : nodes.strategies[op]) {
      costs.push_back(count * getOpCost(op, strategy, calibration));
    }
    nodes.firstCol[op] = addIlpNode(highs, costs);
  }

  // Op -> op edges.
  for (Operation &opRef : body.without_terminator()) {
    auto edgesIt = graph.edgeMap.find(&opRef);
    if (edgesIt == graph.edgeMap.end()) {
      continue;
    }
    for (const Edge &edge : edgesIt->second) {
      const auto &src = nodes.strategies[edge.srcOp];
      const auto &tgt = nodes.strategies[edge.tgtOp];
      addIlpEdge(highs, nodes.firstCol[edge.srcOp], src.size(),
                 nodes.firstCol[edge.tgtOp], tgt.size(),
                 [&](size_t i, size_t j) {
                   return count *
                          getEdgeReshardCost(edge, src[i], tgt[j], calibration);
                 });
    }
  }

  // Inputs: group -> op.
  for (Operation &opRef : body.without_terminator()) {
    Operation *op = &opRef;
    const auto &tgt = nodes.strategies[op];
    for (OpOperand &operand : op->getOpOperands()) {
      auto arg = llvm::dyn_cast<BlockArgument>(operand.get());
      if (!arg || argGroups[arg.getArgNumber()] < 0) {
        continue;
      }
      int64_t group = argGroups[arg.getArgNumber()];
      const auto &src = layouts[group];
      unsigned operandIdx = operand.getOperandNumber();
      addIlpEdge(highs, groupCol[group], src.size(), nodes.firstCol[op],
                 tgt.size(), [&](size_t i, size_t j) {
                   return count * getReshardCost(src[i],
                                                 tgt[j].operands[operandIdx],
                                                 arg.getType(), calibration);
                 });
    }
  }

  // Outputs: op -> group. Result i is written back to argument i.
  auto ret = llvm::cast<func::ReturnOp>(body.getTerminator());
  for (OpOperand &operand : ret->getOpOperands()) {

    // GroupID < 0 meaning this is a by-value scalar.
    int64_t groupID = argGroups[operand.getOperandNumber()];
    if (groupID < 0) {
      continue;
    }

    // Deal with the situation that the return value is an argument.
    // e.g., suppose we have a set function setting x as y:
    // lambda x, y -> y, y
    //
    // In such case, y is NOT an OpResult, but still can be cost resharding if x
    // and y have different sharding layouts.
    if (auto arg = llvm::dyn_cast<BlockArgument>(operand.get())) {
      int64_t srcArgGroupID = argGroups[arg.getArgNumber()];
      if (srcArgGroupID < 0 || srcArgGroupID == groupID) {
        // same group => same layout => no resharding
        continue;
      }
      // srcArgGroupID >= 0
      const auto &srcLayout = layouts[srcArgGroupID];
      const auto &tgtLayout = layouts[groupID];
      addIlpEdge(highs, groupCol[srcArgGroupID], srcLayout.size(),
                 groupCol[groupID], tgtLayout.size(), [&](size_t i, size_t j) {
                   return count * getReshardCost(srcLayout[i], tgtLayout[j],
                                                 arg.getType(), calibration);
                 });
      continue;
    }

    // operand is the result of an operation
    auto result = llvm::dyn_cast<OpResult>(operand.get());
    if (!result) {
      continue;
    }
    Operation *op = result.getOwner();
    const auto &src = nodes.strategies[op];
    const auto &tgt = layouts[groupID];
    addIlpEdge(highs, nodes.firstCol[op], src.size(), groupCol[groupID],
               tgt.size(), [&](size_t i, size_t j) {
                 return count *
                        getReshardCost(src[i].results[result.getResultNumber()],
                                       tgt[j], result.getType(), calibration);
               });
  }
  return nodes;
}

// Index of the chosen column among `count` one-hot columns from `first`.
static size_t getChosen(const std::vector<double> &value, HighsInt first,
                        size_t count) {
  for (size_t i = 0; i < count; ++i) {
    if (value[first + i] > 0.5) {
      return i;
    }
  }
  llvm::errs() << "The ILP solution chooses nothing for a node!\n";
  std::exit(EXIT_FAILURE);
}

std::optional<TunedProgram> tuneProgram(const KernelFlow &flow,
                                        MLIRContext &ctx,
                                        llvm::ArrayRef<MeshAxis> meshAxes,
                                        const Calibration &calibration,
                                        double deviceMemory) {
  // Parse serialized stablehlo kernel functions into `kernels`, for the purpose
  // of computing cost.
  std::map<KernelId, func::FuncOp> kernels;
  // Owns the parsed modules: each FuncOp in `kernels` lives in one of them.
  std::vector<OwningOpRef<ModuleOp>> modules;
  for (const auto &[kernelId, stablehlo] : flow.kernels) {
    OwningOpRef<ModuleOp> module =
        parseSourceString<ModuleOp>(stablehlo, ParserConfig(&ctx));
    if (!module) {
      llvm::errs() << "Cannot parse a kernel of the kernel flow\n";
      std::exit(EXIT_FAILURE);
    }
    kernels[kernelId] = module->lookupSymbol<func::FuncOp>("main");
    modules.push_back(std::move(module));
  }

  // How many times each kernel runs.
  std::map<KernelId, int64_t> counts;
  for (const KernelLaunch &launch : flow.launches) {
    func::FuncOp kernel = kernels.at(launch.kernel);
    if (launch.arrayIds.size() != kernel.getNumArguments()) {
      llvm::errs() << "A launch has " << launch.arrayIds.size()
                   << " arguments, its kernel " << kernel.getNumArguments()
                   << "\n";
      std::exit(EXIT_FAILURE);
    }
    counts[launch.kernel]++;
  }

  ArgGroups groups = groupArgs(flow);

  // The type of each group, from the arguments in it.
  std::vector<RankedTensorType> groupTypes(groups.arrayCounts.size());
  for (const auto &[kernelId, argGroups] : groups.ofKernel) {
    for (size_t argIdx = 0; argIdx < argGroups.size(); argIdx++) {
      int64_t group = argGroups[argIdx];
      if (group < 0) {
        continue;
      }
      auto type = llvm::cast<RankedTensorType>(
          kernels.at(kernelId).getArgument(argIdx).getType());
      if (groupTypes[group] && groupTypes[group] != type) {
        llvm::errs() << "Arguments of two shapes share one layout, not "
                        "supported\n";
        std::exit(EXIT_FAILURE);
      }
      groupTypes[group] = type;
    }
  }

  ProgramPlan plan;

  // Baseline: every group its naive layout, every op its naive strategy.
  // The shardy baseline uses the same plan, but annotatePlan drops the ops.
  if (isNaiveMode() || isShardyMode()) {
    TensorShardings groupLayouts;
    for (RankedTensorType type : groupTypes) {
      groupLayouts.push_back(getNaiveLayout(type, meshAxes));
    }
    for (const auto &[kernelId, count] : counts) {
      func::FuncOp kernel = kernels.at(kernelId);
      KernelPlan kernelPlan;
      for (Operation &op : kernel.getBody().front().without_terminator()) {
        kernelPlan.ops.push_back(getNaiveStrategy(&op, meshAxes));
      }
      kernelPlan.args =
          getArgShardings(kernel, groups.ofKernel.at(kernelId), groupLayouts);
      plan[kernelId] = std::move(kernelPlan);
    }
    return TunedProgram{std::move(plan), 0};
  }

  Highs highs;
  setHighsOptions(highs);

  // Group nodes: one column per layout. memoryCols and memoryShares collect,
  // for every column, the share of the device memory that its arrays take.
  std::vector<llvm::SmallVector<TensorSharding>> layouts;
  std::vector<HighsInt> groupCol;
  std::vector<HighsInt> memoryCols;
  std::vector<double> memoryShares;
  for (size_t group = 0; group < groupTypes.size(); group++) {
    RankedTensorType type = groupTypes[group];
    layouts.push_back(getShardings(type, meshAxes));
    llvm::SmallVector<double> costs;
    for (const TensorSharding &layout : layouts.back()) {
      double bytes = groups.arrayCounts[group] * getShardBytes(type, layout);
      costs.push_back(kTieBreakPerByte * bytes);
      memoryShares.push_back(bytes / deviceMemory);
    }
    groupCol.push_back(addIlpNode(highs, costs));
    for (size_t i = 0; i < costs.size(); i++) {
      memoryCols.push_back(groupCol.back() + i);
    }
  }

  // The arrays must fit into the memory of a device, all of them at once.
  // TODO: buffers that XLA allocates inside a kernel are not counted.
  highs.addRow(-kHighsInf, 1, memoryCols.size(), memoryCols.data(),
               memoryShares.data());

  // Op nodes and edges of every kernel.
  std::map<KernelId, KernelNodes> nodes;
  for (const auto &[kernelId, count] : counts) {
    nodes[kernelId] = addKernelToIlp(highs, kernels.at(kernelId),
                                     groups.ofKernel.at(kernelId), count,
                                     layouts, groupCol, meshAxes, calibration);
  }

  highs.run();
  llvm::errs() << "[sharding] devices ";
  llvm::interleave(calibration.devices, llvm::errs(), "+");
  if (highs.getModelStatus() == HighsModelStatus::kInfeasible) {
    llvm::errs() << ": the arrays do not fit into the memory\n";
    return std::nullopt;
  }
  if (highs.getModelStatus() != HighsModelStatus::kOptimal) {
    llvm::errs() << "Sharding ILP is not solved to optimality!\n";
    std::exit(EXIT_FAILURE);
  }
  const double time = highs.getInfo().objective_function_value;
  llvm::errs() << llvm::formatv(": predicted {0:f3} ms\n", time / 1000);
  const std::vector<double> &value = highs.getSolution().col_value;

  TensorShardings groupLayouts;
  for (size_t group = 0; group < layouts.size(); group++) {
    size_t chosen = getChosen(value, groupCol[group], layouts[group].size());
    groupLayouts.push_back(layouts[group][chosen]);
  }
  for (const auto &[kernelId, kernelNodes] : nodes) {
    func::FuncOp kernel = kernels.at(kernelId);
    KernelPlan kernelPlan;
    for (Operation &op : kernel.getBody().front().without_terminator()) {
      const auto &strategies = kernelNodes.strategies.at(&op);
      size_t chosen =
          getChosen(value, kernelNodes.firstCol.at(&op), strategies.size());
      kernelPlan.ops.push_back(strategies[chosen]);
    }
    kernelPlan.args =
        getArgShardings(kernel, groups.ofKernel.at(kernelId), groupLayouts);
    plan[kernelId] = std::move(kernelPlan);
  }
  return TunedProgram{std::move(plan), time};
}

KernelIOShardings annotatePlan(func::FuncOp kernel, const KernelPlan &plan,
                               llvm::StringRef meshName) {
  MLIRContext &ctx = *kernel.getContext();
  Block &entry = kernel.getBody().front();
  const unsigned numArgs = kernel.getNumArguments();
  auto ret = llvm::cast<func::ReturnOp>(entry.getTerminator());
  if (ret.getNumOperands() != numArgs || plan.args.size() != numArgs) {
    kernel.emitError("expected one result and one sharding per argument");
    std::exit(EXIT_FAILURE);
  }

  // Op results: a sharding constraint each, because XLA drops the
  // sdy.sharding of op results when it imports the module into Shardy.
  // Collected first, because creating the constraints inserts new ops.
  llvm::SmallVector<std::pair<OpResult, TensorSharding>> constraints;
  size_t opIdx = 0;
  for (Operation &op : entry.without_terminator()) {
    if (opIdx == plan.ops.size()) {
      op.emitError("the sharding plan has fewer ops than the kernel");
      std::exit(EXIT_FAILURE);
    }
    const OpStrategy &strategy = plan.ops[opIdx];
    opIdx += 1;
    for (OpResult result : op.getResults()) {
      const TensorSharding &sharding =
          strategy.results[result.getResultNumber()];
      // Scalars are always replicated, so they need no constraint. The shardy
      // baseline constrains no op result: Shardy propagates the arguments'.
      if (!sharding.empty() && !isShardyMode()) {
        constraints.push_back({result, sharding});
      }
    }
  }
  if (opIdx != plan.ops.size()) {
    kernel.emitError("the sharding plan has more ops than the kernel");
    std::exit(EXIT_FAILURE);
  }

  OpBuilder builder(&ctx);
  for (auto &[result, sharding] : constraints) {
    builder.setInsertionPointAfter(result.getOwner());
    auto constraint = sdy::ShardingConstraintOp::create(
        builder, result.getLoc(), result,
        toShardingAttr(ctx, meshName, sharding));
    result.replaceAllUsesExcept(constraint, constraint);
  }

  // Arguments: read in and written back with the layout of their array. The
  // input and output shardings are the same, so the donation that
  // AliasingPass set (tf.aliasing_output) stays valid.
  for (unsigned i = 0; i < numArgs; i++) {
    auto attr = toShardingAttr(ctx, meshName, plan.args[i]);
    sdy::setSharding(kernel.getArgument(i), attr);
    kernel.setResultAttr(i, sdy::TensorShardingAttr::name, attr);
  }
  return KernelIOShardings{plan.args, plan.args};
}
