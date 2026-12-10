/// Copied and Adapted from Enzyme-JAX (EnzymeHLOOpt.cpp at commit a711ea4):
///   ReduceMulToDotGeneral       (PR #1707)
///   DotGeneralUnbatchBroadcast  (PR #3560)
///
/// A contraction written as loops, e.g.
///   do j; do i; do l; c(i, j) = c(i, j) + a(i, l) * b(l, j)
/// is raised to reduce(add, multiply(broadcast(a), broadcast(b))), which
/// materializes a k x m x n tensor. These patterns turn it into
/// dot_general(a, b):
/// 1. reduce(add, multiply(x, y)) -> dot_general(x, y), contracting the
///    reduced dimensions and batching the others;
/// 2. a batching dimension along which one operand is only a broadcast is a
///    free dimension of the other operand.
///
/// Note (Enzyme-JAX #3527): on GPU, small contractions (length 3-6) can be
/// slower as a dot than as the fused reduction. Not handled here.

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "../Passes.h"
#include "Utils.h"

using namespace mlir;

namespace {

// The body of `op` is a single stablehlo.add of its two block arguments.
static bool isAddReduce(stablehlo::ReduceOp op) {
  Block &body = op.getBody().front();
  if (body.getNumArguments() != 2 || body.getOperations().size() != 2) {
    return false;
  }
  auto add = dyn_cast<stablehlo::AddOp>(body.front());
  auto ret = dyn_cast<stablehlo::ReturnOp>(body.back());
  if (!add || !ret || ret.getNumOperands() != 1 ||
      ret.getOperand(0) != add.getResult()) {
    return false;
  }
  Value a = body.getArgument(0);
  Value b = body.getArgument(1);
  return (add.getLhs() == a && add.getRhs() == b) ||
         (add.getLhs() == b && add.getRhs() == a);
}

static void ReduceToDotGeneral(Location loc, OpBuilder &builder,
                               RankedTensorType resTy, RankedTensorType inTy,
                               ArrayRef<int64_t> dims, Value lhs, Value rhs,
                               Value &result) {
  SmallVector<int64_t> batchDims;
  for (int i = 0; i < inTy.getRank(); i++) {
    if (!llvm::is_contained(dims, i)) {
      batchDims.push_back(i);
    }
  }

  auto dotDims = stablehlo::DotDimensionNumbersAttr::get(
      builder.getContext(), batchDims, batchDims, dims, dims);
  result = stablehlo::DotGeneralOp::create(builder, loc, resTy, lhs, rhs,
                                           dotDims, nullptr, nullptr);
}

struct ReduceMulToDotGeneral : public OpRewritePattern<stablehlo::ReduceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(stablehlo::ReduceOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getInputs().size() != 1 || op.getInitValues().size() != 1) {
      return rewriter.notifyMatchFailure(
          op, "only single-operand single-init reduce is supported");
    }

    if (!isAddReduce(op) || !enzyme::isZero(op.getInitValues()[0])) {
      return rewriter.notifyMatchFailure(op, "reduction is not add");
    }

    auto input = op.getInputs()[0];
    auto mul = input.getDefiningOp<stablehlo::MulOp>();
    if (!mul) {
      return rewriter.notifyMatchFailure(op, "input source is not a mul op");
    }
    if (!llvm::hasSingleElement(mul->getUsers())) {
      return rewriter.notifyMatchFailure(op, "mul op has multiple users");
    }

    Value result;
    ReduceToDotGeneral(op->getLoc(), rewriter,
                       cast<RankedTensorType>(op.getResult(0).getType()),
                       cast<RankedTensorType>(input.getType()),
                       op.getDimensions(), mul.getLhs(), mul.getRhs(), result);
    rewriter.replaceOp(op, result);
    return success();
  }
};

// A batching dimension along which one operand is only a broadcast: that
// operand does not vary along it, so it is a free dimension of the other
// operand instead, and the broadcast operand is broadcast without it. The
// result is transposed back into the batching dimension's place. Dimensions
// both operands only broadcast are left to dot_general_broadcast_in_dim
// (not ported).
struct DotGeneralUnbatchBroadcast final
    : OpRewritePattern<stablehlo::DotGeneralOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(stablehlo::DotGeneralOp op,
                                PatternRewriter &rewriter) const override {
    auto dims = op.getDotDimensionNumbers();
    ArrayRef<int64_t> lhsBatch = dims.getLhsBatchingDimensions();
    ArrayRef<int64_t> rhsBatch = dims.getRhsBatchingDimensions();
    for (int64_t pair = 0, e = lhsBatch.size(); pair < e; pair++) {
      if (isOnlyBroadcast(op.getLhs(), lhsBatch[pair]) &&
          !isOnlyBroadcast(op.getRhs(), rhsBatch[pair])) {
        return unbatch(op, pair, /*fromLhs=*/true, rewriter);
      }
      if (isOnlyBroadcast(op.getRhs(), rhsBatch[pair]) &&
          !isOnlyBroadcast(op.getLhs(), lhsBatch[pair])) {
        return unbatch(op, pair, /*fromLhs=*/false, rewriter);
      }
    }
    return failure();
  }

private:
  // `v` is a broadcast that expands dimension `dim`.
  static bool isOnlyBroadcast(Value v, int64_t dim) {
    auto bcast = v.getDefiningOp<stablehlo::BroadcastInDimOp>();
    return bcast && !llvm::is_contained(bcast.getBroadcastDimensions(), dim);
  }

  // The dimensions of an operand that are neither batching nor contracting,
  // in order.
  static SmallVector<int64_t> freeDims(int64_t rank, ArrayRef<int64_t> batch,
                                       ArrayRef<int64_t> contracting) {
    SmallVector<int64_t> free;
    for (int64_t d = 0; d < rank; d++) {
      if (!llvm::is_contained(batch, d) && !llvm::is_contained(contracting, d)) {
        free.push_back(d);
      }
    }
    return free;
  }

  LogicalResult unbatch(stablehlo::DotGeneralOp op, int64_t pair, bool fromLhs,
                        PatternRewriter &rewriter) const {
    auto dims = op.getDotDimensionNumbers();
    Value bcastSide = fromLhs ? op.getLhs() : op.getRhs();
    auto bcast = bcastSide.getDefiningOp<stablehlo::BroadcastInDimOp>();
    int64_t dim = fromLhs ? dims.getLhsBatchingDimensions()[pair]
                          : dims.getRhsBatchingDimensions()[pair];

    // The broadcast without the dimension.
    auto bcastType = cast<RankedTensorType>(bcastSide.getType());
    SmallVector<int64_t> shape;
    for (int64_t d = 0, r = bcastType.getRank(); d < r; d++) {
      if (d != dim) {
        shape.push_back(bcastType.getDimSize(d));
      }
    }
    SmallVector<int64_t> bdims;
    for (int64_t d : bcast.getBroadcastDimensions()) {
      bdims.push_back(d > dim ? d - 1 : d);
    }
    // Upstream uses stablehlo::BroadcastInDimOpCreate, which skips identity
    // broadcasts; here the simplification pass that follows removes them.
    Value narrowed = stablehlo::BroadcastInDimOp::create(
        rewriter, op.getLoc(),
        RankedTensorType::get(shape, bcastType.getElementType()),
        bcast.getOperand(), rewriter.getDenseI64ArrayAttr(bdims));

    // Its dimension numbers shifted past the dropped dimension; the pair is
    // no longer batched.
    SmallVector<int64_t> lhsBatch, rhsBatch, lhsContract, rhsContract;
    for (int64_t k = 0, e = dims.getLhsBatchingDimensions().size(); k < e;
         k++) {
      if (k == pair) {
        continue;
      }
      int64_t l = dims.getLhsBatchingDimensions()[k];
      int64_t r = dims.getRhsBatchingDimensions()[k];
      lhsBatch.push_back(fromLhs && l > dim ? l - 1 : l);
      rhsBatch.push_back(!fromLhs && r > dim ? r - 1 : r);
    }
    for (int64_t l : dims.getLhsContractingDimensions()) {
      lhsContract.push_back(fromLhs && l > dim ? l - 1 : l);
    }
    for (int64_t r : dims.getRhsContractingDimensions()) {
      rhsContract.push_back(!fromLhs && r > dim ? r - 1 : r);
    }
    auto newDims = stablehlo::DotDimensionNumbersAttr::get(
        op.getContext(), lhsBatch, rhsBatch, lhsContract, rhsContract);

    Value lhs = fromLhs ? narrowed : op.getLhs();
    Value rhs = fromLhs ? op.getRhs() : narrowed;
    auto lhsType = cast<RankedTensorType>(lhs.getType());
    auto rhsType = cast<RankedTensorType>(rhs.getType());
    SmallVector<int64_t> lhsFree =
        freeDims(lhsType.getRank(), lhsBatch, lhsContract);
    SmallVector<int64_t> rhsFree =
        freeDims(rhsType.getRank(), rhsBatch, rhsContract);

    // The new result: remaining batch dimensions, lhs free, rhs free.
    SmallVector<int64_t> newShape;
    for (int64_t l : lhsBatch) {
      newShape.push_back(lhsType.getDimSize(l));
    }
    for (int64_t l : lhsFree) {
      newShape.push_back(lhsType.getDimSize(l));
    }
    for (int64_t r : rhsFree) {
      newShape.push_back(rhsType.getDimSize(r));
    }
    auto resultType = cast<RankedTensorType>(op.getType());
    auto newType = RankedTensorType::get(newShape, resultType.getElementType());
    auto dot = stablehlo::DotGeneralOp::create(
        rewriter, op.getLoc(), newType, lhs, rhs, newDims,
        op.getPrecisionConfigAttr(), op.getAlgorithmAttr());

    // Where each result dimension went: the batching pair became a free
    // dimension of the other operand.
    int64_t nb = lhsBatch.size();
    int64_t otherDim = fromLhs ? dims.getRhsBatchingDimensions()[pair]
                               : dims.getLhsBatchingDimensions()[pair];
    SmallVector<int64_t> perm;
    for (int64_t k = 0, e = dims.getLhsBatchingDimensions().size(); k < e;
         k++) {
      if (k == pair) {
        if (fromLhs) {
          perm.push_back(nb + lhsFree.size() +
                         (llvm::find(rhsFree, otherDim) - rhsFree.begin()));
        } else {
          perm.push_back(nb +
                         (llvm::find(lhsFree, otherDim) - lhsFree.begin()));
        }
        continue;
      }
      perm.push_back(k < pair ? k : k - 1);
    }
    // The original free dimensions keep their order; the moved one is skipped.
    for (int64_t k = 0, e = lhsFree.size(); k < e; k++) {
      if (fromLhs || lhsFree[k] != otherDim) {
        perm.push_back(nb + k);
      }
    }
    for (int64_t k = 0, e = rhsFree.size(); k < e; k++) {
      if (!fromLhs || rhsFree[k] != otherDim) {
        perm.push_back(nb + lhsFree.size() + k);
      }
    }
    // Upstream uses stablehlo::TransposeOpCreate, which skips identity
    // transposes; here the simplification pass that follows removes them.
    rewriter.replaceOp(op, stablehlo::TransposeOp::create(
                               rewriter, op.getLoc(), dot,
                               rewriter.getDenseI64ArrayAttr(perm)));
    return success();
  }
};

struct DotFormationPass
    : public PassWrapper<DotFormationPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DotFormationPass)

  StringRef getArgument() const override { return "jforce-dot-formation"; }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<ReduceMulToDotGeneral, DotGeneralUnbatchBroadcast>(
        &getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};
} // end anonymous namespace

namespace xla_jit {
std::unique_ptr<mlir::Pass> createDotFormationPass() {
  return std::make_unique<DotFormationPass>();
}

void registerDotFormationPass() {
  ::mlir::registerPass(
      []() -> std::unique_ptr<mlir::Pass> { return createDotFormationPass(); });
}
} // namespace xla_jit
