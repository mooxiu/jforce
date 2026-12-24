/// Copied and Adapted from Enzyme-JAX (OptimizeCommunication.cpp at commit
/// 49d599a):
///   DUSSinkSlicesComm   (with its Widener)
///   DUSToPadComm
///
/// A stencil such as
///   do i = 2, n-1; b(i) = a(i-1) + a(i+1)
/// is raised to
///   dynamic_update_slice(b, add(slice(a, [0:n-2]), slice(a, [2:n])), 1)
/// The slices are n-2 long, so their shards do not line up with those of a and
/// b, and XLA all-gathers a and b. This pass computes the update on all n rows
/// instead, so that everything has the shape, and the shards, of the array:
///   l = pad(slice(a, [0:n-1]), 0, low = 1)     // a(i-1)
///   r = pad(slice(a, [1:n]), 0, high = 1)      // a(i+1)
///   select(1 <= iota < n-1, add(l, r), b)
/// Each shifted read is now one exchange of the boundary rows (halo).
///
/// Different from upstream, measured with our PJRT plugin on 3 GPUs:
/// 1. A shifted read is slice + pad, not enzymexla.rotate: a rotation also
///    exchanges the rows that wrap around (heat-3d n=600: 5.3 -> 9.0 ms).
/// 2. The result is a select, not dynamic_update_slice(b, slice(wide)): XLA
///    all-gathers the latter without --xla_enable_enzyme_comms_opt.
/// 3. Every narrow dimension is widened, not only the sharded ones (heat-3d
///    n=600: 5.3 -> 3.8 ms). So the pass does not look at the shardings; run it
///    only when the arrays are split, it makes one GPU compute more.

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "../Passes.h"

using namespace mlir;

namespace xla_jit {
#define GEN_PASS_DEF_OPTIMIZECOMMUNICATIONPASS
#include "transform/Passes.h.inc"
} // namespace xla_jit

namespace {

// The start of the window `dus` writes; fails if it is not constant or if
// dynamic_update_slice would clamp it.
static LogicalResult getDUSWindow(stablehlo::DynamicUpdateSliceOp dus,
                                  SmallVectorImpl<int64_t> &starts) {
  auto ty = dus.getType();
  auto updTy = dus.getUpdate().getType();
  for (auto [d, index] : llvm::enumerate(dus.getStartIndices())) {
    APInt value;
    if (!matchPattern(index, m_ConstantInt(&value))) {
      return failure();
    }
    int64_t start = value.getSExtValue();
    if (start < 0 || start + updTy.getDimSize(d) > ty.getDimSize(d)) {
      return failure();
    }
    starts.push_back(start);
  }
  return success();
}

// A scalar zero of the element type of `v`.
static Value createZero(OpBuilder &builder, Location loc, Value v) {
  auto ty = RankedTensorType::get({}, getElementTypeOrSelf(v));
  return stablehlo::ConstantOp::create(
      builder, loc, cast<ElementsAttr>(builder.getZeroAttr(ty)));
}

// Pads `v` with low[d] and high[d] entries `padding` on dimension d.
static Value createPad(OpBuilder &builder, Location loc, Value v, Value padding,
                       ArrayRef<int64_t> low, ArrayRef<int64_t> high) {
  SmallVector<int64_t> interior(low.size(), 0);
  return stablehlo::PadOp::create(builder, loc, v, padding, low, high,
                                  interior);
}

// Builds values whose dimension `dim` is `lo + size + hi` long (lo, hi >= 0)
// and whose entry i along it equals entry i - lo of the original wherever both
// exist; the other entries are unspecified. E.g. for v = slice(a, [1:n-1]),
// widen(v, 0, 1, 1) is a.
struct Widener {
  PatternRewriter &rewriter;
  // Every op created, so that a failed attempt can be undone.
  SmallVector<Operation *> created;
  // (v, dim, lo, hi) -> the wide value, null if v cannot be widened.
  DenseMap<std::tuple<Value, int64_t, int64_t, int64_t>, Value> cache;

  explicit Widener(PatternRewriter &rewriter) : rewriter(rewriter) {}

  void rollback() {
    for (Operation *op : llvm::reverse(created)) {
      rewriter.eraseOp(op);
    }
    created.clear();
    cache.clear();
  }

  Value track(Value v) {
    created.push_back(v.getDefiningOp());
    return v;
  }

  Value widen(Value v, int64_t dim, int64_t lo, int64_t hi) {
    if (lo == 0 && hi == 0) {
      return v;
    }
    auto key = std::make_tuple(v, dim, lo, hi);
    if (auto it = cache.find(key); it != cache.end()) {
      return it->second;
    }
    Value res = widenImpl(v, dim, lo, hi);
    cache[key] = res;
    return res;
  }

  // Moves the window of the slice. Where the new window leaves the operand x,
  // x itself is widened if it can be, else (e.g. an argument) the rows outside
  // x are zeros.
  Value widenSlice(stablehlo::SliceOp slice, int64_t dim, int64_t lo,
                   int64_t hi) {
    if (slice.getStrides()[dim] != 1) {
      return nullptr;
    }
    Location loc = slice.getLoc();
    Value x = slice.getOperand();
    int64_t size = slice.getOperand().getType().getDimSize(dim);
    SmallVector<int64_t> starts(slice.getStartIndices());
    SmallVector<int64_t> limits(slice.getLimitIndices());
    starts[dim] -= lo;
    limits[dim] += hi;

    int64_t low = std::max<int64_t>(0, -starts[dim]);
    int64_t high = std::max<int64_t>(0, limits[dim] - size);
    if (low > 0 && high > 0) {
      if (Value wide = widen(x, dim, low, high)) {
        x = wide;
        starts[dim] += low;
        limits[dim] += low;
        low = 0;
        high = 0;
      }
    }
    // The shards only line up when the window is as long as x.
    if ((low > 0 || high > 0) && limits[dim] - starts[dim] != size) {
      return nullptr;
    }
    starts[dim] += low;
    limits[dim] -= high;
    if (starts[dim] >= limits[dim]) {
      return nullptr;
    }

    auto xTy = cast<RankedTensorType>(x.getType());
    bool whole = llvm::all_of(slice.getStrides(),
                              [](int64_t stride) { return stride == 1; });
    for (int64_t d = 0; d < xTy.getRank() && whole; d++) {
      whole = starts[d] == 0 && limits[d] == xTy.getDimSize(d);
    }
    Value res = x;
    if (!whole) {
      res = track(stablehlo::SliceOp::create(rewriter, loc, x, starts, limits,
                                             slice.getStrides()));
    }
    if (low == 0 && high == 0) {
      return res;
    }
    SmallVector<int64_t> lows(xTy.getRank(), 0);
    SmallVector<int64_t> highs(xTy.getRank(), 0);
    lows[dim] = low;
    highs[dim] = high;
    Value zero = track(createZero(rewriter, loc, res));
    return track(createPad(rewriter, loc, res, zero, lows, highs));
  }

  Value widenImpl(Value v, int64_t dim, int64_t lo, int64_t hi) {
    Operation *op = v.getDefiningOp();
    if (!op) {
      return nullptr;
    }
    auto ty = cast<RankedTensorType>(v.getType());
    SmallVector<int64_t> shape(ty.getShape());
    shape[dim] += lo + hi;
    auto newTy = RankedTensorType::get(shape, ty.getElementType());
    Location loc = op->getLoc();

    if (auto constant = dyn_cast<stablehlo::ConstantOp>(op)) {
      auto splat = dyn_cast<SplatElementsAttr>(constant.getValue());
      if (!splat) {
        return nullptr;
      }
      return track(stablehlo::ConstantOp::create(
          rewriter, loc,
          cast<ElementsAttr>(SplatElementsAttr::get(
              newTy, splat.getSplatValue<Attribute>()))));
    }
    if (auto slice = dyn_cast<stablehlo::SliceOp>(op)) {
      return widenSlice(slice, dim, lo, hi);
    }
    if (auto pad = dyn_cast<stablehlo::PadOp>(op)) {
      if (pad.getInteriorPadding()[dim] != 0) {
        return nullptr;
      }
      SmallVector<int64_t> low(pad.getEdgePaddingLow());
      SmallVector<int64_t> high(pad.getEdgePaddingHigh());
      // Not padded on dim, e.g. a(i-1, j) already widened on i: widen what is
      // padded, so that it reads the whole rows of the array.
      Value x = nullptr;
      if (low[dim] == 0 && high[dim] == 0) {
        x = widen(pad.getOperand(), dim, lo, hi);
      }
      if (!x) {
        x = pad.getOperand();
        low[dim] += lo;
        high[dim] += hi;
      }
      return track(stablehlo::PadOp::create(rewriter, loc, x,
                                            pad.getPaddingValue(), low, high,
                                            pad.getInteriorPadding()));
    }
    if (auto bcast = dyn_cast<stablehlo::BroadcastInDimOp>(op)) {
      Value x = bcast.getOperand();
      for (auto [srcDim, d] : llvm::enumerate(bcast.getBroadcastDimensions())) {
        if (d == dim && bcast.getOperand().getType().getDimSize(srcDim) != 1) {
          x = widen(x, srcDim, lo, hi);
        }
      }
      if (!x) {
        return nullptr;
      }
      return track(stablehlo::BroadcastInDimOp::create(
          rewriter, loc, newTy, x, bcast.getBroadcastDimensions()));
    }
    if (auto iota = dyn_cast<stablehlo::IotaOp>(op)) {
      int64_t iotaDim = iota.getIotaDimension();
      Value res = track(
          stablehlo::IotaOp::create(rewriter, loc, newTy, iotaDim));
      if (iotaDim != dim || lo == 0) {
        return res;
      }
      if (!ty.getElementType().isInteger()) {
        return nullptr;
      }
      Value shift = track(stablehlo::ConstantOp::create(
          rewriter, loc,
          cast<ElementsAttr>(DenseElementsAttr::get(
              newTy, rewriter.getIntegerAttr(ty.getElementType(), lo)))));
      return track(stablehlo::SubtractOp::create(rewriter, loc, res, shift));
    }
    if (isa<stablehlo::StablehloDialect>(op->getDialect()) &&
        op->getNumResults() == 1 && op->getNumRegions() == 0 &&
        (op->hasTrait<OpTrait::Elementwise>() ||
         isa<stablehlo::SelectOp, stablehlo::ClampOp>(op))) {
      SmallVector<Value> operands;
      for (Value operand : op->getOperands()) {
        auto operandTy = cast<RankedTensorType>(operand.getType());
        // The scalar predicate or bounds of a select or clamp.
        if (operandTy.getRank() == 0) {
          operands.push_back(operand);
          continue;
        }
        Value wide = widen(operand, dim, lo, hi);
        if (!wide) {
          return nullptr;
        }
        operands.push_back(wide);
      }
      OperationState state(loc, op->getName());
      state.addOperands(operands);
      state.addTypes(newTy);
      state.addAttributes(op->getAttrs());
      return track(rewriter.create(state)->getResult(0));
    }
    return nullptr;
  }
};

struct DUSSinkSlicesComm
    : public OpRewritePattern<stablehlo::DynamicUpdateSliceOp> {
  int maxExtraPercent;

  DUSSinkSlicesComm(MLIRContext *context, int maxExtraPercent)
      : OpRewritePattern(context), maxExtraPercent(maxExtraPercent) {}

  // start[d] <= index < start[d] + size[d] on every narrow dimension d.
  static Value createWindowMask(PatternRewriter &rewriter, Location loc,
                                RankedTensorType ty, RankedTensorType updTy,
                                ArrayRef<int64_t> starts) {
    auto indexTy =
        RankedTensorType::get(ty.getShape(), rewriter.getI64Type());
    Value mask;
    auto addBound = [&](Value index, int64_t bound,
                        stablehlo::ComparisonDirection direction) {
      Value boundValue = stablehlo::ConstantOp::create(
          rewriter, loc,
          cast<ElementsAttr>(DenseElementsAttr::get(indexTy, bound)));
      Value inside = stablehlo::CompareOp::create(rewriter, loc, index,
                                                  boundValue, direction);
      mask = mask ? stablehlo::AndOp::create(rewriter, loc, mask, inside)
                        .getResult()
                  : inside;
    };
    for (int64_t d = 0; d < ty.getRank(); d++) {
      if (updTy.getDimSize(d) == ty.getDimSize(d)) {
        continue;
      }
      Value index = stablehlo::IotaOp::create(rewriter, loc, indexTy, d);
      addBound(index, starts[d], stablehlo::ComparisonDirection::GE);
      addBound(index, starts[d] + updTy.getDimSize(d),
               stablehlo::ComparisonDirection::LT);
    }
    return mask;
  }

  LogicalResult matchAndRewrite(stablehlo::DynamicUpdateSliceOp dus,
                                PatternRewriter &rewriter) const override {
    auto ty = dus.getType();
    auto updTy = dus.getUpdate().getType();
    SmallVector<int64_t> starts;
    if (ty == updTy || failed(getDUSWindow(dus, starts))) {
      return failure();
    }
    // The select computes and writes the whole array, however little of it the
    // update writes.
    int64_t extra = ty.getNumElements() - updTy.getNumElements();
    if (extra * 100 > maxExtraPercent * updTy.getNumElements()) {
      return failure();
    }

    Location loc = dus.getLoc();
    Widener widener(rewriter);
    Value wide = dus.getUpdate();
    for (int64_t d = 0; d < ty.getRank() && wide; d++) {
      wide = widener.widen(wide, d, starts[d],
                           ty.getDimSize(d) - starts[d] - updTy.getDimSize(d));
    }
    if (!wide) {
      // DUSToPadComm: the update stays narrow, only the write is aligned.
      widener.rollback();
      SmallVector<int64_t> high;
      for (int64_t d = 0; d < ty.getRank(); d++) {
        high.push_back(ty.getDimSize(d) - starts[d] - updTy.getDimSize(d));
      }
      Value zero = createZero(rewriter, loc, dus.getUpdate());
      wide = createPad(rewriter, loc, dus.getUpdate(), zero, starts, high);
    }
    Value mask = createWindowMask(rewriter, loc, ty, updTy, starts);
    rewriter.replaceOpWithNewOp<stablehlo::SelectOp>(dus, mask, wide,
                                                     dus.getOperand());
    return success();
  }
};

struct OptimizeCommunicationPass
    : public xla_jit::impl::OptimizeCommunicationPassBase<
          OptimizeCommunicationPass> {
  using OptimizeCommunicationPassBase::OptimizeCommunicationPassBase;

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<DUSSinkSlicesComm>(&getContext(), maxExtraPercent);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace
