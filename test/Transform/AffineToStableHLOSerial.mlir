// RUN: not %jforce-opt %s --enzyme-affine-to-stablehlo 2>&1 | FileCheck %s

// A recurrence, as in PolyBench deriche and adi: each %j needs the result of
// the previous one. It must be rejected, not raised to a stablehlo.while or
// unrolled.
// CHECK-NOT: stablehlo.while
// CHECK:     error: serial loop is not supported
// CHECK-NOT: stablehlo.while
func.func @recurrence(%x: memref<6x5xf64>, %y: memref<6x5xf64>) {
  %zero = arith.constant 0.0 : f64
  affine.parallel (%i) = (0) to (6) {
    %r = affine.for %j = 0 to 5 iter_args(%a = %zero) -> (f64) {
      %0 = affine.load %x[%i, %j] : memref<6x5xf64>
      %1 = arith.mulf %a, %0 : f64
      %2 = arith.addf %1, %0 : f64
      affine.store %2, %y[%i, %j] : memref<6x5xf64>
      affine.yield %2 : f64
    }
  }
  return
}
