// RUN: %jforce-opt %s --split-input-file --enzyme-affine-to-stablehlo | FileCheck %s

// y(i) = y(i) + sum of x(i-1, t) over t: the dimension that is not reduced
// has the index i - 1, not just a loop variable.
// CHECK-LABEL: func.func private @shifted_raised(
// CHECK:         stablehlo.slice %arg1 [0:4, 0:6] : (tensor<4x7xf64>) -> tensor<4x6xf64>
// CHECK:         stablehlo.reduce(%{{.*}} init: %{{.*}}) applies stablehlo.add across dimensions = [0] : (tensor<4x6xf64>, tensor<f64>) -> tensor<6xf64>
func.func @shifted(%y: memref<7xf64>, %x: memref<4x7xf64>) {
  affine.parallel (%i) = (1) to (7) {
    %0 = affine.load %y[%i] : memref<7xf64>
    %1 = affine.parallel (%t) = (0) to (4) reduce ("addf") -> (f64) {
      %3 = affine.load %x[%t, %i - 1] : memref<4x7xf64>
      affine.yield %3 : f64
    }
    %2 = arith.addf %0, %1 : f64
    affine.store %2, %y[%i] : memref<7xf64>
  }
  return
}

// -----

// y(i) = sum of x(i) over t: x(i) does not depend on t, but it is still added
// 4 times.
// CHECK-LABEL: func.func private @invariant_raised(
// CHECK:         %[[X:.*]] = stablehlo.broadcast_in_dim %{{.*}}, dims = [0] : (tensor<7xf64>) -> tensor<7x4xf64>
// CHECK:         stablehlo.reduce(%[[X]] init: %{{.*}}) applies stablehlo.add across dimensions = [1] : (tensor<7x4xf64>, tensor<f64>) -> tensor<7xf64>
func.func @invariant(%y: memref<7xf64>, %x: memref<7xf64>) {
  affine.parallel (%i) = (0) to (7) {
    %1 = affine.parallel (%t) = (0) to (4) reduce ("addf") -> (f64) {
      %3 = affine.load %x[%i] : memref<7xf64>
      affine.yield %3 : f64
    }
    affine.store %1, %y[%i] : memref<7xf64>
  }
  return
}

// -----

// The same with both loops in one op, as collapse(2) reduction(+:s) gives.
// CHECK-LABEL: func.func private @partly_invariant_raised(
// CHECK:         %[[X:.*]] = stablehlo.broadcast_in_dim %{{.*}}, dims = [0] : (tensor<7xf64>) -> tensor<7x4xf64>
// CHECK:         stablehlo.reduce(%[[X]] init: %{{.*}}) applies stablehlo.add across dimensions = [0, 1] : (tensor<7x4xf64>, tensor<f64>) -> tensor<f64>
func.func @partly_invariant(%s: memref<1xf64>, %x: memref<7xf64>) {
  %1 = affine.parallel (%t, %i) = (0, 0) to (4, 7) reduce ("addf") -> (f64) {
    %3 = affine.load %x[%i] : memref<7xf64>
    affine.yield %3 : f64
  }
  affine.store %1, %s[0] : memref<1xf64>
  return
}
