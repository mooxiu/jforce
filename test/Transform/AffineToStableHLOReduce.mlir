// RUN: %jforce-opt %s --enzyme-affine-to-stablehlo | FileCheck %s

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
