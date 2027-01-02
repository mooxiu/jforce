// RUN: %jforce-opt %s --pass-pipeline='builtin.module(enzyme-affine-to-stablehlo,func.func(enzyme-arith-raise))' | FileCheck %s

// m(i) = k(i)**2 with integers. x(i)**2 with a real x is math.fpowi, which the
// runtime pipeline expands to x(i)*x(i) before this pass.
// CHECK-LABEL: func.func private @ipowi_raised(
// CHECK:         stablehlo.power %{{.*}}, %{{.*}} : tensor<6xi32>
// CHECK-NOT:     math.ipowi
func.func @ipowi(%k: memref<6xi32>, %m: memref<6xi32>) {
  %c2 = arith.constant 2 : i32
  affine.parallel (%i) = (0) to (6) {
    %0 = affine.load %k[%i] : memref<6xi32>
    %1 = math.ipowi %0, %c2 : i32
    affine.store %1, %m[%i] : memref<6xi32>
  }
  return
}
