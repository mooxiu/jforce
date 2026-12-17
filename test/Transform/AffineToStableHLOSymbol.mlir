// RUN: split-file %s %t
// RUN: %jforce-opt %t/load.mlir --enzyme-affine-to-stablehlo | FileCheck %s --check-prefix=LOAD
// RUN: %jforce-opt %t/store.mlir --enzyme-affine-to-stablehlo | FileCheck %s --check-prefix=STORE
// RUN: not %jforce-opt %t/conditional.mlir --enzyme-affine-to-stablehlo 2>&1 | FileCheck %s --check-prefix=COND

// A symbol index only depends on a value computed outside the loops, such as
// the time step of a host loop. Its access becomes a gather or scatter.

//--- load.mlir
// PolyBench fdtd-2d: ey(j, 0) = fict(t).
// LOAD-LABEL: func.func private @load_raised(
// LOAD:         "stablehlo.gather"({{.*}}) {{.*}} : (tensor<50xf64>, tensor<1x1xi64>) -> tensor<1xf64>
// LOAD:         return
func.func @load(%t: memref<i32>, %fict: memref<50xf64>, %ey: memref<6x5xf64>) {
  %0 = affine.load %t[] : memref<i32>
  %1 = arith.index_cast %0 : i32 to index
  affine.parallel (%j) = (0) to (5) {
    %2 = affine.load %fict[symbol(%1)] : memref<50xf64>
    affine.store %2, %ey[0, %j] : memref<6x5xf64>
  }
  return
}

//--- store.mlir
// STORE-LABEL: func.func private @store_raised(
// STORE:         "stablehlo.scatter"
// STORE:         (tensor<6x5xf64>, tensor<5x2xi64>, tensor<5xf64>) -> tensor<6x5xf64>
// STORE:         return
func.func @store(%t: memref<i32>, %x: memref<5xf64>, %y: memref<6x5xf64>) {
  %0 = affine.load %t[] : memref<i32>
  %1 = arith.index_cast %0 : i32 to index
  affine.parallel (%j) = (0) to (5) {
    %2 = affine.load %x[%j] : memref<5xf64>
    affine.store %2, %y[symbol(%1), %j] : memref<6x5xf64>
  }
  return
}

//--- conditional.mlir
// A scatter would ignore the condition.
// COND: error: conditional affine.store (scatter) is not supported
func.func @conditional(%x: memref<5xf64>, %y: memref<10xf64>) {
  affine.parallel (%i) = (0) to (5) {
    affine.if affine_set<(d0) : (d0 - 3 >= 0)>(%i) {
      %0 = affine.load %x[%i] : memref<5xf64>
      affine.store %0, %y[%i * 2] : memref<10xf64>
    }
  }
  return
}
