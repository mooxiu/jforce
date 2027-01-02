// RUN: split-file %s %t
// RUN: %jforce-opt %t/load.mlir --enzyme-affine-to-stablehlo | FileCheck %s --check-prefix=LOAD
// RUN: %jforce-opt %t/store.mlir --enzyme-affine-to-stablehlo | FileCheck %s --check-prefix=STORE
// RUN: %jforce-opt %t/conditional.mlir --enzyme-affine-to-stablehlo | FileCheck %s --check-prefix=COND
// RUN: %jforce-opt %t/conditional-memref.mlir --enzyme-affine-to-stablehlo | FileCheck %s --check-prefix=COND-MEMREF
// RUN: %jforce-opt %t/shared-iv.mlir --enzyme-affine-to-stablehlo | FileCheck %s --check-prefix=SHARED

// A symbol index only depends on a value computed outside the loops, such as
// the time step of a host loop. Its access becomes a gather or scatter.

//--- load.mlir
// PolyBench fdtd-2d: ey(j, 0) = fict(t).
// LOAD-LABEL: func.func private @load_raised(
// LOAD:         "stablehlo.gather"({{.*}}) {{.*}} : (tensor<50xf64>, tensor<1xi64>) -> tensor<f64>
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
// Where the condition is false, the index is -1: scatter skips indices that are
// out of bounds.
// COND-LABEL: func.func private @conditional_raised(
// COND:         %[[MASK:.*]] = stablehlo.compare GE
// COND:         %[[M:.*]] = stablehlo.broadcast_in_dim %[[MASK]], dims = [0] : (tensor<5xi1>) -> tensor<5xi1>
// COND:         %[[OUT:.*]] = stablehlo.constant dense<-1> : tensor<5x1xi64>
// COND:         %[[M2:.*]] = stablehlo.broadcast_in_dim %[[M]], dims = [0] : (tensor<5xi1>) -> tensor<5x1xi1>
// COND:         %[[IDX:.*]] = stablehlo.select %[[M2]], %{{.*}}, %[[OUT]] : tensor<5x1xi1>, tensor<5x1xi64>
// COND:         "stablehlo.scatter"(%arg1, %[[IDX]],
func.func @conditional(%x: memref<5xf64>, %y: memref<10xf64>) {
  affine.parallel (%i) = (0) to (5) {
    affine.if affine_set<(d0) : (d0 - 3 >= 0)>(%i) {
      %0 = affine.load %x[%i] : memref<5xf64>
      affine.store %0, %y[%i * 2] : memref<10xf64>
    }
  }
  return
}

//--- conditional-memref.mlir
// miniWeather set_halo_values_z: if (l == 3) s(n, l) = 0, n only known at
// runtime. The condition depends on an iv, so does the index.
// COND-MEMREF-LABEL: func.func private @conditional_memref_raised(
// COND-MEMREF:         stablehlo.select %{{.*}} : tensor<4x2xi1>, tensor<4x2xi64>
// COND-MEMREF:         "stablehlo.scatter"
// COND-MEMREF:         (tensor<4x6xf64>, tensor<4x2xi64>, tensor<4xf64>) -> tensor<4x6xf64>
func.func @conditional_memref(%n: memref<i32>, %s: memref<4x6xf64>) {
  %zero = arith.constant 0.0 : f64
  %0 = affine.load %n[] : memref<i32>
  %1 = arith.index_cast %0 : i32 to index
  affine.parallel (%l) = (0) to (4) {
    affine.if affine_set<(d0) : (d0 - 2 == 0)>(%l) {
      memref.store %zero, %s[%l, %1] : memref<4x6xf64>
    }
  }
  return
}

//--- shared-iv.mlir
// y(i, i) = x(i) stores 5 elements, not 5 * 5.
// SHARED-LABEL: func.func private @shared_iv_raised(
// SHARED:         "stablehlo.scatter"
// SHARED:         (tensor<5x5xf64>, tensor<5x2xi64>, tensor<5xf64>) -> tensor<5x5xf64>
func.func @shared_iv(%x: memref<5xf64>, %y: memref<5x5xf64>) {
  affine.parallel (%i) = (0) to (5) {
    %0 = affine.load %x[%i] : memref<5xf64>
    affine.store %0, %y[%i, %i] : memref<5x5xf64>
  }
  return
}
