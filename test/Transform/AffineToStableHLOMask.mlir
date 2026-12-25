// RUN: split-file %s %t
// RUN: %jforce-opt %t/order.mlir --enzyme-affine-to-stablehlo | FileCheck %s --check-prefix=ORDER
// RUN: %jforce-opt %t/store-outside.mlir --enzyme-affine-to-stablehlo | FileCheck %s --check-prefix=STORE
// RUN: %jforce-opt %t/load-outside.mlir --enzyme-affine-to-stablehlo | FileCheck %s --check-prefix=LOAD

// A store under affine.if becomes select(mask, new, old) and is written back
// with a dynamic_update_slice.

//--- order.mlir
// The select has the ivs of the mask first, here (i, j). The array is indexed
// (j, i), so the result has to be transposed, not reshaped.
// ORDER-LABEL: func.func private @order_raised(
// ORDER:         %[[SEL:.*]] = stablehlo.select {{.*}} : tensor<7x4xi1>, tensor<7x4xf64>
// ORDER:         %[[T:.*]] = stablehlo.transpose %[[SEL]], dims = [1, 0] : (tensor<7x4xf64>) -> tensor<4x7xf64>
// ORDER:         %[[UPD:.*]] = stablehlo.reshape %[[T]]
// ORDER:         stablehlo.dynamic_update_slice %arg1, %[[UPD]]
func.func @order(%x: memref<4x7xf64>, %y: memref<4x7xf64>) {
  affine.parallel (%j, %i) = (0, 0) to (4, 7) {
    affine.if affine_set<(d0) : (d0 - 2 == 0)>(%i) {
      %0 = affine.load %x[%j, %i] : memref<4x7xf64>
      affine.store %0, %y[%j, %i] : memref<4x7xf64>
    }
  }
  return
}

//--- store-outside.mlir
// if (i >= 2) y(i-1) = x(i): the first iteration would store to y(0). y is
// padded, and the old values have to come from the padded y.
// STORE-LABEL: func.func private @store_outside_raised(
// STORE:         %[[PAD:.*]] = stablehlo.pad %arg1, %{{.*}}, low = [1], high = [0], interior = [0] : (tensor<7xf64>, tensor<f64>) -> tensor<8xf64>
// STORE:         stablehlo.dynamic_slice %[[PAD]], %{{.*}}, sizes = [7]
// STORE:         stablehlo.dynamic_update_slice %[[PAD]],
func.func @store_outside(%x: memref<7xf64>, %y: memref<7xf64>) {
  affine.parallel (%i) = (0) to (7) {
    affine.if affine_set<(d0) : (d0 - 1 >= 0)>(%i) {
      %0 = affine.load %x[%i] : memref<7xf64>
      affine.store %0, %y[%i - 1] : memref<7xf64>
    }
  }
  return
}

//--- load-outside.mlir
// if (i >= 2) y(i, t) = x(i-1, t) with a serial loop over t: x is read with a
// dynamic_slice, which would move a start of -1 to 0.
// LOAD-LABEL: func.func private @load_outside_raised(
// LOAD:         %[[PAD:.*]] = stablehlo.pad %arg0, %{{.*}}, low = [0, 1], high = [0, 0], interior = [0, 0] : (tensor<4x7xf64>, tensor<f64>) -> tensor<4x8xf64>
// LOAD:         stablehlo.dynamic_slice %[[PAD]], %{{.*}}, sizes = [4, 7]
func.func @load_outside(%x: memref<4x7xf64>, %y: memref<4x7xf64>) {
  affine.parallel (%i) = (0) to (7) {
    affine.for %t = 0 to 4 {
      affine.if affine_set<(d0) : (d0 - 1 >= 0)>(%i) {
        %0 = affine.load %x[%t, %i - 1] : memref<4x7xf64>
        affine.store %0, %y[%t, %i] : memref<4x7xf64>
      }
    }
  }
  return
}
