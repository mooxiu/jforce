// RUN: %jforce-opt %s --jforce-mark-dead-args | FileCheck %s

// A by-value argument (jit.literal_val) is dead when its only use is its own
// return slot, or when it has no use at all.
// CHECK-LABEL: func.func @main(
// Loop variable, only returned as is: dead.
// CHECK-SAME: %arg0: tensor<i32> {jit.dead_arg, jit.literal_val = 0 : i64},
// Value scalar (2.0), read by the kernel and also returned as is: kept.
// CHECK-SAME: %arg1: tensor<f64> {jit.literal_val = 4611686018427387904 : i64},
// Shape argument, no use left after PropagateConstants: dead.
// CHECK-SAME: %arg2: tensor<i32> {jit.dead_arg, jit.literal_val = 4 : i64, jit.shape_arg},
// Array returned as is: not by value, not marked.
// CHECK-SAME: %arg3: tensor<4xf64>,
// CHECK-SAME: %arg4: tensor<4xf64>,
// By-value arguments returned in each other's slot: kept.
// CHECK-SAME: %arg5: tensor<i32> {jit.literal_val = 1 : i64},
// CHECK-SAME: %arg6: tensor<i32> {jit.literal_val = 2 : i64})
func.func @main(%arg0: tensor<i32> {jit.literal_val = 0 : i64},
                %arg1: tensor<f64> {jit.literal_val = 4611686018427387904 : i64},
                %arg2: tensor<i32> {jit.literal_val = 4 : i64, jit.shape_arg},
                %arg3: tensor<4xf64>,
                %arg4: tensor<4xf64>,
                %arg5: tensor<i32> {jit.literal_val = 1 : i64},
                %arg6: tensor<i32> {jit.literal_val = 2 : i64})
    -> (tensor<i32>, tensor<f64>, tensor<i32>, tensor<4xf64>, tensor<4xf64>, tensor<i32>, tensor<i32>) {
  %c = stablehlo.constant dense<4> : tensor<i32>
  %0 = stablehlo.broadcast_in_dim %arg1, dims = [] : (tensor<f64>) -> tensor<4xf64>
  %1 = stablehlo.multiply %0, %arg4 : tensor<4xf64>
  return %arg0, %arg1, %c, %arg3, %1, %arg6, %arg5 : tensor<i32>, tensor<f64>, tensor<i32>, tensor<4xf64>, tensor<4xf64>, tensor<i32>, tensor<i32>
}

// An external function has no body: left as is.
// CHECK-LABEL: func.func private @external(
// CHECK-SAME: tensor<i32> {jit.literal_val = 0 : i64})
func.func private @external(tensor<i32> {jit.literal_val = 0 : i64})
