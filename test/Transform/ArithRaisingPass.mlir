// RUN: %jforce-opt %s --pass-pipeline='builtin.module(func.func(enzyme-arith-raise))' | FileCheck %s

// reduction(min:a) and reduction(max:b). XLA does not know the math dialect, so
// the check for NaN has to be a stablehlo.compare.
// CHECK-LABEL: func.func @min_max(
// CHECK-SAME:    %[[A:.*]]: tensor<f64>, %[[B:.*]]: tensor<f64>)
// CHECK:         %[[NAN0:.*]] = stablehlo.compare NE, %[[A]], %[[A]]
// CHECK:         %[[MAX:.*]] = stablehlo.maximum %[[A]], %[[B]]
// CHECK:         stablehlo.select %[[NAN0]], %[[B]], %[[MAX]]
// CHECK:         %[[NAN1:.*]] = stablehlo.compare NE, %[[A]], %[[A]]
// CHECK:         %[[MIN:.*]] = stablehlo.minimum %[[A]], %[[B]]
// CHECK:         stablehlo.select %[[NAN1]], %[[B]], %[[MIN]]
// CHECK-NOT:     math.
func.func @min_max(%a: tensor<f64>, %b: tensor<f64>) -> (tensor<f64>, tensor<f64>) {
  %0 = arith.maxnumf %a, %b : tensor<f64>
  %1 = arith.minnumf %a, %b : tensor<f64>
  return %0, %1 : tensor<f64>, tensor<f64>
}

// CHECK-LABEL: func.func @is_nan(
// CHECK-SAME:    %[[A:.*]]: tensor<4xf64>)
// CHECK-NEXT:    %[[NAN:.*]] = stablehlo.compare NE, %[[A]], %[[A]]
// CHECK-NEXT:    return %[[NAN]] : tensor<4xi1>
func.func @is_nan(%a: tensor<4xf64>) -> tensor<4xi1> {
  %0 = math.isnan %a : tensor<4xf64>
  return %0 : tensor<4xi1>
}
