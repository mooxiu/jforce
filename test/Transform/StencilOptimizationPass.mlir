// RUN: %jforce-opt %s --jforce-stencil-optimization

func.func @two_dims(%b: tensor<12x8xf64>, %u: tensor<10x5xf64>) -> tensor<12x8xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %0 = stablehlo.dynamic_update_slice %b, %u, %c1, %c2 : (tensor<12x8xf64>, tensor<10x5xf64>, tensor<i64>, tensor<i64>) -> tensor<12x8xf64>
  return %0 : tensor<12x8xf64>
}

func.func @dynamic_start(%b: tensor<12xf64>, %u: tensor<10xf64>, %i: tensor<i64>) -> tensor<12xf64> {
  %0 = stablehlo.dynamic_update_slice %b, %u, %i : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

func.func @out_of_bounds(%b: tensor<12xf64>, %u: tensor<10xf64>) -> tensor<12xf64> {
  %c5 = stablehlo.constant dense<5> : tensor<i64>
  %0 = stablehlo.dynamic_update_slice %b, %u, %c5 : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}
