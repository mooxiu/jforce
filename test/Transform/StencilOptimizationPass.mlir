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

func.func @jacobi(%b: tensor<12xf64>, %a: tensor<12xf64>) -> tensor<12xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %three = stablehlo.constant dense<3.0> : tensor<10xf64>
  %l = stablehlo.slice %a [0:10] : (tensor<12xf64>) -> tensor<10xf64>
  %m = stablehlo.slice %a [1:11] : (tensor<12xf64>) -> tensor<10xf64>
  %r = stablehlo.slice %a [2:12] : (tensor<12xf64>) -> tensor<10xf64>
  %s1 = stablehlo.add %l, %m : tensor<10xf64>
  %s2 = stablehlo.add %s1, %r : tensor<10xf64>
  %u = stablehlo.divide %s2, %three : tensor<10xf64>
  %0 = stablehlo.dynamic_update_slice %b, %u, %c1 : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

func.func @copy(%b: tensor<12xf64>, %a: tensor<12xf64>) -> tensor<12xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %m = stablehlo.slice %a [1:11] : (tensor<12xf64>) -> tensor<10xf64>
  %0 = stablehlo.dynamic_update_slice %b, %m, %c1 : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

func.func @select_scalar(%b: tensor<12xf64>, %a: tensor<12xf64>, %p: tensor<i1>, %v: tensor<10xf64>) -> tensor<12xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %m = stablehlo.slice %a [1:11] : (tensor<12xf64>) -> tensor<10xf64>
  %u = stablehlo.select %p, %m, %v : tensor<i1>, tensor<10xf64>
  %0 = stablehlo.dynamic_update_slice %b, %u, %c1 : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

func.func @argument(%b: tensor<12xf64>, %u: tensor<10xf64>) -> tensor<12xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %0 = stablehlo.dynamic_update_slice %b, %u, %c1 : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

func.func @strided(%b: tensor<12xf64>, %a: tensor<20xf64>) -> tensor<12xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %m = stablehlo.slice %a [0:20:2] : (tensor<20xf64>) -> tensor<10xf64>
  %0 = stablehlo.dynamic_update_slice %b, %m, %c1 : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

func.func @through_reverse(%b: tensor<12xf64>, %a: tensor<12xf64>) -> tensor<12xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %m = stablehlo.slice %a [1:11] : (tensor<12xf64>) -> tensor<10xf64>
  %u = stablehlo.reverse %m, dims = [0] : tensor<10xf64>
  %0 = stablehlo.dynamic_update_slice %b, %u, %c1 : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

func.func @box2d(%b: tensor<12x8xf64>, %a: tensor<12x8xf64>) -> tensor<12x8xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %m = stablehlo.slice %a [1:11, 2:7] : (tensor<12x8xf64>) -> tensor<10x5xf64>
  %0 = stablehlo.dynamic_update_slice %b, %m, %c1, %c2 : (tensor<12x8xf64>, tensor<10x5xf64>, tensor<i64>, tensor<i64>) -> tensor<12x8xf64>
  return %0 : tensor<12x8xf64>
}

func.func @one_dim(%b: tensor<12x8xf64>, %a: tensor<12x8xf64>) -> tensor<12x8xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %m = stablehlo.slice %a [0:12, 2:7] : (tensor<12x8xf64>) -> tensor<12x5xf64>
  %0 = stablehlo.dynamic_update_slice %b, %m, %c0, %c2 : (tensor<12x8xf64>, tensor<12x5xf64>, tensor<i64>, tensor<i64>) -> tensor<12x8xf64>
  return %0 : tensor<12x8xf64>
}
