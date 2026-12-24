// RUN: %jforce-opt %s --jforce-stencil-optimization=min-written-fraction=0.75 | FileCheck %s
// RUN: %jforce-opt %s --jforce-stencil-optimization=min-written-fraction=0 | FileCheck %s --check-prefix=ANY-SIZE

// dynamic_update_slice(b, u, start) becomes select(mask, pad(u), b), where the
// mask is start <= index < start + size on every dimension. Only updates
// computed from a slice that write most of the array are rewritten.

// Not rewritten: the update is an argument, not computed from a slice.
// CHECK-LABEL: func.func @two_dims(
// CHECK: stablehlo.dynamic_update_slice
func.func @two_dims(%b: tensor<12x8xf64>, %u: tensor<10x5xf64>) -> tensor<12x8xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %0 = stablehlo.dynamic_update_slice %b, %u, %c1, %c2 : (tensor<12x8xf64>, tensor<10x5xf64>, tensor<i64>, tensor<i64>) -> tensor<12x8xf64>
  return %0 : tensor<12x8xf64>
}

// Not rewritten: the start is not a constant.
// CHECK-LABEL: func.func @dynamic_start(
// CHECK: stablehlo.dynamic_update_slice
func.func @dynamic_start(%b: tensor<12xf64>, %a: tensor<12xf64>, %i: tensor<i64>) -> tensor<12xf64> {
  %m = stablehlo.slice %a [1:11] : (tensor<12xf64>) -> tensor<10xf64>
  %0 = stablehlo.dynamic_update_slice %b, %m, %i : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

// Not rewritten: 5 + 10 > 12, so dynamic_update_slice moves the start back to 2.
// CHECK-LABEL: func.func @out_of_bounds(
// CHECK: stablehlo.dynamic_update_slice
func.func @out_of_bounds(%b: tensor<12xf64>, %a: tensor<12xf64>) -> tensor<12xf64> {
  %c5 = stablehlo.constant dense<5> : tensor<i64>
  %m = stablehlo.slice %a [1:11] : (tensor<12xf64>) -> tensor<10xf64>
  %0 = stablehlo.dynamic_update_slice %b, %m, %c5 : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

// The pad goes around the whole computation.
// CHECK-LABEL: func.func @jacobi(
// CHECK: %[[U:.*]] = stablehlo.divide
// CHECK: %[[PAD:.*]] = stablehlo.pad %[[U]], %{{.*}}, low = [1], high = [1], interior = [0]
// CHECK: stablehlo.select %{{.*}}, %[[PAD]], %arg0 : tensor<12xi1>, tensor<12xf64>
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

// All of the mask: 1 <= index < 11.
// CHECK-LABEL: func.func @copy(
// CHECK-DAG: %[[LO:.*]] = stablehlo.constant dense<1> : tensor<12xi64>
// CHECK-DAG: %[[HI:.*]] = stablehlo.constant dense<11> : tensor<12xi64>
// CHECK: %[[U:.*]] = stablehlo.slice %arg1 [1:11]
// CHECK: %[[PAD:.*]] = stablehlo.pad %[[U]], %{{.*}}, low = [1], high = [1], interior = [0]
// CHECK: %[[I:.*]] = stablehlo.iota dim = 0
// CHECK: %[[GE:.*]] = stablehlo.compare GE, %[[I]], %[[LO]]
// CHECK: %[[LT:.*]] = stablehlo.compare LT, %[[I]], %[[HI]]
// CHECK: %[[MASK:.*]] = stablehlo.and %[[GE]], %[[LT]]
// CHECK: %[[NEW:.*]] = stablehlo.select %[[MASK]], %[[PAD]], %arg0
// CHECK: return %[[NEW]]
func.func @copy(%b: tensor<12xf64>, %a: tensor<12xf64>) -> tensor<12xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %m = stablehlo.slice %a [1:11] : (tensor<12xf64>) -> tensor<10xf64>
  %0 = stablehlo.dynamic_update_slice %b, %m, %c1 : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

// select is not Elementwise in StableHLO, but the slice behind it is found.
// CHECK-LABEL: func.func @select_scalar(
// CHECK: %[[U:.*]] = stablehlo.select %arg2
// CHECK: %[[PAD:.*]] = stablehlo.pad %[[U]], %{{.*}}, low = [1], high = [1], interior = [0]
// CHECK: stablehlo.select %{{.*}}, %[[PAD]], %arg0 : tensor<12xi1>, tensor<12xf64>
func.func @select_scalar(%b: tensor<12xf64>, %a: tensor<12xf64>, %p: tensor<i1>, %v: tensor<10xf64>) -> tensor<12xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %m = stablehlo.slice %a [1:11] : (tensor<12xf64>) -> tensor<10xf64>
  %u = stablehlo.select %p, %m, %v : tensor<i1>, tensor<10xf64>
  %0 = stablehlo.dynamic_update_slice %b, %u, %c1 : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

// Not rewritten: no slice.
// CHECK-LABEL: func.func @argument(
// CHECK: stablehlo.dynamic_update_slice
func.func @argument(%b: tensor<12xf64>, %u: tensor<10xf64>) -> tensor<12xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %0 = stablehlo.dynamic_update_slice %b, %u, %c1 : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

// Not rewritten: the slice has a stride.
// CHECK-LABEL: func.func @strided(
// CHECK: stablehlo.dynamic_update_slice
func.func @strided(%b: tensor<12xf64>, %a: tensor<20xf64>) -> tensor<12xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %m = stablehlo.slice %a [0:20:2] : (tensor<20xf64>) -> tensor<10xf64>
  %0 = stablehlo.dynamic_update_slice %b, %m, %c1 : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

// Not rewritten: reverse is not elementwise.
// CHECK-LABEL: func.func @through_reverse(
// CHECK: stablehlo.dynamic_update_slice
func.func @through_reverse(%b: tensor<12xf64>, %a: tensor<12xf64>) -> tensor<12xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %m = stablehlo.slice %a [1:11] : (tensor<12xf64>) -> tensor<10xf64>
  %u = stablehlo.reverse %m, dims = [0] : tensor<10xf64>
  %0 = stablehlo.dynamic_update_slice %b, %u, %c1 : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

// Each dimension is compared with its own bounds: 1 <= i < 19, 2 <= j < 23.
// CHECK-LABEL: func.func @box2d(
// CHECK-DAG: %[[LO0:.*]] = stablehlo.constant dense<1> : tensor<20x24xi64>
// CHECK-DAG: %[[HI0:.*]] = stablehlo.constant dense<19> : tensor<20x24xi64>
// CHECK-DAG: %[[LO1:.*]] = stablehlo.constant dense<2> : tensor<20x24xi64>
// CHECK-DAG: %[[HI1:.*]] = stablehlo.constant dense<23> : tensor<20x24xi64>
// CHECK: %[[PAD:.*]] = stablehlo.pad %{{.*}}, %{{.*}}, low = [1, 2], high = [1, 1], interior = [0, 0]
// CHECK: %[[I:.*]] = stablehlo.iota dim = 0
// CHECK: %[[GE0:.*]] = stablehlo.compare GE, %[[I]], %[[LO0]]
// CHECK: %[[LT0:.*]] = stablehlo.compare LT, %[[I]], %[[HI0]]
// CHECK: %[[IN0:.*]] = stablehlo.and %[[GE0]], %[[LT0]]
// CHECK: %[[J:.*]] = stablehlo.iota dim = 1
// CHECK: %[[GE1:.*]] = stablehlo.compare GE, %[[J]], %[[LO1]]
// CHECK: %[[LT1:.*]] = stablehlo.compare LT, %[[J]], %[[HI1]]
// CHECK: %[[IN1:.*]] = stablehlo.and %[[GE1]], %[[LT1]]
// CHECK: %[[MASK:.*]] = stablehlo.and %[[IN0]], %[[IN1]]
// CHECK: stablehlo.select %[[MASK]], %[[PAD]], %arg0
func.func @box2d(%b: tensor<20x24xf64>, %a: tensor<20x24xf64>) -> tensor<20x24xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %m = stablehlo.slice %a [1:19, 2:23] : (tensor<20x24xf64>) -> tensor<18x21xf64>
  %0 = stablehlo.dynamic_update_slice %b, %m, %c1, %c2 : (tensor<20x24xf64>, tensor<18x21xf64>, tensor<i64>, tensor<i64>) -> tensor<20x24xf64>
  return %0 : tensor<20x24xf64>
}

// Dimension 0 is written entirely, so only dimension 1 is padded. Writes exactly
// 75% of the array, which is still enough.
// CHECK-LABEL: func.func @one_dim(
// CHECK: %[[PAD:.*]] = stablehlo.pad %{{.*}}, %{{.*}}, low = [0, 2], high = [0, 1], interior = [0, 0]
// CHECK: stablehlo.select %{{.*}}, %[[PAD]], %arg0 : tensor<12x12xi1>, tensor<12x12xf64>
func.func @one_dim(%b: tensor<12x12xf64>, %a: tensor<12x12xf64>) -> tensor<12x12xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %m = stablehlo.slice %a [0:12, 2:11] : (tensor<12x12xf64>) -> tensor<12x9xf64>
  %0 = stablehlo.dynamic_update_slice %b, %m, %c0, %c2 : (tensor<12x12xf64>, tensor<12x9xf64>, tensor<i64>, tensor<i64>) -> tensor<12x12xf64>
  return %0 : tensor<12x12xf64>
}

// Writes 8 of 12 elements, less than 75%: rewritten only without the limit.
// CHECK-LABEL: func.func @small_write(
// CHECK: stablehlo.dynamic_update_slice
// ANY-SIZE-LABEL: func.func @small_write(
// ANY-SIZE: stablehlo.select
func.func @small_write(%b: tensor<12xf64>, %a: tensor<12xf64>) -> tensor<12xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %m = stablehlo.slice %a [1:9] : (tensor<12xf64>) -> tensor<8xf64>
  %0 = stablehlo.dynamic_update_slice %b, %m, %c1 : (tensor<12xf64>, tensor<8xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

// The compare in the update stays on the small shape.
// CHECK-LABEL: func.func @with_compare(
// CHECK: stablehlo.compare GT, {{.*}} -> tensor<10xi1>
// CHECK: %[[PAD:.*]] = stablehlo.pad %{{.*}}, %{{.*}}, low = [1], high = [1], interior = [0]
// CHECK: stablehlo.select %{{.*}}, %[[PAD]], %arg0 : tensor<12xi1>, tensor<12xf64>
func.func @with_compare(%b: tensor<12xf64>, %a: tensor<12xf64>) -> tensor<12xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %l = stablehlo.slice %a [0:10] : (tensor<12xf64>) -> tensor<10xf64>
  %r = stablehlo.slice %a [2:12] : (tensor<12xf64>) -> tensor<10xf64>
  %p = stablehlo.compare GT, %l, %r : (tensor<10xf64>, tensor<10xf64>) -> tensor<10xi1>
  %u = stablehlo.select %p, %l, %r : tensor<10xi1>, tensor<10xf64>
  %0 = stablehlo.dynamic_update_slice %b, %u, %c1 : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

// The pad value has the element type of the update.
// CHECK-LABEL: func.func @copy_f32(
// CHECK: stablehlo.pad {{.*}} : (tensor<10xf32>, tensor<f32>) -> tensor<12xf32>
// CHECK: stablehlo.select {{.*}}, %arg0 : tensor<12xi1>, tensor<12xf32>
func.func @copy_f32(%b: tensor<12xf32>, %a: tensor<12xf32>) -> tensor<12xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %m = stablehlo.slice %a [1:11] : (tensor<12xf32>) -> tensor<10xf32>
  %0 = stablehlo.dynamic_update_slice %b, %m, %c1 : (tensor<12xf32>, tensor<10xf32>, tensor<i64>) -> tensor<12xf32>
  return %0 : tensor<12xf32>
}
