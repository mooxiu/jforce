// RUN: %jforce-opt %s --jforce-optimize-communication | FileCheck %s
// RUN: %jforce-opt %s --jforce-optimize-communication=max-extra-percent=200 | FileCheck %s --check-prefix=EXTRA

// dynamic_update_slice(b, f(slices of a), start) becomes
// select(start <= index < start + size, f(a, shifted a), b): the update is
// computed on the whole shape of the array. A shifted read is slice + pad.

// b(2:n-1) = a(1:n-2) + a(2:n-1) + a(3:n): the middle read becomes a itself.
// CHECK-LABEL: func.func @jacobi(
// CHECK: %[[SL:.*]] = stablehlo.slice %arg1 [0:11]
// CHECK: %[[L:.*]] = stablehlo.pad %[[SL]], %{{.*}}, low = [1], high = [0], interior = [0]
// CHECK: %[[S1:.*]] = stablehlo.add %[[L]], %arg1 : tensor<12xf64>
// CHECK: %[[SR:.*]] = stablehlo.slice %arg1 [1:12]
// CHECK: %[[R:.*]] = stablehlo.pad %[[SR]], %{{.*}}, low = [0], high = [1], interior = [0]
// CHECK: %[[S2:.*]] = stablehlo.add %[[S1]], %[[R]] : tensor<12xf64>
// CHECK: %[[U:.*]] = stablehlo.divide %[[S2]], %{{.*}} : tensor<12xf64>
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: stablehlo.select %{{.*}}, %[[U]], %arg0 : tensor<12xi1>, tensor<12xf64>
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

// Two dimensions: a(i-1, j) reads whole rows, only shifted on dimension 0.
// CHECK-LABEL: func.func @two_dims(
// CHECK: %[[S:.*]] = stablehlo.slice %arg1 [0:11, 0:8]
// CHECK: %[[P:.*]] = stablehlo.pad %[[S]], %{{.*}}, low = [1, 0], high = [0, 0], interior = [0, 0]
// CHECK: %[[U:.*]] = stablehlo.negate %[[P]] : tensor<12x8xf64>
// CHECK: stablehlo.select %{{.*}}, %[[U]], %arg0
func.func @two_dims(%b: tensor<12x8xf64>, %a: tensor<12x8xf64>) -> tensor<12x8xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %s = stablehlo.slice %a [0:10, 1:7] : (tensor<12x8xf64>) -> tensor<10x6xf64>
  %u = stablehlo.negate %s : tensor<10x6xf64>
  %0 = stablehlo.dynamic_update_slice %b, %u, %c1, %c1 : (tensor<12x8xf64>, tensor<10x6xf64>, tensor<i64>, tensor<i64>) -> tensor<12x8xf64>
  return %0 : tensor<12x8xf64>
}

// All of the mask, each dimension with its own bounds: 1 <= i < 19, 2 <= j < 23.
// The read is not shifted, so it becomes a itself.
// CHECK-LABEL: func.func @mask(
// CHECK-DAG: %[[LO0:.*]] = stablehlo.constant dense<1> : tensor<20x24xi64>
// CHECK-DAG: %[[HI0:.*]] = stablehlo.constant dense<19> : tensor<20x24xi64>
// CHECK-DAG: %[[LO1:.*]] = stablehlo.constant dense<2> : tensor<20x24xi64>
// CHECK-DAG: %[[HI1:.*]] = stablehlo.constant dense<23> : tensor<20x24xi64>
// CHECK: %[[I:.*]] = stablehlo.iota dim = 0
// CHECK: %[[GE0:.*]] = stablehlo.compare GE, %[[I]], %[[LO0]]
// CHECK: %[[LT0:.*]] = stablehlo.compare LT, %[[I]], %[[HI0]]
// CHECK: %[[M0:.*]] = stablehlo.and %[[GE0]], %[[LT0]]
// CHECK: %[[J:.*]] = stablehlo.iota dim = 1
// CHECK: %[[GE1:.*]] = stablehlo.compare GE, %[[J]], %[[LO1]]
// CHECK: %[[M1:.*]] = stablehlo.and %[[M0]], %[[GE1]]
// CHECK: %[[LT1:.*]] = stablehlo.compare LT, %[[J]], %[[HI1]]
// CHECK: %[[MASK:.*]] = stablehlo.and %[[M1]], %[[LT1]]
// CHECK: stablehlo.select %[[MASK]], %arg1, %arg0
func.func @mask(%b: tensor<20x24xf64>, %a: tensor<20x24xf64>) -> tensor<20x24xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %s = stablehlo.slice %a [1:19, 2:23] : (tensor<20x24xf64>) -> tensor<18x21xf64>
  %0 = stablehlo.dynamic_update_slice %b, %s, %c1, %c2 : (tensor<20x24xf64>, tensor<18x21xf64>, tensor<i64>, tensor<i64>) -> tensor<20x24xf64>
  return %0 : tensor<20x24xf64>
}

// The padding value has the element type of the array.
// CHECK-LABEL: func.func @shift_f32(
// CHECK: %[[P:.*]] = stablehlo.pad {{.*}} low = [1], high = [0], interior = [0] : (tensor<11xf32>, tensor<f32>) -> tensor<12xf32>
// CHECK: stablehlo.select %{{.*}}, %[[P]], %arg0 : tensor<12xi1>, tensor<12xf32>
func.func @shift_f32(%b: tensor<12xf32>, %a: tensor<12xf32>) -> tensor<12xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %s = stablehlo.slice %a [0:10] : (tensor<12xf32>) -> tensor<10xf32>
  %0 = stablehlo.dynamic_update_slice %b, %s, %c1 : (tensor<12xf32>, tensor<10xf32>, tensor<i64>) -> tensor<12xf32>
  return %0 : tensor<12xf32>
}

// A compare and the select on it are widened too. The result of the compare
// keeps its own element type.
// CHECK-LABEL: func.func @with_compare(
// CHECK: %[[P:.*]] = stablehlo.compare GT, %[[L:.*]], %[[R:.*]] : (tensor<12xf64>, tensor<12xf64>) -> tensor<12xi1>
// CHECK: %[[U:.*]] = stablehlo.select %[[P]], %[[L]], %[[R]] : tensor<12xi1>, tensor<12xf64>
// CHECK: stablehlo.select %{{.*}}, %[[U]], %arg0
func.func @with_compare(%b: tensor<12xf64>, %a: tensor<12xf64>) -> tensor<12xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %l = stablehlo.slice %a [0:10] : (tensor<12xf64>) -> tensor<10xf64>
  %r = stablehlo.slice %a [2:12] : (tensor<12xf64>) -> tensor<10xf64>
  %p = stablehlo.compare GT, %l, %r : (tensor<10xf64>, tensor<10xf64>) -> tensor<10xi1>
  %u = stablehlo.select %p, %l, %r : tensor<10xi1>, tensor<10xf64>
  %0 = stablehlo.dynamic_update_slice %b, %u, %c1 : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

// The scalar predicate of a select has no dimension to widen.
// CHECK-LABEL: func.func @scalar_predicate(
// CHECK: %[[U:.*]] = stablehlo.select %arg2, %{{.*}}, %arg1 : tensor<i1>, tensor<12xf64>
// CHECK: stablehlo.select %{{.*}}, %[[U]], %arg0
func.func @scalar_predicate(%b: tensor<12xf64>, %a: tensor<12xf64>, %p: tensor<i1>) -> tensor<12xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %l = stablehlo.slice %a [0:10] : (tensor<12xf64>) -> tensor<10xf64>
  %m = stablehlo.slice %a [1:11] : (tensor<12xf64>) -> tensor<10xf64>
  %u = stablehlo.select %p, %l, %m : tensor<i1>, tensor<10xf64>
  %0 = stablehlo.dynamic_update_slice %b, %u, %c1 : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

// b(i) = i on the narrow range: the wide iota starts one entry earlier.
// CHECK-LABEL: func.func @iota(
// CHECK: %[[I:.*]] = stablehlo.iota dim = 0 : tensor<12xi64>
// CHECK: %[[U:.*]] = stablehlo.subtract %[[I]], %{{.*}} : tensor<12xi64>
// CHECK: stablehlo.select %{{.*}}, %[[U]], %arg0
func.func @iota(%b: tensor<12xi64>) -> tensor<12xi64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %u = stablehlo.iota dim = 0 : tensor<10xi64>
  %0 = stablehlo.dynamic_update_slice %b, %u, %c1 : (tensor<12xi64>, tensor<10xi64>, tensor<i64>) -> tensor<12xi64>
  return %0 : tensor<12xi64>
}

// The update cannot be widened (an argument): only the write is aligned.
// CHECK-LABEL: func.func @pad_only(
// CHECK: %[[P:.*]] = stablehlo.pad %arg1, %{{.*}}, low = [1], high = [1], interior = [0]
// CHECK: stablehlo.select %{{.*}}, %[[P]], %arg0
func.func @pad_only(%b: tensor<12xf64>, %u: tensor<10xf64>) -> tensor<12xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %0 = stablehlo.dynamic_update_slice %b, %u, %c1 : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

// a(i-1) can be widened but %v cannot: what was built for a(i-1) is undone, and
// only the write is aligned.
// CHECK-LABEL: func.func @half_widened(
// CHECK: %[[S:.*]] = stablehlo.slice %arg1 [0:10]
// CHECK-NOT: stablehlo.slice
// CHECK: %[[U:.*]] = stablehlo.add %[[S]], %arg2 : tensor<10xf64>
// CHECK: %[[P:.*]] = stablehlo.pad %[[U]], %{{.*}}, low = [1], high = [1], interior = [0]
// CHECK-NOT: stablehlo.pad
// CHECK: stablehlo.select %{{.*}}, %[[P]], %arg0
func.func @half_widened(%b: tensor<12xf64>, %a: tensor<12xf64>, %v: tensor<10xf64>) -> tensor<12xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %s = stablehlo.slice %a [0:10] : (tensor<12xf64>) -> tensor<10xf64>
  %u = stablehlo.add %s, %v : tensor<10xf64>
  %0 = stablehlo.dynamic_update_slice %b, %u, %c1 : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

// The same for a slice with a stride: its entries are 2 apart in a.
// CHECK-LABEL: func.func @strided(
// CHECK: %[[S:.*]] = stablehlo.slice %arg1 [0:20:2]
// CHECK: %[[P:.*]] = stablehlo.pad %[[S]], %{{.*}}, low = [1], high = [1], interior = [0]
// CHECK: stablehlo.select %{{.*}}, %[[P]], %arg0
func.func @strided(%b: tensor<12xf64>, %a: tensor<20xf64>) -> tensor<12xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %s = stablehlo.slice %a [0:20:2] : (tensor<20xf64>) -> tensor<10xf64>
  %0 = stablehlo.dynamic_update_slice %b, %s, %c1 : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

// Writes 4 of 12 entries, so the wide update computes 200% more: rewritten only
// if the option allows that much.
// CHECK-LABEL: func.func @small_update(
// CHECK: stablehlo.dynamic_update_slice
// EXTRA-LABEL: func.func @small_update(
// EXTRA-NOT: stablehlo.dynamic_update_slice
// EXTRA: stablehlo.select
func.func @small_update(%b: tensor<12xf64>, %a: tensor<12xf64>) -> tensor<12xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %s = stablehlo.slice %a [2:6] : (tensor<12xf64>) -> tensor<4xf64>
  %0 = stablehlo.dynamic_update_slice %b, %s, %c1 : (tensor<12xf64>, tensor<4xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

// Not rewritten: the start is not a constant.
// CHECK-LABEL: func.func @dynamic_start(
// CHECK: stablehlo.dynamic_update_slice
func.func @dynamic_start(%b: tensor<12xf64>, %a: tensor<12xf64>, %i: tensor<i64>) -> tensor<12xf64> {
  %s = stablehlo.slice %a [1:11] : (tensor<12xf64>) -> tensor<10xf64>
  %0 = stablehlo.dynamic_update_slice %b, %s, %i : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}

// Not rewritten: 5 + 10 > 12, so dynamic_update_slice moves the start back to 2.
// CHECK-LABEL: func.func @out_of_bounds(
// CHECK: stablehlo.dynamic_update_slice
func.func @out_of_bounds(%b: tensor<12xf64>, %a: tensor<12xf64>) -> tensor<12xf64> {
  %c5 = stablehlo.constant dense<5> : tensor<i64>
  %s = stablehlo.slice %a [1:11] : (tensor<12xf64>) -> tensor<10xf64>
  %0 = stablehlo.dynamic_update_slice %b, %s, %c5 : (tensor<12xf64>, tensor<10xf64>, tensor<i64>) -> tensor<12xf64>
  return %0 : tensor<12xf64>
}
