// RUN: %jforce-opt %s --split-input-file --jforce-descriptor-args | FileCheck %s

// a(0:5,-1:3) is allocatable: the lower bounds come from the descriptor.
// CHECK-LABEL: func.func @allocatable(
// CHECK-SAME:    %[[A:.*]]: !fir.ref<!fir.array<6x5xf64>>, %{{.*}}: i64, %{{.*}}: i64) -> index
// CHECK:         %[[SHAPE:.*]] = fir.shape_shift %c0{{.*}}, %c6{{.*}}, %c-1{{.*}}, %c5{{.*}} :
// CHECK:         %[[VAR:.*]]:2 = hlfir.declare %[[A]](%[[SHAPE]]) {uniq_name = "_QMmEa"}
// CHECK:         hlfir.designate %[[VAR]]#0 (%{{.*}}, %{{.*}})  : (!fir.box<!fir.array<6x5xf64>>, i64, i64) -> !fir.ref<f64>
// CHECK:         arith.addi %c-1{{.*}}, %c5{{.*}} : index
func.func @allocatable(%a: !fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf64>>>> {jit.array_bounds = array<i64: 0, 6, -1, 5>}, %i: i64, %j: i64) -> index {
  %c1 = arith.constant 1 : index
  %cst = arith.constant 1.0 : f64
  %0:2 = hlfir.declare %a {fortran_attrs = #fir.var_attrs<allocatable>, uniq_name = "_QMmEa"} : (!fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf64>>>>) -> (!fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf64>>>>, !fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf64>>>>)
  %1 = fir.load %0#0 : !fir.ref<!fir.box<!fir.heap<!fir.array<?x?xf64>>>>
  %2 = hlfir.designate %1 (%i, %j) : (!fir.box<!fir.heap<!fir.array<?x?xf64>>>, i64, i64) -> !fir.ref<f64>
  hlfir.assign %cst to %2 : f64, !fir.ref<f64>
  %3:3 = fir.box_dims %1, %c1 : (!fir.box<!fir.heap<!fir.array<?x?xf64>>>, index) -> (index, index, index)
  %4 = arith.addi %3#0, %3#1 : index
  return %4 : index
}

// -----

// x(:,2:) is assumed-shape: the lower bounds come from the declaration, not
// from the descriptor.
// CHECK-LABEL: func.func @assumed_shape(
// CHECK-SAME:    %[[X:.*]]: !fir.ref<!fir.array<5x4xf64>>,
// CHECK:         %[[SHAPE:.*]] = fir.shape_shift %c1{{.*}}, %c5{{.*}}, %c2{{.*}}, %c4{{.*}} :
// CHECK:         %[[VAR:.*]]:2 = hlfir.declare %[[X]](%[[SHAPE]])
// CHECK:         hlfir.designate %[[VAR]]#0
func.func @assumed_shape(%x: !fir.box<!fir.array<?x?xf64>> {jit.array_bounds = array<i64: 7, 5, 7, 4>}, %i: i64) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %cst = arith.constant 1.0 : f64
  %0 = fir.shift %c1, %c2 : (index, index) -> !fir.shift<2>
  %1:2 = hlfir.declare %x(%0) {uniq_name = "_QFFsubEx"} : (!fir.box<!fir.array<?x?xf64>>, !fir.shift<2>) -> (!fir.box<!fir.array<?x?xf64>>, !fir.box<!fir.array<?x?xf64>>)
  %2 = hlfir.designate %1#0 (%i, %c2) : (!fir.box<!fir.array<?x?xf64>>, i64, index) -> !fir.ref<f64>
  hlfir.assign %cst to %2 : f64, !fir.ref<f64>
  return
}
