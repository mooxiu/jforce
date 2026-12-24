// RUN: %jforce-opt %s --split-input-file --jforce-privatize-scalars | FileCheck %s

// Every iteration writes %0 before it reads it.
// CHECK-LABEL: func.func @written_first(
// CHECK:         scf.parallel
// CHECK-NEXT:      %[[COPY:.*]] = fir.alloca i32
// CHECK:           fir.do_loop
// CHECK:             fir.store %{{.*}} to %[[COPY]] : !fir.ref<i32>
// CHECK:             fir.load %[[COPY]] : !fir.ref<i32>
func.func @written_first(%a: !fir.ref<i32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c6 = arith.constant 6 : index
  %0 = fir.alloca i32
  %1 = fir.declare %0 {uniq_name = "_QFEi"} : (!fir.ref<i32>) -> !fir.ref<i32>
  scf.parallel (%j) = (%c0) to (%c6) step (%c1) {
    fir.do_loop %i = %c1 to %c6 step %c1 {
      %2 = fir.convert %i : (index) -> i32
      fir.store %2 to %1 : !fir.ref<i32>
      %3 = fir.load %1 : !fir.ref<i32>
      fir.store %3 to %a : !fir.ref<i32>
    }
  }
  return
}

// -----

// The first read sees the value from before the loop, so %0 stays shared.
// CHECK-LABEL: func.func @read_first(
// CHECK:         %[[VAR:.*]] = fir.alloca i32
// CHECK:         scf.parallel
// CHECK-NOT:       fir.alloca
// CHECK:           fir.load %[[VAR]] : !fir.ref<i32>
func.func @read_first() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c6 = arith.constant 6 : index
  %c5_i32 = arith.constant 5 : i32
  %0 = fir.alloca i32
  fir.store %c5_i32 to %0 : !fir.ref<i32>
  scf.parallel (%j) = (%c0) to (%c6) step (%c1) {
    %1 = fir.load %0 : !fir.ref<i32>
    %2 = arith.addi %1, %c5_i32 : i32
    fir.store %2 to %0 : !fir.ref<i32>
  }
  return
}
