// RUN: %jforce-opt %s --pass-pipeline='builtin.module(func.func(enzyme-fold-scf-if))' | FileCheck %s

// The pass turns scf.if into arith.select. It first moves the stores of both
// blocks behind the if, and then runs both blocks unconditionally.

// if (c) then; r = x; else; s = x; end if
// The block that does not store to a variable yields its old value.
// CHECK-LABEL: func.func @different_variables(
// CHECK-SAME:    %[[C:.*]]: i1, %[[X:.*]]: f64, %[[R:.*]]: memref<f64>, %[[S:.*]]: memref<f64>)
// CHECK-DAG:     %[[OLDS:.*]] = memref.load %[[S]][]
// CHECK-DAG:     %[[OLDR:.*]] = memref.load %[[R]][]
// CHECK-DAG:     %[[NEWR:.*]] = arith.select %[[C]], %[[X]], %[[OLDR]]
// CHECK-DAG:     %[[NEWS:.*]] = arith.select %[[C]], %[[OLDS]], %[[X]]
// CHECK-DAG:     memref.store %[[NEWR]], %[[R]][]
// CHECK-DAG:     memref.store %[[NEWS]], %[[S]][]
// CHECK:         return
func.func @different_variables(%c: i1, %x: f64, %r: memref<f64>, %s: memref<f64>) {
  scf.if %c {
    memref.store %x, %r[] : memref<f64>
  } else {
    memref.store %x, %s[] : memref<f64>
  }
  return
}

// The store in the loop must stay under the condition.
// CHECK-LABEL: func.func @loop(
// CHECK:         scf.if
// CHECK-NEXT:      scf.for
// CHECK-NEXT:        memref.store
func.func @loop(%c: i1, %x: f64, %a: memref<3xf64>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  scf.if %c {
    scf.for %k = %c0 to %c3 step %c1 {
      memref.store %x, %a[%k] : memref<3xf64>
    }
  }
  return
}

// if (c) then; a(i) = x; else; a(j) = x; end if
// CHECK-LABEL: func.func @different_indices(
// CHECK-SAME:    %[[C:.*]]: i1, %{{.*}}: f64, %[[A:.*]]: memref<7xf64>, %[[I:.*]]: index, %[[J:.*]]: index)
// CHECK:         scf.if %[[C]]
// CHECK-NEXT:      memref.store %{{.*}}, %[[A]][%[[I]]]
// CHECK-NEXT:    } else {
// CHECK-NEXT:      memref.store %{{.*}}, %[[A]][%[[J]]]
func.func @different_indices(%c: i1, %x: f64, %a: memref<7xf64>, %i: index, %j: index) {
  scf.if %c {
    memref.store %x, %a[%i] : memref<7xf64>
  } else {
    memref.store %x, %a[%j] : memref<7xf64>
  }
  return
}

// r is read after the store, so the store cannot move behind the if.
// CHECK-LABEL: func.func @read_after_store(
// CHECK:         scf.if
// CHECK-NEXT:      memref.store
// CHECK-NEXT:      memref.load
func.func @read_after_store(%c: i1, %x: f64, %r: memref<f64>, %s: memref<f64>) {
  scf.if %c {
    memref.store %x, %r[] : memref<f64>
    %0 = memref.load %r[] : memref<f64>
    memref.store %0, %s[] : memref<f64>
  }
  return
}
