// RUN: %jforce-opt %s --enzyme-affinecfg | FileCheck %s

// Ported from EnzymeAD/Enzyme-JAX#3381 (rows, guarded, guarded_shift), plus
// doitgen and rows_shift. The checks only look at which loops become parallel,
// not at how nested parallel loops are merged afterwards.

// A loop whose body holds a parallel loop: the nested affine.parallel only
// structures its accesses, which are checked like any other.
// CHECK-LABEL: func.func @rows(
// CHECK-NOT:     affine.for
// CHECK:         affine.parallel
// CHECK-NOT:     affine.for
// CHECK:         return
func.func @rows(%x: memref<?xf64>, %y: memref<?xf64>, %n: index) {
  affine.for %r = 0 to %n {
    affine.parallel (%c) = (0) to (16) {
      %a = affine.load %x[%r * 16 + %c] : memref<?xf64>
      %b = arith.mulf %a, %a : f64
      affine.store %b, %y[%r * 16 + %c] : memref<?xf64>
    }
  }
  return
}

// PolyBench doitgen: each q touches only its own slices of %sum and %a, so q
// is parallel although %a is read and then overwritten in one iteration.
// CHECK-LABEL: func.func @doitgen(
// CHECK-NOT:     affine.for
// CHECK:         affine.parallel
// CHECK-NOT:     affine.for
// CHECK:         return
func.func @doitgen(%sum: memref<4x5x6xf64>, %a: memref<4x5x6xf64>, %c4: memref<6x6xf64>) {
  affine.parallel (%r) = (0) to (4) {
    affine.for %q = 0 to 5 {
      affine.parallel (%p) = (0) to (6) {
        %0 = affine.parallel (%s) = (0) to (6) reduce ("addf") -> (f64) {
          %1 = affine.load %a[%r, %q, %s] : memref<4x5x6xf64>
          %2 = affine.load %c4[%s, %p] : memref<6x6xf64>
          %3 = arith.mulf %1, %2 : f64
          affine.yield %3 : f64
        }
        affine.store %0, %sum[%r, %q, %p] : memref<4x5x6xf64>
      }
      affine.parallel (%p) = (0) to (6) {
        %0 = affine.load %sum[%r, %q, %p] : memref<4x5x6xf64>
        affine.store %0, %a[%r, %q, %p] : memref<4x5x6xf64>
      }
    }
  }
  return
}

// Each row reads the row before it: the outer loop must stay serial.
// CHECK-LABEL: func.func @rows_shift(
// CHECK-NOT:     affine.parallel
// CHECK:         affine.for
// CHECK:           affine.parallel
// CHECK:         return
func.func @rows_shift(%y: memref<8x16xf64>) {
  affine.for %r = 1 to 8 {
    affine.parallel (%c) = (0) to (16) {
      %a = affine.load %y[%r - 1, %c] : memref<8x16xf64>
      affine.store %a, %y[%r, %c] : memref<8x16xf64>
    }
  }
  return
}

// A store under an scf.if: analyzed as if it always ran.
// CHECK-LABEL: func.func @guarded(
// CHECK-NOT:     affine.for
// CHECK:         affine.parallel
// CHECK:           scf.if
// CHECK:         return
func.func @guarded(%x: memref<?xf64>, %y: memref<?xf64>, %n: index, %go: i1) {
  affine.for %i = 0 to %n {
    scf.if %go {
      %a = affine.load %x[%i] : memref<?xf64>
      affine.store %a, %y[%i] : memref<?xf64>
    }
  }
  return
}

// Under the scf.if, each iteration reads what the one before wrote: not
// parallel.
// CHECK-LABEL: func.func @guarded_shift(
// CHECK-NOT:     affine.parallel
// CHECK:         affine.for
// CHECK-NOT:     affine.parallel
// CHECK:         return
func.func @guarded_shift(%y: memref<?xf64>, %n: index, %go: i1) {
  affine.for %i = 0 to %n {
    scf.if %go {
      %a = affine.load %y[%i] : memref<?xf64>
      affine.store %a, %y[%i + 1] : memref<?xf64>
    }
  }
  return
}
