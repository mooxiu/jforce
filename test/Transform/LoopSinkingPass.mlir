// RUN: %jforce-opt %s --jforce-loop-sink | FileCheck %s

// The ops before the only inner loop are used only inside it (%0 through %1):
// all of them move into the inner loop, in the same order.
// CHECK-LABEL: func.func @sink_into_only_inner_loop
// CHECK:      affine.for %[[I:.*]] = 0 to 4 {
// CHECK-NEXT:   affine.for %[[J:.*]] = 0 to 5 {
// CHECK-NEXT:     %[[A:.*]] = arith.index_cast %[[I]] : index to i32
// CHECK-NEXT:     %[[B:.*]] = arith.addi %[[A]], %{{.*}} : i32
// CHECK-NEXT:     %[[C:.*]] = arith.index_cast %[[B]] : i32 to index
// CHECK-NEXT:     memref.store %{{.*}}, %{{.*}}[%[[C]], %[[J]]]
func.func @sink_into_only_inner_loop(%m: memref<5x5xf64>, %v: f64) {
  %c1 = arith.constant 1 : i32
  affine.for %i = 0 to 4 {
    %0 = arith.index_cast %i : index to i32
    %1 = arith.addi %0, %c1 : i32
    %2 = arith.index_cast %1 : i32 to index
    affine.for %j = 0 to 5 {
      memref.store %v, %m[%2, %j] : memref<5x5xf64>
    }
  }
  return
}

// doitgen: %2 is used by both sibling p loops. Moving it into the first one
// would leave the second one with a use that it does not dominate, so nothing
// moves.
// CHECK-LABEL: func.func @shared_by_sibling_loops
// CHECK:      affine.for %[[Q:.*]] = 0 to 4 {
// CHECK-NEXT:   %[[A:.*]] = arith.index_cast %[[Q]] : index to i32
// CHECK-NEXT:   %[[B:.*]] = arith.addi %[[A]], %{{.*}} : i32
// CHECK-NEXT:   %[[C:.*]] = arith.index_cast %[[B]] : i32 to index
// CHECK-NEXT:   affine.for %[[P1:.*]] = 0 to 5 {
// CHECK-NEXT:     memref.store %{{.*}}, %{{.*}}[%[[C]], %[[P1]]]
// CHECK-NEXT:   }
// CHECK-NEXT:   affine.for %[[P2:.*]] = 0 to 5 {
// CHECK-NEXT:     %[[X:.*]] = memref.load %{{.*}}[%[[C]], %[[P2]]]
// CHECK-NEXT:     memref.store %[[X]], %{{.*}}[%[[C]], %[[P2]]]
func.func @shared_by_sibling_loops(%a: memref<5x5xf64>, %b: memref<5x5xf64>,
                                   %v: f64) {
  %c1 = arith.constant 1 : i32
  affine.for %q = 0 to 4 {
    %0 = arith.index_cast %q : index to i32
    %1 = arith.addi %0, %c1 : i32
    %2 = arith.index_cast %1 : i32 to index
    affine.for %p = 0 to 5 {
      memref.store %v, %a[%2, %p] : memref<5x5xf64>
    }
    affine.for %p = 0 to 5 {
      %x = memref.load %a[%2, %p] : memref<5x5xf64>
      memref.store %x, %b[%2, %p] : memref<5x5xf64>
    }
  }
  return
}

// %2 is also used after the inner loop, by an op that is not a loop: nothing
// moves.
// CHECK-LABEL: func.func @used_after_inner_loop
// CHECK:      affine.for %[[I:.*]] = 0 to 4 {
// CHECK-NEXT:   %[[A:.*]] = arith.index_cast %[[I]] : index to i32
// CHECK-NEXT:   %[[B:.*]] = arith.addi %[[A]], %{{.*}} : i32
// CHECK-NEXT:   %[[C:.*]] = arith.index_cast %[[B]] : i32 to index
// CHECK-NEXT:   affine.for %[[J:.*]] = 0 to 5 {
// CHECK-NEXT:     memref.store %{{.*}}, %{{.*}}[%[[C]], %[[J]]]
// CHECK-NEXT:   }
// CHECK-NEXT:   memref.store %{{.*}}, %{{.*}}[%[[C]], %[[C]]]
func.func @used_after_inner_loop(%m: memref<5x5xf64>, %v: f64) {
  %c1 = arith.constant 1 : i32
  affine.for %i = 0 to 4 {
    %0 = arith.index_cast %i : index to i32
    %1 = arith.addi %0, %c1 : i32
    %2 = arith.index_cast %1 : i32 to index
    affine.for %j = 0 to 5 {
      memref.store %v, %m[%2, %j] : memref<5x5xf64>
    }
    memref.store %v, %m[%2, %2] : memref<5x5xf64>
  }
  return
}

// A load before the inner loop reads memory: nothing moves (unchanged
// behavior).
// CHECK-LABEL: func.func @memory_op_before_inner_loop
// CHECK:      affine.for %[[I:.*]] = 0 to 4 {
// CHECK-NEXT:   %[[X:.*]] = memref.load %{{.*}}[%[[I]]]
// CHECK-NEXT:   affine.for %[[J:.*]] = 0 to 5 {
// CHECK-NEXT:     memref.store %[[X]], %{{.*}}[%[[I]], %[[J]]]
func.func @memory_op_before_inner_loop(%m: memref<5x5xf64>, %s: memref<5xf64>) {
  affine.for %i = 0 to 4 {
    %x = memref.load %s[%i] : memref<5xf64>
    affine.for %j = 0 to 5 {
      memref.store %x, %m[%i, %j] : memref<5x5xf64>
    }
  }
  return
}
