// RUN: split-file %s %t
// RUN: %jforce-opt %t/gemm.mlir --jforce-shape-infer | FileCheck %s --check-prefix=GEMM
// RUN: %jforce-opt %t/lower-bound.mlir --jforce-shape-infer | FileCheck %s --check-prefix=LOWER-BOUND
// RUN: %jforce-opt %t/transpose.mlir --jforce-shape-infer | FileCheck %s --check-prefix=TRANSPOSE
// RUN: %jforce-opt %t/still-dynamic.mlir --jforce-shape-infer --verify-diagnostics

//--- gemm.mlir
// GEMM-LABEL: func.func @kernel
module {
  func.func @kernel(%arg0: !fir.ref<!fir.array<?x?xf64>>, %arg1: !fir.ref<!fir.array<?x?xf64>>, %arg2: !fir.ref<!fir.array<?x?xf64>>, %arg3: !fir.ref<f64> {jit.literal_val = 4619567317775286272 : i64}, %arg4: !fir.ref<i32> {jit.literal_val = 3 : i64, jit.shape_arg}, %arg5: !fir.ref<i32> {jit.literal_val = 3 : i64, jit.shape_arg}, %arg6: !fir.ref<i32> {jit.literal_val = 3 : i64, jit.shape_arg}, %arg7: !fir.ref<i32> {jit.literal_val = 3 : i64, jit.shape_arg}, %arg8: !fir.ref<i32> {jit.literal_val = 3 : i64, jit.shape_arg}, %arg9: !fir.ref<i32> {jit.literal_val = 3 : i64, jit.shape_arg}) {
    %c3 = arith.constant 3 : index
    %0 = fir.shape %c3, %c3 : (index, index) -> !fir.shape<2>

// GEMM: (!fir.ref<!fir.array<3x3xf64>>, !fir.shape<2>) -> (!fir.ref<!fir.array<3x3xf64>>, !fir.ref<!fir.array<3x3xf64>>)
// GEMM-NEXT: (!fir.ref<!fir.array<3x3xf64>>, !fir.shape<2>) -> (!fir.ref<!fir.array<3x3xf64>>, !fir.ref<!fir.array<3x3xf64>>)
// GEMM-NEXT: (!fir.ref<!fir.array<3x3xf64>>, !fir.shape<2>) -> (!fir.ref<!fir.array<3x3xf64>>, !fir.ref<!fir.array<3x3xf64>>)

    %1:2 = hlfir.declare %arg0(%0) {uniq_name = "_QFFrun_benchmarkEz"} : (!fir.ref<!fir.array<?x?xf64>>, !fir.shape<2>) -> (!fir.box<!fir.array<?x?xf64>>, !fir.ref<!fir.array<?x?xf64>>)
    %2:2 = hlfir.declare %arg1(%0) {uniq_name = "_QFFrun_benchmarkEx"} : (!fir.ref<!fir.array<?x?xf64>>, !fir.shape<2>) -> (!fir.box<!fir.array<?x?xf64>>, !fir.ref<!fir.array<?x?xf64>>)
    %3:2 = hlfir.declare %arg2(%0) {uniq_name = "_QFFrun_benchmarkEy"} : (!fir.ref<!fir.array<?x?xf64>>, !fir.shape<2>) -> (!fir.box<!fir.array<?x?xf64>>, !fir.ref<!fir.array<?x?xf64>>)
    %4:2 = hlfir.declare %arg3 {uniq_name = "_QFFrun_benchmarkEa"} : (!fir.ref<f64>) -> (!fir.ref<f64>, !fir.ref<f64>)
    omp.teams {
      omp.workdistribute {

// GEMM: (!fir.ref<!fir.array<3x3xf64>>, !fir.ref<!fir.array<3x3xf64>>) -> !hlfir.expr<3x3xf64>
        %5 = hlfir.matmul %2#0 %3#0 {fastmath = #arith.fastmath<contract>} : (!fir.box<!fir.array<?x?xf64>>, !fir.box<!fir.array<?x?xf64>>) -> !hlfir.expr<?x?xf64>
        %6 = fir.load %4#0 : !fir.ref<f64>

// GEMM: hlfir.shape_of
// GEMM-SAME: (!hlfir.expr<3x3xf64>) -> !fir.shape<2>
        %7 = hlfir.shape_of %5 : (!hlfir.expr<?x?xf64>) -> !fir.shape<2>
        %8 = hlfir.elemental %7 unordered : (!fir.shape<2>) -> !hlfir.expr<?x?xf64> {
        ^bb0(%arg10: index, %arg11: index):
          %9 = hlfir.apply %5, %arg10, %arg11 : (!hlfir.expr<?x?xf64>, index, index) -> f64
          %10 = arith.addf %9, %6 fastmath<contract> : f64
          hlfir.yield_element %10 : f64
        }
        hlfir.assign %8 to %1#0 : !hlfir.expr<?x?xf64>, !fir.box<!fir.array<?x?xf64>>
        hlfir.destroy %8 : !hlfir.expr<?x?xf64>
        hlfir.destroy %5 : !hlfir.expr<?x?xf64>
        omp.terminator
      }
      omp.terminator
    }
    omp.terminator
  }
}

//--- lower-bound.mlir
// real(8) :: a(-1:n+2): the first result of the declare carries the lower bound
// and has to stay a box.
// LOWER-BOUND-LABEL: func.func @kernel
// LOWER-BOUND: hlfir.declare
// LOWER-BOUND-SAME: (!fir.ref<!fir.array<12xf64>>, !fir.shapeshift<1>) -> (!fir.box<!fir.array<12xf64>>, !fir.ref<!fir.array<12xf64>>)
func.func @kernel(%arg0: !fir.ref<!fir.array<?xf64>>) {
  %cm1 = arith.constant -1 : index
  %c12 = arith.constant 12 : index
  %0 = fir.shape_shift %cm1, %c12 : (index, index) -> !fir.shapeshift<1>
  %1:2 = hlfir.declare %arg0(%0) {uniq_name = "_QFEa"} : (!fir.ref<!fir.array<?xf64>>, !fir.shapeshift<1>) -> (!fir.box<!fir.array<?xf64>>, !fir.ref<!fir.array<?xf64>>)
  return
}

//--- transpose.mlir
// transpose(b) with b(2,3): the result is 3x2, and the ops that ask for its
// shape get static types too.
// TRANSPOSE-LABEL: func.func @kernel
// TRANSPOSE: hlfir.transpose
// TRANSPOSE-SAME: (!fir.ref<!fir.array<2x3xf64>>) -> !hlfir.expr<3x2xf64>
// TRANSPOSE: hlfir.elemental
// TRANSPOSE-SAME: -> !hlfir.expr<3x2xf64>
func.func @kernel(%arg0: !fir.ref<!fir.array<?x?xf64>>) {
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %0 = fir.shape %c2, %c3 : (index, index) -> !fir.shape<2>
  %1:2 = hlfir.declare %arg0(%0) {uniq_name = "_QFEb"} : (!fir.ref<!fir.array<?x?xf64>>, !fir.shape<2>) -> (!fir.box<!fir.array<?x?xf64>>, !fir.ref<!fir.array<?x?xf64>>)
  %2 = hlfir.transpose %1#0 : (!fir.box<!fir.array<?x?xf64>>) -> !hlfir.expr<?x?xf64>
  %3 = hlfir.shape_of %2 : (!hlfir.expr<?x?xf64>) -> !fir.shape<2>
  %4 = hlfir.elemental %3 unordered : (!fir.shape<2>) -> !hlfir.expr<?x?xf64> {
  ^bb0(%i: index, %j: index):
    %5 = hlfir.apply %2, %i, %j : (!hlfir.expr<?x?xf64>, index, index) -> f64
    %6 = arith.addf %5, %5 : f64
    hlfir.yield_element %6 : f64
  }
  return
}

//--- still-dynamic.mlir
// The pass does not know maxval(b, dim=1): it reports the op instead of leaving
// the dynamic shape to a later pass.
func.func @kernel(%arg0: !fir.ref<!fir.array<?x?xf64>>) {
  %c1 = arith.constant 1 : i32
  %c3 = arith.constant 3 : index
  %0 = fir.shape %c3, %c3 : (index, index) -> !fir.shape<2>
  %1:2 = hlfir.declare %arg0(%0) {uniq_name = "_QFEb"} : (!fir.ref<!fir.array<?x?xf64>>, !fir.shape<2>) -> (!fir.box<!fir.array<?x?xf64>>, !fir.ref<!fir.array<?x?xf64>>)
  // expected-error @+1 {{shape is still dynamic after shape inference}}
  %2 = hlfir.maxval %1#0 dim %c1 : (!fir.box<!fir.array<?x?xf64>>, i32) -> !hlfir.expr<?xf64>
  return
}
