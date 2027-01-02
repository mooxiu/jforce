// RUN: env MALLOC_PERTURB_=85 %jforce-opt %s --jforce-translatev2 | FileCheck %s

// TranslatePass records what every declare refers to in a DenseMap. The map
// reallocates while the declares below are translated, and the entry of the
// previous declare must be copied out before that happens. MALLOC_PERTURB_
// makes glibc overwrite freed memory, so a stale read does not go unnoticed.

// CHECK-LABEL: func.func @main(
// CHECK:         %[[SUM:.*]] = stablehlo.add %arg0, %arg0
// CHECK:         return %[[SUM]]
func.func @kernel(%arg0: !fir.ref<f64>) {
  %d0 = fir.declare %arg0 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d1 = fir.declare %d0 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d2 = fir.declare %d1 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d3 = fir.declare %d2 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d4 = fir.declare %d3 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d5 = fir.declare %d4 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d6 = fir.declare %d5 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d7 = fir.declare %d6 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d8 = fir.declare %d7 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d9 = fir.declare %d8 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d10 = fir.declare %d9 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d11 = fir.declare %d10 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d12 = fir.declare %d11 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d13 = fir.declare %d12 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d14 = fir.declare %d13 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d15 = fir.declare %d14 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d16 = fir.declare %d15 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d17 = fir.declare %d16 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d18 = fir.declare %d17 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d19 = fir.declare %d18 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d20 = fir.declare %d19 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d21 = fir.declare %d20 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d22 = fir.declare %d21 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d23 = fir.declare %d22 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d24 = fir.declare %d23 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d25 = fir.declare %d24 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d26 = fir.declare %d25 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d27 = fir.declare %d26 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d28 = fir.declare %d27 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d29 = fir.declare %d28 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d30 = fir.declare %d29 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d31 = fir.declare %d30 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d32 = fir.declare %d31 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d33 = fir.declare %d32 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d34 = fir.declare %d33 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d35 = fir.declare %d34 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d36 = fir.declare %d35 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d37 = fir.declare %d36 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d38 = fir.declare %d37 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d39 = fir.declare %d38 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d40 = fir.declare %d39 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d41 = fir.declare %d40 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d42 = fir.declare %d41 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d43 = fir.declare %d42 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d44 = fir.declare %d43 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d45 = fir.declare %d44 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d46 = fir.declare %d45 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d47 = fir.declare %d46 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d48 = fir.declare %d47 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d49 = fir.declare %d48 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d50 = fir.declare %d49 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d51 = fir.declare %d50 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d52 = fir.declare %d51 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d53 = fir.declare %d52 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d54 = fir.declare %d53 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d55 = fir.declare %d54 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d56 = fir.declare %d55 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d57 = fir.declare %d56 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d58 = fir.declare %d57 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %d59 = fir.declare %d58 {uniq_name = "x"} : (!fir.ref<f64>) -> !fir.ref<f64>
  %v = fir.load %d59 : !fir.ref<f64>
  %s = arith.addf %v, %v : f64
  %m = fir.convert %d59 : (!fir.ref<f64>) -> memref<f64>
  memref.store %s, %m[] : memref<f64>
  return
}
