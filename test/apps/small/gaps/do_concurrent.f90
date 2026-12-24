! `do concurrent` in a target region: FlattenTarget.cpp crashes (POT3D).
program do_concurrent
  implicit none
  double precision :: a(8,6)
  integer :: i, j
!$omp target teams loop collapse(2)
  do concurrent (j = 1:6, i = 1:8)
    a(i,j) = i + 10*j
  end do
  print '(8f8.2)', a
end program
