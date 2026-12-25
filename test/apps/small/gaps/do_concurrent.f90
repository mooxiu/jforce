! `do concurrent` as a target region (POT3D). flang makes a target region of it,
! but FlattenTarget.cpp:75 only accepts integer loop bounds, and these are index.
! flags: -fdo-concurrent-to-openmp=device
program do_concurrent
  implicit none
  double precision :: a(8,6)
  integer :: i, j
!$omp target data map(from: a)
  do concurrent (j = 1:6, i = 1:8)
    a(i,j) = i + 10*j
  end do
!$omp end target data
  print '(8f8.2)', a
end program
