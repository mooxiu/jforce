! A scalar that is private at parallel, and two loops in the parallel region:
! flang cannot flatten this (CloverLeaf, generate_chunk_kernel).
program private_two_loops
  implicit none
  double precision :: a(12), t
  integer :: i
  a = 0
!$omp target
!$omp parallel private(t)
!$omp do
  do i = 1, 12
    t = 2*i
    a(i) = t*t
  end do
!$omp end do
!$omp do
  do i = 1, 12
    t = a(i) + 1
    a(i) = t*t
  end do
!$omp end do
!$omp end parallel
!$omp end target
  print '(6f12.2)', a
end program
