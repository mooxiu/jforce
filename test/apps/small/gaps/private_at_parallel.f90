! `parallel private(t)` outside of the loop: t looks like a dependence
! between iterations of the outer loop (CloverLeaf).
program private_at_parallel
  implicit none
  double precision :: x(8,6), a(8,6), t
  integer :: i, j
  do j = 1, 6
    do i = 1, 8
      x(i,j) = i + 10*j
    end do
  end do
!$omp target
!$omp teams
!$omp parallel private(t)
!$omp do
  do j = 1, 6
    do i = 1, 8
      t = 2*x(i,j)
      a(i,j) = t + t*t
    end do
  end do
!$omp end do
!$omp end parallel
!$omp end teams
!$omp end target
  print '(8f10.2)', a
end program
