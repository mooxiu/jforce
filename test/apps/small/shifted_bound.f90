! Three iterations for every i, but the bounds depend on i (CloverLeaf).
program shifted_bound
  implicit none
  double precision :: x(12), a(12)
  integer :: i, k
  x = [(dble(i), i = 1, 12)]; a = 0
!$omp target teams distribute parallel do private(k)
  do i = 2, 11
    do k = i-1, i+1
      a(i) = a(i) + x(k)
    end do
  end do
  print '(6f10.3)', a
end program
