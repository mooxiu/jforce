! The number of iterations depends on i.
program triangular
  implicit none
  double precision :: x(8), a(8)
  integer :: i, k
  x = [(dble(i), i = 1, 8)]; a = 0
!$omp target teams distribute parallel do private(k)
  do i = 1, 8
    do k = 1, i
      a(i) = a(i) + x(k)
    end do
  end do
  print '(8f8.2)', a
end program
