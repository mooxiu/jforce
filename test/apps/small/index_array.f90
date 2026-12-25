! Gather and scatter with an index array
program index_array
  implicit none
  integer, parameter :: n = 12
  double precision :: u(n), v(n), a(n)
  integer :: idx(n), i
  do i = 1, n
    u(i) = i; idx(i) = mod(5*i, n) + 1
  end do
  a = 0; v = 0
!$omp target teams distribute parallel do
  do i = 1, n
    a(i) = u(idx(i))
  end do
!$omp target teams distribute parallel do
  do i = 1, n
    v(idx(i)) = u(i)
  end do
  print '(12f7.2)', a, v
end program
