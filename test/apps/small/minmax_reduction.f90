program minmax_reduction
  implicit none
  integer, parameter :: n = 9
  double precision :: x(n,n), a, b, c, d
  integer :: i, j
  do j = 1, n
    do i = 1, n
      x(i,j) = mod(i*7+j*3, 11) - 4.5d0
    end do
  end do
  a = 1d30; b = -1d30; c = 0.25d0; d = 1d30
!$omp target teams distribute parallel do collapse(2) reduction(min:a) reduction(max:b)
  do j = 1, n
    do i = 1, n
      a = min(a, x(i,j)); b = max(b, x(i,j))
    end do
  end do
!$omp target teams distribute parallel do collapse(2) reduction(min:d)
  do j = 1, n
    do i = 1, n
      if (x(i,j) < d) d = x(i,j)
    end do
  end do
!$omp target teams distribute parallel do collapse(2) reduction(+:c)
  do j = 1, n
    do i = 1, n
      c = c + x(i,j)
    end do
  end do
  print '(4f12.4)', a, b, c, d
end program
