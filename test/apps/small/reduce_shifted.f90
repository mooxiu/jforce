! Sums over one index of an array whose other index is i-1 or i+2
program reduce_shifted
  implicit none
  integer, parameter :: n = 7, m = 4
  double precision :: x(n,m), z(m,n), y(n,3)
  integer :: i, t
  do t = 1, m
    do i = 1, n
      x(i,t) = i*i + 100*t; z(t,i) = i + 0.1d0*t*t
    end do
  end do
  y = 1
!$omp target teams distribute parallel do private(t)
  do i = 2, n-2
    do t = 1, m
      y(i,1) = y(i,1) + x(i-1,t)
    end do
    do t = 2, m
      y(i,2) = y(i,2) + z(t-1,i+2)
    end do
  end do
!$omp target teams distribute parallel do private(t)
  do i = 1, n
    if (i >= 2) then
      do t = 1, m
        y(i,3) = y(i,3) + x(i-1,t)
      end do
    end if
  end do
  print '(7f10.3)', y
end program
