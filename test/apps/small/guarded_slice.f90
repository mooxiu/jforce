! The access x(i-1,t) leaves the array for i = 1, where the if skips it.
program guarded_slice
  implicit none
  integer, parameter :: n = 7, m = 4
  double precision :: x(n,m), y(n,m)
  integer :: i, t
  do t = 1, m
    do i = 1, n
      x(i,t) = i*i + 100*t
    end do
  end do
  y = 0
!$omp target teams distribute parallel do
  do i = 1, n
    do t = 1, m
      if (i >= 2) y(i,t) = x(i-1,t)
    end do
  end do
  print '(7f10.3)', y
  y = 0
!$omp target teams distribute parallel do
  do i = 1, n
    do t = 1, m
      if (i >= 2) y(i-1,t) = x(i,t)
    end do
  end do
  print '(7f10.3)', y
  y = 0
!$omp target teams distribute parallel do collapse(2)
  do t = 1, m
    do i = 1, n
      if (i >= 2) y(i-1,t) = x(i,t)
    end do
  end do
  print '(7f10.3)', y
end program
