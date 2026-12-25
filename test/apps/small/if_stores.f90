! An if that stores to arrays: the branches store to different arrays or
! elements, read what they stored, or contain a loop.
program if_stores
  implicit none
  integer, parameter :: n = 12
  double precision :: x(0:n+1), a(n), b(n), c(3,n)
  integer :: i, k
  do i = 0, n+1
    x(i) = mod(i*7,5) - 1.7d0
  end do
  a = -7; b = -8; c = -9
!$omp target teams distribute parallel do
  do i = 1, n
    if (x(i) > 0) then
      a(i) = x(i)
    else
      b(i) = 2*x(i)
    end if
  end do
  print '(6f12.4)', a, b
!$omp target teams distribute parallel do
  do i = 1, n
    if (x(i) > 0) then
      a(i) = 3*x(i)
      b(i) = a(i)*2
    else
      b(i) = 4
    end if
  end do
  print '(6f12.4)', a, b
!$omp target teams distribute parallel do
  do i = 1, n
    if (i == 1 .or. i == n) then
      b(i) = 0
    else
      b(i) = x(i-1) + x(i+1)
    end if
  end do
  print '(6f12.4)', b
!$omp target teams distribute parallel do private(k)
  do i = 1, n
    if (x(i) > 0) then
      do k = 1, 3
        c(k,i) = k*x(i)
      end do
    end if
  end do
  print '(6f12.4)', c
end program
