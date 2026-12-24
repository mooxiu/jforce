! An if that assigns scalars: the branches assign different ones, one of
! them reads what it assigned, they are nested.
program if_scalars
  implicit none
  integer, parameter :: n = 12
  double precision :: x(n), a(n,5), b(n), r, s, t
  integer :: i
  do i = 1, n
    x(i) = mod(i*7,5) - 1.7d0
  end do
  b = 0
!$omp target teams distribute parallel do private(r,s,t)
  do i = 1, n
    r = 1; s = 2
    if (x(i) > 0) then
      r = x(i)
    else
      s = x(i)
    end if
    a(i,1) = r + 10*s

    r = 1; s = 2
    if (x(i) > 0) then
      r = x(i)
      s = r*2
    end if
    a(i,2) = r + 10*s

    r = 1; s = 2
    if (x(i) > 0) then
      r = x(i)
    else
      r = 3
      s = r + x(i)
    end if
    a(i,3) = r + 10*s

    r = 1; s = 2; t = 0
    if (x(i) > 0) then
      if (x(i) > 1) then
        r = x(i); t = r
      else
        s = 5
      end if
    else if (x(i) > -1) then
      s = x(i); t = s*r
    end if
    a(i,4) = r + 10*s + 100*t

    r = x(i)
    if (r < 0) r = 0
    if (r > 2) then
      r = 2
      b(i) = 1
    end if
    a(i,5) = r
  end do
  print '(6f12.4)', a, b
end program
