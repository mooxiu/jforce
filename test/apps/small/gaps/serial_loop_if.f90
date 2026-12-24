! A serial sum with an if inside
program serial_loop_if
  implicit none
  double precision :: x(10), a(10), r
  integer :: i, k
  x = [(mod(i*7,5) - 1.7d0, i = 1, 10)]
!$omp target teams distribute parallel do private(r,k)
  do i = 1, 10
    r = 0
    do k = 1, 3
      if (x(i) > k) then
        r = r + x(i)
      else
        r = r - 1
      end if
    end do
    a(i) = r
  end do
  print '(5f10.3)', a
end program
