! x**2 becomes math.fpowi, which has no lowering.
program integer_power
  implicit none
  double precision :: x(10), a(10)
  integer :: i
  x = [(i - 4.5d0, i = 1, 10)]
!$omp target teams distribute parallel do
  do i = 1, 10
    a(i) = x(i)**2
  end do
  print '(5f10.3)', a
end program
