! One array as two arguments, which is legal when the kernel only reads it:
! both arguments are donated (AliasingPass).
program same_array_twice
  implicit none
  double precision :: a(10), s
  integer :: i
  a = [(dble(i), i = 1, 10)]
!$omp target data map(to: a)
  call dot(a, a, s)
!$omp end target data
  print '(f10.3)', s
contains
  subroutine dot(x, y, s)
    double precision :: x(10), y(10), s
    integer :: i
    s = 0
!$omp target teams distribute parallel do reduction(+:s)
    do i = 1, 10
      s = s + x(i)*y(i)
    end do
  end subroutine
end program
