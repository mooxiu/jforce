! The same for an assumed-shape argument
program assumed_shape
  implicit none
  double precision :: a(10)
  a = 1
  call add(a)
  print '(5f10.3)', a
contains
  subroutine add(x)
    double precision :: x(:)
    integer :: i
!$omp target teams distribute parallel do
    do i = 1, 10
      x(i) = x(i) + i
    end do
  end subroutine
end program
